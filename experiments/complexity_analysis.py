"""
Complexity analysis: parameter count + inference time + GPU peak memory.

Measures GMMamba, Ours-GMMamba, MambaMIL, TransMIL, ACMIL (ABMIL), IBMIL (ABMIL).
Uses N_PATCHES=2000, D=1536 synthetic input to be representative of Lung slides.
"""

import os, sys, time, json
import numpy as np
import torch
import torch.nn as nn

ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GMMAMBA_DIR  = os.path.join(ROOT, 'GMMamba', 'GMMamba')
OURS_DIR     = os.path.join(ROOT, 'Ours-GMMamba')
MAMBAMIL_DIR = os.path.join(ROOT, 'MambaMIL', 'MambaMIL')
ACMIL_DIR    = os.path.join(ROOT, 'ACMIL', 'ACMIL')
IBMIL_DIR    = os.path.join(ROOT, 'IBMIL', 'IBMIL')
TRANSMIL_DIR = os.path.join(ROOT, 'TransMIL', 'TransMIL')
OUT_JSON     = os.path.join(ROOT, 'experiments', 'complexity_stats.json')

# GMMamba paths: insert at front (must stay before ACMIL/IBMIL/TransMIL utils/)
for p in [OURS_DIR, GMMAMBA_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)
# MAMBAMIL_DIR appended (provides mamba.mamba_ssm for GMMamba, MambaMIL)
if MAMBAMIL_DIR not in sys.path:
    sys.path.append(MAMBAMIL_DIR)

N_PATCHES  = 2000
EMBED_DIM  = 1536
N_CLASSES  = 2
NUM_GROUPS = 10
N_REPS     = 20
WARMUP     = 5


class ArgsWrapper:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def count_params(*models):
    return sum(sum(p.numel() for p in m.parameters()) for m in models) / 1e6


def bench(fn, device, n_reps=N_REPS, warmup=WARMUP):
    for _ in range(warmup):
        with torch.no_grad():
            fn()
        torch.cuda.synchronize(device)
    ts = []
    for _ in range(n_reps):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            fn()
        torch.cuda.synchronize(device)
        ts.append((time.perf_counter() - t0) * 1000)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        fn()
    torch.cuda.synchronize(device)
    mem = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return float(np.mean(ts)), float(np.std(ts)), mem


def fake_slide(device):
    feats  = torch.randn(N_PATCHES, EMBED_DIM, device=device)
    coords = torch.rand(N_PATCHES, 2, device=device) * 1000
    return feats, coords


# ─────────────────────────────────────────────────────────────────────────────
def measure_gmmamba(device):
    from utils.createmode import create_model
    from datasets.pre_input_data import grouping

    inner = ArgsWrapper(
        in_chans=EMBED_DIM, embed_dim=512, num_subbags=NUM_GROUPS,
        mask_ratio=0.3, n_classes=N_CLASSES, num_layers=1, mambamil_layer=1,
        mambamil_type='BiMamba', drop_out=0.0, epoch=100, seed=42,
        save_dir='/tmp', attn='normal', h5='/tmp', csv='/tmp/x.csv',
        flod='0', arch='TCGA-ESCA', cls=False, num_msg=1, ape=True,
        group_entropy_weight=0.0, entropy_reg_weight=0.0,
        use_contrastive_reweight=False, use_cross_group_attn=False,
        reweight_alpha=0.5, reweight_beta=0.3, reweight_min=0.5, reweight_max=2.0,
    )
    basedmodel, classifymodel, memory, super_token_model = create_model(inner)
    for m in [basedmodel, classifymodel, super_token_model]:
        m.to(device).eval()

    feats, coords = fake_slide(device)
    grp = grouping(NUM_GROUPS)

    def forward():
        fg = grp.coords_grouping(coords, feats)
        hs = [basedmodel(g, first=True) for g in fg]
        h_cat = torch.stack([h.squeeze() for h in hs], dim=0)  # (G, D)
        _ = classifymodel(h_cat.mean(0, keepdim=True).unsqueeze(0))
        memory.clear_memory()

    params = count_params(basedmodel, classifymodel, super_token_model)
    t, ts, mem = bench(forward, device)
    return params, t, ts, mem


def measure_ours(device):
    from utils.createmode import create_model
    from ours_models.AHGR_module import AHGRModule
    from ours_models.cross_group_attention import CrossGroupAttentionWithCLS
    from datasets.pre_input_data import grouping
    import torch.nn.functional as F

    inner = ArgsWrapper(
        in_chans=EMBED_DIM, embed_dim=512, num_subbags=NUM_GROUPS,
        mask_ratio=0.3, n_classes=N_CLASSES, num_layers=1, mambamil_layer=1,
        mambamil_type='BiMamba', drop_out=0.0, epoch=100, seed=42,
        save_dir='/tmp', attn='normal', h5='/tmp', csv='/tmp/x.csv',
        flod='0', arch='TCGA-ESCA', cls=True, num_msg=1, ape=True,
        group_entropy_weight=0.01, entropy_reg_weight=0.05,
        use_contrastive_reweight=False, use_cross_group_attn=True,
        reweight_alpha=0.5, reweight_beta=0.3, reweight_min=0.5, reweight_max=2.0,
    )
    basedmodel, classifymodel, memory, super_token_model = create_model(inner)
    ahgr = AHGRModule(embed_dim=512, n_classes=N_CLASSES,
                      alpha=0.5, beta=0.3, w_min=0.5, w_max=2.0,
                      temperature=2.0, enabled=True)
    cga  = CrossGroupAttentionWithCLS(embed_dim=512, num_heads=4, dropout=0.0)
    for m in [basedmodel, classifymodel, super_token_model, ahgr, cga]:
        m.to(device).eval()

    feats, coords = fake_slide(device)
    grp = grouping(NUM_GROUPS)

    def forward():
        fg  = grp.coords_grouping(coords, feats)
        hs0 = [basedmodel(g, first=True) for g in fg]
        hs1, _ = cga(hs0)
        ws = []
        for h in hs1:
            z = ahgr.phi(h.squeeze(1))
            p = F.softmax(z / ahgr.temperature, dim=-1)
            ent = -(p * torch.log(p + 1e-8)).sum(-1)
            lc  = torch.log(torch.tensor(float(N_CLASSES), device=device))
            H   = (ent / lc).clamp(0, 1)
            w   = (1 + (ahgr.alpha + ahgr.beta) * H - ahgr.beta).clamp(ahgr.w_min, ahgr.w_max)
            ws.append(float(w))
        hs2  = [w * h for w, h in zip(ws, hs1)]
        h_cat = torch.stack([h.squeeze() for h in hs2], dim=0)
        _ = classifymodel(h_cat.mean(0, keepdim=True).unsqueeze(0))
        memory.clear_memory()

    params = count_params(basedmodel, classifymodel, super_token_model, ahgr, cga)
    t, ts, mem = bench(forward, device)
    return params, t, ts, mem


def measure_mambamil(device):
    import importlib.util
    spec  = importlib.util.spec_from_file_location(
        'MambaMIL', os.path.join(MAMBAMIL_DIR, 'models', 'MambaMIL.py'))
    mod   = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    MambaMIL = mod.MambaMIL
    model = MambaMIL(in_dim=EMBED_DIM, n_classes=N_CLASSES,
                     dropout=0.25, act='gelu', layer=2, type='SRMamba')
    model.to(device).eval()
    feats, _ = fake_slide(device)

    def forward():
        _ = model(feats.unsqueeze(0))

    params = count_params(model)
    t, ts, mem = bench(forward, device)
    return params, t, ts, mem


def measure_transmil(device):
    # TransMIL has its own models/ — use importlib to avoid name collision
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'TransMIL', os.path.join(TRANSMIL_DIR, 'models', 'TransMIL.py'))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    TransMIL = mod.TransMIL
    model = TransMIL(n_classes=N_CLASSES)
    model.to(device).eval()
    # TransMIL expects 1024-d input internally (has _fc1: 1024->512)
    # Use a projection layer to match
    proj = nn.Linear(EMBED_DIM, 1024, bias=False).to(device).eval()
    feats, _ = fake_slide(device)

    def forward():
        h = proj(feats).unsqueeze(0)  # (1, N, 1024)
        _ = model(data=h)

    params = count_params(model, proj)
    t, ts, mem = bench(forward, device)
    return params, t, ts, mem


def measure_acmil(device):
    if ACMIL_DIR not in sys.path:
        sys.path.append(ACMIL_DIR)
    from architecture.network import Classifier_1fc, DimReduction
    from architecture.Attention import Attention_Gated
    dim_red = DimReduction(EMBED_DIM, 512)
    clf     = Classifier_1fc(512, N_CLASSES)
    attn    = Attention_Gated(L=512, D=128, K=1)
    for m in [dim_red, clf, attn]:
        m.to(device).eval()
    feats, _ = fake_slide(device)

    def forward():
        h = dim_red(feats)          # (N, 512)
        A = attn(h)                 # (K, N)
        h_agg = torch.mm(A, h)     # (K, 512)
        _ = clf(h_agg)

    params = count_params(dim_red, clf, attn)
    t, ts, mem = bench(forward, device)
    return params, t, ts, mem


def measure_ibmil(device):
    if IBMIL_DIR not in sys.path:
        sys.path.append(IBMIL_DIR)
    from abmil import Attention
    model = Attention(in_size=EMBED_DIM, out_size=N_CLASSES)
    model.to(device).eval()
    feats, _ = fake_slide(device)

    def forward():
        _ = model(feats)

    params = count_params(model)
    t, ts, mem = bench(forward, device)
    return params, t, ts, mem


# ─────────────────────────────────────────────────────────────────────────────
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[complexity] device={device}  N_patches={N_PATCHES}  D={EMBED_DIM}")
    print()

    results = {}
    tasks = [
        ('GMMamba',     measure_gmmamba),
        ('Ours (AHGR)', measure_ours),
        ('MambaMIL',    measure_mambamil),
        ('TransMIL',    measure_transmil),
        ('ACMIL',       measure_acmil),
        ('IBMIL',       measure_ibmil),
    ]

    for name, fn in tasks:
        print(f"[{name}] ...", flush=True)
        try:
            params, t, ts, mem = fn(device)
            results[name] = dict(params_M=round(params,2),
                                 time_ms=round(t,1),
                                 time_std=round(ts,1),
                                 mem_MiB=round(mem,0))
            print(f"  params={params:.2f}M  time={t:.1f}±{ts:.1f}ms  mem={mem:.0f}MiB")
        except Exception as e:
            results[name] = None
            print(f"  ERROR: {e}")

    with open(OUT_JSON, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n[complexity] saved → {OUT_JSON}")

    # Summary table
    print()
    print(f"{'Method':<16} {'Params(M)':>10} {'Time(ms)':>12} {'Mem(MiB)':>10}")
    print("-" * 52)
    for name, r in results.items():
        if r is None:
            print(f"{name:<16} {'—':>10} {'—':>12} {'—':>10}")
        else:
            t_str = f"{r['time_ms']:.1f}±{r['time_std']:.1f}"
            print(f"{name:<16} {r['params_M']:>10.2f} {t_str:>12} {r['mem_MiB']:>10.0f}")

    if results.get('GMMamba') and results.get('Ours (AHGR)'):
        g, o = results['GMMamba'], results['Ours (AHGR)']
        dp   = o['params_M'] - g['params_M']
        dpct = dp / g['params_M'] * 100
        dt   = o['time_ms'] - g['time_ms']
        print(f"\nAHGR overhead vs GMMamba: +{dp:.2f}M params (+{dpct:.0f}%)"
              f", +{dt:.1f}ms/slide")
        print("(CGA self-attention on G=10 groups, not N patches)")


if __name__ == '__main__':
    main()
