"""
run_ours.py — HIER-MIL runner (IERPatch + AHGR on GMMamba backbone).

Ablation flags:
    Baseline:         (no flags)
    +AHGR only:       --use_ahgr
    +IER only:        --use_ier_patch
    +IER + AHGR:      --use_ier_patch --use_ahgr

Quick example:
    python run_ours.py \\
        --fold 0 \\
        --split_csv /data/splits/TCGA-ESCA/fold_0.csv \\
        --feature_dir /data/features/TCGA-ESCA \\
        --output_dir  /results/HIER-MIL/ESCA/fold_0 \\
        --n_classes 2 --epoch 100 --seed 42 \\
        --use_ahgr --use_ier_patch
"""

import os
import sys
import json
import h5py
import yaml
import argparse
import random
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts
from torch.optim.swa_utils import AveragedModel, SWALR

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from datasets.toloda_datasets import h5file_Dataset
from utils.createmode import create_model
from utils.utils import make_parse, calculate_metrics_two
from utils.canonical_grouping import (
    CANONICAL_FEATURE_DIM,
    CANONICAL_G,
    CANONICAL_KMEANS_ALGORITHM,
    CANONICAL_N_INIT,
    CANONICAL_RANDOM_STATE,
    InputContractError,
    canonical_group_wsi as _canonical_group_wsi,
)
from core_ours import train_function, val_function, _grace_beta_eff
from models.AHGR_module import AHGRModule
from models.IER_patch import IERPatch
from models.grace import GraceLOOJSHead, apply_grace_embedding_routing


# ──────────────────────────────────────────────────────────────────────────────

def seed_everything(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def convert_split_csv_to_gmmamba(split_csv_path, feature_dir, output_csv_path):
    """Convert Format-B CSV → Format-A CSV expected by h5file_Dataset."""
    df      = pd.read_csv(split_csv_path)
    splits  = {s: df[df["split"] == s].reset_index(drop=True)
               for s in ("train", "val", "test")}
    max_len = max(len(v) for v in splits.values())

    def get_stem(row):
        if "path" in row and pd.notna(row["path"]):
            return os.path.basename(row["path"]).replace(".h5", "")
        return row["slide_id"]

    out = pd.DataFrame(index=range(max_len))
    for sp in ("train", "val", "test"):
        sub = splits[sp]
        out[sp]              = pd.Series(sub.apply(get_stem, axis=1).values)
        out[f"{sp}_label"]   = pd.Series(sub["label"].values)

    os.makedirs(os.path.dirname(output_csv_path) or ".", exist_ok=True)
    out.to_csv(output_csv_path, index=False)
    return len(splits["train"]), len(splits["val"]), len(splits["test"])


class ArgsWrapper:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


# ──────────────────────────────────────────────────────────────────────────────

def run_fold(args):
    if args.use_grace and args.grace_routing == "on":
        print("[GRACE] Phase B embedding residual routing enabled.", flush=True)
    if args.use_grace and args.use_ier_patch and args.patch_aux_gamma > 0:
        raise ValueError(
            "GRACE Phase A must not use patch-level CE. "
            "Use --patch_aux_gamma 0 or omit --use_ier_patch."
        )
    if args.use_grace and args.use_ahgr:
        print(
            "[GRACE] WARNING: --use_ahgr changes the slide embedding path; "
            "treat this run as GRACE+AHGR, not pure Phase A.",
            flush=True,
        )
    if args.use_rggs:
        if args.use_ahgr:
            print("[RGGS] WARNING: --use_rggs alongside --use_ahgr stacks two "
                  "group-level objectives; the intended comparison is "
                  "RGGS *instead of* AHGR.", flush=True)
        if args.rggs_freeze_backbone and not args.init_from_checkpoint:
            raise SystemExit(
                "[RGGS] --rggs_freeze_backbone requires --init_from_checkpoint: "
                "freezing a random backbone trains gates on noise.")
        print(f"[RGGS] enabled: tau={args.rggs_tau} delta={args.rggs_delta} "
              f"lam=({args.rggs_lambda_suf},{args.rggs_lambda_exc},"
              f"{args.rggs_lambda_budget}) unc={not args.rggs_no_uncertainty}",
              flush=True)

    metrics_json_path = os.path.join(args.output_dir, "metrics.json")
    if os.path.exists(metrics_json_path) and not getattr(args, "force_rerun", False):
        stored_cfg_path = os.path.join(args.output_dir, "config.yaml")
        stored_cfg = None
        if os.path.exists(stored_cfg_path):
            try:
                with open(stored_cfg_path) as f:
                    stored_cfg = yaml.safe_load(f)
            except Exception:
                stored_cfg = None
        current_cfg = vars(args).copy()
        current_cfg.pop("force_rerun", None)
        cfg_matches = (
            isinstance(stored_cfg, dict)
            and all(stored_cfg.get(k) == v for k, v in current_cfg.items())
        )
        if cfg_matches:
            print(f"[HIER-MIL] Found existing metrics.json at {metrics_json_path} "
                  "with matching config. Skipping training.", flush=True)
            return
        raise SystemExit(
            f"[HIER-MIL] Refusing to skip: {metrics_json_path} exists but its "
            f"config.yaml does not match the current arguments (or is unreadable). "
            f"Delete the output dir, or pass --force_rerun to overwrite."
        )

    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # --force_rerun means "start from scratch": clear any stale resume state.
    if getattr(args, "force_rerun", False):
        stale = os.path.join(args.output_dir, "last_model.pth")
        if os.path.exists(stale):
            os.remove(stale)
            print(f"[HIER-MIL] --force_rerun: removed {stale}", flush=True)

    # ── convert CSV format ────────────────────────────────────────────
    gm_csv = os.path.join(args.output_dir, "gmmamba_split.csv")
    n_tr, n_val, n_te = convert_split_csv_to_gmmamba(
        args.split_csv, args.feature_dir, gm_csv
    )

    # ── verify canonical feature dim (pinned, never inferred) ─────────
    sample_files = [f for f in os.listdir(args.feature_dir) if f.endswith(".h5")]
    if not sample_files:
        raise FileNotFoundError(f"No .h5 files in {args.feature_dir}")
    with h5py.File(os.path.join(args.feature_dir, sample_files[0]), "r") as f:
        observed_feature_dim = int(f["features"].shape[-1])
    if observed_feature_dim != CANONICAL_FEATURE_DIM:
        raise InputContractError(
            f"canonical feature dim is pinned to {CANONICAL_FEATURE_DIM} "
            f"(never inferred from data); observed {observed_feature_dim} in "
            f"{sample_files[0]!r}"
        )
    feature_dim = CANONICAL_FEATURE_DIM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── datasets ─────────────────────────────────────────────────────
    train_dataset = h5file_Dataset(gm_csv, args.feature_dir, "train")
    val_dataset   = h5file_Dataset(gm_csv, args.feature_dir, "val")
    test_dataset  = h5file_Dataset(gm_csv, args.feature_dir, "test")

    print(f"[HIER-MIL] Dataset: train={n_tr}, val={n_val}, test={n_te}", flush=True)
    print(f"[HIER-MIL] feature_dim={feature_dim}, device={device}", flush=True)
    print(f"[HIER-MIL] IER={args.use_ier_patch}  AHGR={args.use_ahgr}", flush=True)
    print(f"[HIER-MIL] γ_patch={args.patch_aux_gamma}  γ_group={args.group_aux_gamma}"
          f"  warmup={args.aux_warmup_epochs}", flush=True)

    # ── inner args for create_model ───────────────────────────────────
    inner_args = ArgsWrapper(
        in_chans=feature_dim,
        embed_dim=512,
        num_subbags=args.num_subbags,
        mask_ratio=args.mask_ratio,
        n_classes=args.n_classes,
        num_layers=1,
        mambamil_layer=1,
        mambamil_type="BiMamba",
        drop_out=0.25,
        epoch=args.epoch,
        seed=args.seed,
        save_dir=args.output_dir,
        attn="normal",
        h5=args.feature_dir,
        csv=gm_csv,
        flod=str(args.fold),
        arch=args.dataset,
        cls=True,
        num_msg=1,
        ape=True,
        # loss weights (passed to core_ours via args)
        patch_aux_gamma=args.patch_aux_gamma,
        group_aux_gamma=args.group_aux_gamma,
        aux_warmup_epochs=args.aux_warmup_epochs,
        entropy_reg_weight=args.entropy_reg_weight,
        # reweight temperature for AHGR (for log_group_entropy_stats compat)
        reweight_temperature=args.group_tau,
        # GRACE v1.1 Phase A config
        use_grace=args.use_grace,
        grace_mode=args.grace_mode,
        grace_lambda_unc=args.grace_lambda_unc,
        grace_tau=args.grace_tau,
        grace_warmup_epochs=args.grace_warmup_epochs,
        grace_alpha_floor=args.grace_alpha_floor,
        grace_base_ce_weight=args.grace_base_ce_weight,
        grace_control=args.grace_control,
        grace_routing=args.grace_routing,
        grace_beta=args.grace_beta,
        grace_beta_ramp_epochs=args.grace_beta_ramp_epochs,
        grace_eps=args.grace_eps,
        grace_log_diagnostics=args.grace_log_diagnostics,
        grace_export_group_diagnostics=args.grace_export_group_diagnostics,
        # legacy attrs accessed by create_model / createmode.py compatibility
        reweight_alpha=args.reweight_alpha,
        reweight_beta=args.reweight_beta,
        # R2A canonical grouping cache config (read by core_ours)
        grouping_cache_dir=args.grouping_cache_dir,
        grouping_cache_rebuild=args.grouping_cache_rebuild,
    )

    # ── data loaders ─────────────────────────────────────────────────
    def _seed_worker(worker_id):
        worker_seed = args.seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              generator=train_generator,
                              worker_init_fn=_seed_worker)
    val_loader   = DataLoader(val_dataset,   batch_size=1, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True,
                              worker_init_fn=_seed_worker)
    test_loader  = DataLoader(test_dataset,  batch_size=1, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True,
                              worker_init_fn=_seed_worker)

    # ── model ─────────────────────────────────────────────────────────
    basedmodel, classifymodel, memory, super_token_model = create_model(inner_args)

    # AHGR: group-level reweighting (toggle with --use_ahgr)
    ahgr_module = AHGRModule(
        embed_dim=512,
        n_classes=args.n_classes,
        alpha=args.group_alpha,
        beta=args.group_beta,
        w_min=args.group_w_min,
        w_max=args.group_w_max,
        temperature=args.group_tau,
        entropy_mode=args.group_entropy_mode,
        enabled=args.use_ahgr,
        router_mode=getattr(args, 'router_mode', 'entropy'),
        use_random_routing=args.use_random_routing,
        identity_mode=args.ahgr_identity,
    ).to(device)

    # IER-Patch: patch-level reweighting BEFORE IMM (toggle with --use_ier_patch)
    ier_patch_module = IERPatch(
        in_dim=feature_dim,           # must match actual H5 feature dim
        n_classes=args.n_classes,
        alpha=args.patch_alpha,
        temperature=args.patch_tau,
        entropy_mode=args.patch_entropy_mode,
        w_min=args.patch_w_min,
        w_max=args.patch_w_max,
        enabled=args.use_ier_patch,
        use_random_routing=args.use_random_routing,
    ).to(device)

    grace_module = None
    if args.use_grace:
        grace_module = GraceLOOJSHead(
            embed_dim=512,
            n_classes=args.n_classes,
            tau=args.grace_tau,
            alpha_floor=args.grace_alpha_floor,
            eps=args.grace_eps,
        ).to(device)

    rggs_module = None
    if args.use_rggs:
        from models.rggs import RGGSModule
        rggs_module = RGGSModule(
            embed_dim=512,
            n_classes=args.n_classes,
            temperature=args.rggs_temperature,
            tau=args.rggs_tau,
            delta=args.rggs_delta,
            use_uncertainty=not args.rggs_no_uncertainty,
            detach_uncertainty=not args.rggs_no_detach_uncertainty,
            h_floor=args.rggs_h_floor,
        ).to(device)

    # ── CGGR: contribution-grounded group router (replaces AHGR selection) ──
    cggr_module = None
    if getattr(args, "router", "ahgr") == "cggr":
        if not args.cggr_router_dir:
            raise SystemExit("[CGGR] --router cggr requires --cggr_router_dir")
        from cggr.router import CGGRRouter
        cggr_module = CGGRRouter.load(args.cggr_router_dir, device=device)
        print(f"[CGGR] loaded router from {args.cggr_router_dir} "
              f"(k={cggr_module.k})", flush=True)

    # ReaMIL-style two-phase warm start: initialise the backbone from a
    # previously trained checkpoint, then train with the RGGS objective.
    if args.init_from_checkpoint:
        ckpt = torch.load(args.init_from_checkpoint, map_location=device,
                          weights_only=False)
        loaded = []
        for name, module in (("basedmodel", basedmodel),
                             ("super_token_model", super_token_model),
                             ("classifymodel", classifymodel),
                             ("ahgr_module", ahgr_module),
                             ("ier_patch_module", ier_patch_module)):
            if name in ckpt:
                module.load_state_dict(ckpt[name])
                loaded.append(name)
        print(f"[HIER-MIL] warm-start from {args.init_from_checkpoint}: "
              f"loaded {loaded}", flush=True)

    # E2-v2 fix: optionally FREEZE the warm-started backbone so only RGGS
    # parameters (gates, sel head, uncertainty readout) receive updates.
    # Isolates "can a learned selector find good groups" from representation
    # drift — v1's joint training degraded a converged backbone (0.963→0.919).
    if args.use_rggs and args.rggs_freeze_backbone:
        for mod in (basedmodel, super_token_model, classifymodel, ahgr_module, ier_patch_module):
            for p in mod.parameters():
                p.requires_grad_(False)
        print("[RGGS] backbone FROZEN — training gates/sel-head/unc-head only",
              flush=True)

    print(f"[HIER-MIL] AHGR params: {sum(p.numel() for p in ahgr_module.parameters())}", flush=True)
    print(f"[HIER-MIL] IER  params: {sum(p.numel() for p in ier_patch_module.parameters())}", flush=True)
    if grace_module is not None:
        print(f"[GRACE] params: {sum(p.numel() for p in grace_module.parameters())}", flush=True)

    optimizer_params = (
        list(basedmodel.parameters())
        + list(classifymodel.parameters())
        + list(super_token_model.parameters())
        + list(ahgr_module.parameters())
        + list(ier_patch_module.parameters())
    )
    if grace_module is not None:
        optimizer_params += list(grace_module.parameters())
    if rggs_module is not None:
        optimizer_params += list(rggs_module.parameters())

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(device)
    optimizer = torch.optim.AdamW(
        optimizer_params,
        lr=1e-4, weight_decay=1e-5,
    )

    # ── scheduler selection ───────────────────────────────────────────
    use_warm_restarts = getattr(args, 'use_warm_restarts', False)
    if use_warm_restarts:
        t0 = getattr(args, 't0', 25)
        t_mult = getattr(args, 't_mult', 2)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=t0, T_mult=t_mult, eta_min=1e-6)
        print(f"[HIER-MIL] Scheduler: CosineAnnealingWarmRestarts(T_0={t0}, T_mult={t_mult})", flush=True)
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epoch, eta_min=1e-6)
        print(f"[HIER-MIL] Scheduler: CosineAnnealingLR(T_max={args.epoch})", flush=True)

    # ── SWA setup ─────────────────────────────────────────────────────
    use_swa = getattr(args, 'use_swa', False)
    swa_start = getattr(args, 'swa_start', 80)
    swa_lr = getattr(args, 'swa_lr', 1e-5)
    swa_model = None
    swa_scheduler = None
    swa_n = 0
    if use_swa:
        # SWA model wraps all modules for weight averaging
        print(f"[HIER-MIL] SWA enabled: start={swa_start}, lr={swa_lr}", flush=True)

    # Model selection uses VALIDATION only (joint val_auc + val_f1, gate
    # >= select_start_epoch). The test set is evaluated exactly once, after
    # the final weights are chosen — never inside the training loop.
    best_state = {"epoch": -1, "val_auc": 0.0, "val_f1": 0.0, "val_joint": 0.0}
    patience, counter = 20, 0

    # Append mode: preserves history across resume; fresh header only on new runs.
    _is_resume = os.path.exists(os.path.join(args.output_dir, "last_model.pth"))
    log_path = os.path.join(args.output_dir, "train.log")
    with open(log_path, "a" if _is_resume else "w") as logf:
        if not _is_resume:
            logf.write(f"HIER-MIL  dataset={args.dataset}  fold={args.fold}  seed={args.seed}\n")
            logf.write(f"feature_dim={feature_dim}  n_classes={args.n_classes}\n")
            logf.write(f"IER={args.use_ier_patch}  AHGR={args.use_ahgr}\n")
            logf.write(f"gamma_patch={args.patch_aux_gamma}  gamma_group={args.group_aux_gamma}"
                       f"  warmup={args.aux_warmup_epochs}\n")
            logf.write(f"label_smoothing={args.label_smoothing}  swa={use_swa}\n")
            logf.write(
                f"GRACE={args.use_grace} mode={args.grace_mode} control={args.grace_control} "
                f"routing={args.grace_routing}\n"
            )
            if args.use_grace:
                logf.write(
                    f"grace_lambda_unc={args.grace_lambda_unc} grace_tau={args.grace_tau} "
                    f"grace_warmup_epochs={args.grace_warmup_epochs} "
                    f"grace_alpha_floor={args.grace_alpha_floor} "
                    f"grace_base_ce_weight={args.grace_base_ce_weight} "
                    f"grace_beta={args.grace_beta} "
                    f"grace_beta_ramp_epochs={args.grace_beta_ramp_epochs}\n"
                )
            logf.write("\n")

    # ── resume support: continue an interrupted run from last_model.pth ──
    resume_path = os.path.join(args.output_dir, "last_model.pth")
    start_epoch, counter = 0, 0
    if os.path.exists(resume_path):
        try:
            rck = torch.load(resume_path, map_location=device, weights_only=False)
            # Config-mismatch guard: prevent silently mixing weights trained
            # under different flags (e.g., changed seed between interruptions).
            stored_args = rck.get("args_hash")
            if stored_args is not None:
                import hashlib
                current_hash = hashlib.sha256(
                    json.dumps({k: str(v) for k, v in sorted(vars(args).items())
                                if k != "force_rerun"},
                               sort_keys=True).encode()).hexdigest()
                if stored_args != current_hash:
                    raise SystemExit(
                        f"[HIER-MIL] REFUSING to resume: last_model.pth was "
                        f"trained with different arguments (hash mismatch). "
                        f"Use --force_rerun to start fresh.")
            for name, module in (("basedmodel", basedmodel),
                                 ("super_token_model", super_token_model),
                                 ("classifymodel", classifymodel),
                                 ("ahgr_module", ahgr_module),
                                 ("ier_patch_module", ier_patch_module),
                                 ("grace_module", grace_module),
                                 ("rggs_module", rggs_module)):
                if module is not None and name in rck:
                    module.load_state_dict(rck[name])
            if "optimizer" in rck:
                optimizer.load_state_dict(rck["optimizer"])
            if "scheduler" in rck:
                scheduler.load_state_dict(rck["scheduler"])
            start_epoch = int(rck.get("epoch", -1)) + 1
            best_state = rck.get("best_state", best_state)
            counter = int(rck.get("counter", 0))
            rng = rck.get("rng")
            if rng:
                random.setstate(rng["python"])
                np.random.set_state(rng["numpy"])
                torch.set_rng_state(rng["torch"])
                if torch.cuda.is_available() and rng.get("cuda"):
                    torch.cuda.set_rng_state_all(rng["cuda"])
            print(f"[HIER-MIL] RESUMED from {resume_path} at epoch {start_epoch} "
                  f"(best_val_joint={best_state.get('val_joint', 0.0):.4f})", flush=True)
        except Exception as e:
            print(f"[HIER-MIL] WARNING: failed to load {resume_path} ({e}). "
                  "Falling back to fresh start.", flush=True)
            start_epoch, counter = 0, 0
            best_state = {"epoch": -1, "val_auc": 0.0, "val_f1": 0.0, "val_joint": 0.0}

    # ── atomic per-epoch resume snapshot ──────────────────────────────
    import hashlib
    _args_hash = hashlib.sha256(
        json.dumps({k: str(v) for k, v in sorted(vars(args).items())
                    if k != "force_rerun"}, sort_keys=True).encode()).hexdigest()

    def _save_resume_state(epoch, best_state, counter):
        snap = {
            "epoch": epoch,
            "best_state": best_state,
            "counter": counter,
            "args_hash": _args_hash,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": (torch.cuda.get_rng_state_all()
                         if torch.cuda.is_available() else []),
            },
        }
        for name, module in (("basedmodel", basedmodel),
                             ("super_token_model", super_token_model),
                             ("classifymodel", classifymodel),
                             ("ahgr_module", ahgr_module),
                             ("ier_patch_module", ier_patch_module),
                             ("grace_module", grace_module),
                             ("rggs_module", rggs_module)):
            if module is not None:
                snap[name] = module.state_dict()
        tmp = resume_path + ".tmp"
        torch.save(snap, tmp)
        os.replace(tmp, resume_path)

    # ── training loop ─────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epoch):
        train_auc, train_acc, train_f1, _, _ = train_function(
            inner_args, basedmodel, super_token_model, classifymodel, memory,
            epoch, train_loader, device, criterion, optimizer,
            ahgr_module=ahgr_module, ier_patch_module=ier_patch_module,
            grace_module=grace_module, rggs_module=rggs_module,
            cggr_module=cggr_module,
        )
        val_auc, val_acc, val_f1, _, _ = val_function(
            inner_args, basedmodel, super_token_model, classifymodel, memory,
            val_loader, device, epoch,
            ahgr_module=ahgr_module, ier_patch_module=ier_patch_module,
            grace_module=grace_module, cggr_module=cggr_module,
        )

        log_line = (f"[Epoch {epoch:03d}/{args.epoch}] "
                    f"val_acc={val_acc:.4f} val_auc={val_auc:.4f} val_f1={val_f1:.4f}\n")
        print(log_line.strip(), flush=True)
        with open(log_path, "a") as logf:
            logf.write(log_line)
            grace_log = getattr(inner_args, '_last_grace_log', None)
            if args.use_grace and grace_log:
                logf.write(
                    f"[GRACE epoch {epoch:03d}] "
                    f"loss_base={grace_log.get('loss_base', 0.0):.4f} "
                    f"loss_unc={grace_log.get('loss_unc', 0.0):.4f} "
                    f"lambda_unc_effective={grace_log.get('lambda_unc_effective', 0.0):.4f} "
                    f"beta_effective={grace_log.get('beta_effective', 0.0):.4f} "
                    f"target_mean={grace_log.get('target_mean', 0.0):.4f} "
                    f"target_std={grace_log.get('target_std', 0.0):.4f} "
                    f"unc_mean={grace_log.get('unc_mean', 0.0):.4f} "
                    f"unc_std={grace_log.get('unc_std', 0.0):.4f} "
                    f"alpha_min={grace_log.get('alpha_min', 0.0):.4f} "
                    f"alpha_max={grace_log.get('alpha_max', 0.0):.4f} "
                    f"alpha_entropy={grace_log.get('alpha_entropy', 0.0):.4f} "
                    f"alpha_eff_groups={grace_log.get('alpha_effective_groups', 0.0):.4f} "
                    f"routing_scale_mean={grace_log.get('routing_scale_mean', 0.0):.4f} "
                    f"routing_scale_std={grace_log.get('routing_scale_std', 0.0):.4f} "
                    f"nan_count={grace_log.get('nan_count', 0.0):.0f} "
                    f"single_group_skip_count={grace_log.get('single_group_skip_count', 0.0):.0f} "
                    f"target_flat_count={grace_log.get('target_flat_count', 0.0):.0f}\n"
                )

        val_joint = val_auc + val_f1
        best_val_joint = best_state.get("val_joint", 0.0)
        if epoch >= args.select_start_epoch and val_joint > best_val_joint:
            counter = 0
            best_state.update(dict(
                epoch=epoch, val_auc=val_auc, val_f1=val_f1, val_joint=val_joint,
            ))
            ckpt_state = {
                "basedmodel":        basedmodel.state_dict(),
                "super_token_model": super_token_model.state_dict(),
                "classifymodel":     classifymodel.state_dict(),
                "ahgr_module":       ahgr_module.state_dict(),
                "ier_patch_module":  ier_patch_module.state_dict(),
                "epoch":             epoch,
                "val_joint":         val_joint,
            }
            if grace_module is not None:
                ckpt_state["grace_module"] = grace_module.state_dict()
            if rggs_module is not None:
                ckpt_state["rggs_module"] = rggs_module.state_dict()
            torch.save(ckpt_state, os.path.join(args.output_dir, "best_model.pth"))
        elif epoch >= args.select_start_epoch:
            counter += 1

        # ── SWA: accumulate weights after swa_start ───────────────────
        if use_swa and epoch >= swa_start:
            if swa_model is None:
                # Initialize SWA with current model state dicts
                swa_state = {
                    'basedmodel': {k: v.clone() for k, v in basedmodel.state_dict().items()},
                    'super_token_model': {k: v.clone() for k, v in super_token_model.state_dict().items()},
                    'classifymodel': {k: v.clone() for k, v in classifymodel.state_dict().items()},
                    'ahgr_module': {k: v.clone() for k, v in ahgr_module.state_dict().items()},
                    'ier_patch_module': {k: v.clone() for k, v in ier_patch_module.state_dict().items()},
                }
                if grace_module is not None:
                    swa_state['grace_module'] = {
                        k: v.clone() for k, v in grace_module.state_dict().items()
                    }
                if rggs_module is not None:
                    swa_state['rggs_module'] = {
                        k: v.clone() for k, v in rggs_module.state_dict().items()
                    }
                swa_n = 1
                swa_model = True  # flag that SWA has started
                # Switch to constant SWA learning rate
                for pg in optimizer.param_groups:
                    pg['lr'] = swa_lr
                print(f"[HIER-MIL] SWA started at epoch {epoch}, lr={swa_lr}", flush=True)
            else:
                swa_n += 1
                # Running average: swa_state = swa_state + (current - swa_state) / n
                swa_models = [('basedmodel', basedmodel),
                              ('super_token_model', super_token_model),
                              ('classifymodel', classifymodel),
                              ('ahgr_module', ahgr_module),
                              ('ier_patch_module', ier_patch_module)]
                if grace_module is not None:
                    swa_models.append(('grace_module', grace_module))
                if rggs_module is not None:
                    swa_models.append(('rggs_module', rggs_module))
                for model_name, model_obj in swa_models:
                    for k, v in model_obj.state_dict().items():
                        if v.is_floating_point():
                            swa_state[model_name][k] += (v - swa_state[model_name][k]) / swa_n
                print(f"[HIER-MIL] SWA update #{swa_n} at epoch {epoch}", flush=True)
        else:
            scheduler.step()

        # Early stopping monitors main-path val metrics. With frozen-backbone
        # RGGS those metrics are CONSTANT (backbone unchanged), so stopping
        # would cut gate training in half. Disable ES for this mode.
        _skip_es = args.use_rggs and args.rggs_freeze_backbone
        if not use_swa and not _skip_es and counter >= patience and epoch > 50:
            print(f"[HIER-MIL] Early stop at epoch {epoch}", flush=True)
            break

        _save_resume_state(epoch, best_state, counter)

    # ── decide which weights to use for final test ────────────────────
    # Candidate 1: best-val checkpoint. Candidate 2: SWA average. The winner
    # is decided by VALIDATION joint score — SWA is never adopted silently.
    selection = {"source": "best", "epoch": best_state["epoch"],
                 "val_joint": best_state["val_joint"]}

    def _load_best_checkpoint():
        ckpt_path = os.path.join(args.output_dir, "best_model.pth")
        if not os.path.exists(ckpt_path):
            print("[HIER-MIL] WARNING: best_model.pth not found, using last-epoch weights", flush=True)
            selection["source"] = "last"
            selection["epoch"] = args.epoch - 1
            return
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        basedmodel.load_state_dict(ckpt["basedmodel"])
        super_token_model.load_state_dict(ckpt["super_token_model"])
        classifymodel.load_state_dict(ckpt["classifymodel"])
        ahgr_module.load_state_dict(ckpt["ahgr_module"])
        if "ier_patch_module" in ckpt:
            ier_patch_module.load_state_dict(ckpt["ier_patch_module"])
        if grace_module is not None and "grace_module" in ckpt:
            grace_module.load_state_dict(ckpt["grace_module"])
        if rggs_module is not None and "rggs_module" in ckpt:
            rggs_module.load_state_dict(ckpt["rggs_module"])
        selection["epoch"] = ckpt.get("epoch", best_state["epoch"])
        print(f"[HIER-MIL] Reloaded best ckpt from epoch {selection['epoch']}", flush=True)

    if use_swa and swa_model is not None and swa_n >= 3:
        print(f"[HIER-MIL] Validating SWA-averaged weights (n={swa_n} snapshots)...", flush=True)
        basedmodel.load_state_dict(swa_state['basedmodel'])
        super_token_model.load_state_dict(swa_state['super_token_model'])
        classifymodel.load_state_dict(swa_state['classifymodel'])
        ahgr_module.load_state_dict(swa_state['ahgr_module'])
        ier_patch_module.load_state_dict(swa_state['ier_patch_module'])
        if grace_module is not None and 'grace_module' in swa_state:
            grace_module.load_state_dict(swa_state['grace_module'])
        if rggs_module is not None and 'rggs_module' in swa_state:
            rggs_module.load_state_dict(swa_state['rggs_module'])
        swa_val_auc, swa_val_acc, swa_val_f1, _, _ = val_function(
            inner_args, basedmodel, super_token_model, classifymodel, memory,
            val_loader, device, args.epoch - 1,
            ahgr_module=ahgr_module, ier_patch_module=ier_patch_module,
            grace_module=grace_module,
        )
        swa_val_joint = swa_val_auc + swa_val_f1
        if swa_val_joint > best_state["val_joint"]:
            print(f"[HIER-MIL] SWA accepted: val_joint={swa_val_joint:.4f} "
                  f"> best-ckpt {best_state['val_joint']:.4f}", flush=True)
            selection.update({"source": "swa", "epoch": f"swa_n{swa_n}",
                              "val_joint": swa_val_joint})
            swa_ckpt = {
                'basedmodel':        swa_state['basedmodel'],
                'super_token_model': swa_state['super_token_model'],
                'classifymodel':     swa_state['classifymodel'],
                'ahgr_module':       swa_state['ahgr_module'],
                'ier_patch_module':  swa_state['ier_patch_module'],
                'epoch':             f'swa_n{swa_n}',
            }
            if grace_module is not None and 'grace_module' in swa_state:
                swa_ckpt['grace_module'] = swa_state['grace_module']
            if rggs_module is not None and 'rggs_module' in swa_state:
                swa_ckpt['rggs_module'] = swa_state['rggs_module']
            torch.save(swa_ckpt, os.path.join(args.output_dir, "swa_model.pth"))
        else:
            print(f"[HIER-MIL] SWA rejected: val_joint={swa_val_joint:.4f} "
                  f"<= best-ckpt {best_state['val_joint']:.4f}; keeping best checkpoint", flush=True)
            _load_best_checkpoint()
    else:
        _load_best_checkpoint()

    # ── generate predictions.csv ──────────────────────────────────────
    print("[HIER-MIL] Testing best checkpoint...", flush=True)

    # Frozen-backbone RGGS: val_joint is ~constant, so best_model.pth holds
    # EPOCH-15 gates while the trained gates live only in the running module.
    # Persist and re-load the FINAL gate state for inference diagnostics.
    if args.use_rggs and args.rggs_freeze_backbone:
        torch.save(rggs_module.state_dict(),
                   os.path.join(args.output_dir, "rggs_final.pth"))
        rggs_module.load_state_dict(
            torch.load(os.path.join(args.output_dir, "rggs_final.pth"),
                       map_location=device, weights_only=False))
        print("[RGGS] using FINAL gate weights (rggs_final.pth) for inference",
              flush=True)
        if os.path.exists(os.path.join(args.output_dir, "best_model.pth")):
            ckpt = torch.load(os.path.join(args.output_dir, "best_model.pth"),
                              map_location=device, weights_only=False)
            ckpt["rggs_module"] = rggs_module.state_dict()
            torch.save(ckpt, os.path.join(args.output_dir, "best_model.pth"))
    eval_modules = [basedmodel, classifymodel, super_token_model, ahgr_module, ier_patch_module]
    if grace_module is not None:
        eval_modules.append(grace_module)
    if rggs_module is not None:
        eval_modules.append(rggs_module)
    for m in eval_modules:
        m.eval()

    split_df   = pd.read_csv(args.split_csv)
    test_split = split_df[split_df["split"] == "test"].reset_index(drop=True)

    # Epoch whose effective GRACE beta the selected weights were validated
    # with (SWA / last-epoch fallback → end of training ramp).
    sel_epoch = selection["epoch"] if isinstance(selection["epoch"], int) else args.epoch - 1

    # Same autocast policy as val_function during training so that final-test
    # numbers are numerically consistent with selection.
    use_amp = device.type == 'cuda'

    pred_rows = []
    with torch.no_grad():
        for _, row in test_split.iterrows():
            h5_name = (os.path.basename(row["path"]) if "path" in row and pd.notna(row["path"])
                       else row["slide_id"] + ".h5")
            h5_path = os.path.join(args.feature_dir, h5_name)
            with h5py.File(h5_path, "r") as hf:
                # Feature conversion to float32 happens exactly once inside the
                # canonical boundary (validate_and_batch_input); no pre-boundary
                # .float() here.
                features = torch.from_numpy(hf["features"][:]).to(device)
                coords   = torch.from_numpy(hf["coords"][:]).to(device)

            # Guard: canonical_group_wsi accepts [N,D]/[N,2] or [1,N,D]/[1,N,2].
            # H5 may store [N,2]/[N,D] without the batch dim → unsqueeze.
            if features.dim() == 2:
                features = features.unsqueeze(0)   # [N,D] → [1,N,D]
            if coords.dim() == 2:
                coords = coords.unsqueeze(0)       # [N,2] → [1,N,2]

            if int(inner_args.num_subbags) != CANONICAL_G:
                raise InputContractError(
                    f"canonical grouping is frozen at G={CANONICAL_G}: "
                    f"num_subbags must equal {CANONICAL_G}, got "
                    f"{inner_args.num_subbags}"
                )
            grp_result  = _canonical_group_wsi(
                features, coords,
                slide_id=h5_name,
                cache_root=getattr(args, 'grouping_cache_dir', None),
                rebuild=bool(getattr(args, 'grouping_cache_rebuild', False)),
                groups_num=CANONICAL_G,
                random_state=CANONICAL_RANDOM_STATE,
                n_init=CANONICAL_N_INIT,
                algorithm=CANONICAL_KMEANS_ALGORITHM,
                expected_feature_dim=CANONICAL_FEATURE_DIM,
            )
            feat_groups = [fg.to(device) for fg in grp_result.subbags]

            group_embeddings = []
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                for fg in feat_groups:
                    if ier_patch_module.enabled:
                        fg = ier_patch_module(fg, return_aux=False)
                    h  = basedmodel(fg, first=True)
                    group_embeddings.append(h)

                h_all = torch.cat(group_embeddings, dim=1)         # [1, G, 512]
                grace_pred_diag = None
                grace_beta_eval = 0.0
                if grace_module is not None and args.use_grace:
                    label_tensor = torch.tensor([int(row["label"])], device=device).long()
                    with torch.amp.autocast('cuda', enabled=False):
                        grace_out = grace_module(
                            h_all.float(),
                            label_tensor,
                            control=args.grace_control,
                        )
                    if args.grace_routing == "on":
                        # Match the ramped beta used by val_function at the
                        # selected epoch — never a stronger unseen beta.
                        grace_beta_eval = _grace_beta_eff(
                            args.grace_beta,
                            sel_epoch,
                            getattr(args, 'grace_warmup_epochs', 5),
                            getattr(args, 'grace_beta_ramp_epochs', 5),
                        )
                        h_all, routing_diag = apply_grace_embedding_routing(
                            h_all, grace_out["group_alpha"], grace_beta_eval
                        )
                    else:
                        routing_diag = {}
                    grace_pred_diag = {
                        "grace_beta_effective": grace_beta_eval,
                        "grace_alpha_entropy": grace_out["alpha_entropy"],
                        "grace_alpha_max": grace_out["alpha_max"],
                        "grace_alpha_min": grace_out["alpha_min"],
                        "grace_alpha_effective_groups": grace_out["alpha_effective_groups"],
                        "grace_target_mean": grace_out["target_mean"],
                        "grace_target_std": grace_out["target_std"],
                        "grace_unc_mean": grace_out["unc_mean"],
                        "grace_unc_std": grace_out["unc_std"],
                        "grace_routing_scale_min": routing_diag.get("routing_scale_min", torch.tensor(0.0, device=device)),
                        "grace_routing_scale_max": routing_diag.get("routing_scale_max", torch.tensor(0.0, device=device)),
                        "grace_routing_scale_mean": routing_diag.get("routing_scale_mean", torch.tensor(0.0, device=device)),
                        "grace_routing_scale_std": routing_diag.get("routing_scale_std", torch.tensor(0.0, device=device)),
                    }

                if cggr_module is not None:
                    h_all = cggr_module.route(h_all, feat_groups)
                elif ahgr_module.enabled:
                    h_all = ahgr_module(h_all, return_logits=False)

                rggs_diag = None
                if rggs_module is not None:
                    with torch.amp.autocast('cuda', enabled=False):
                        rggs_aux = rggs_module(h_all.float())
                    _g = rggs_aux["gates"].float().squeeze(0)
                    rggs_diag = {
                        "rggs_gate_mean": _g.mean(),
                        "rggs_gate_std": _g.std() if _g.numel() > 1 else torch.zeros((), device=_g.device),
                        "rggs_gate_min": _g.min(),
                        "rggs_gate_max": _g.max(),
                    }

                for i in range(h_all.shape[1]):
                    memory.msg_states.append(h_all[:, i:i+1, :])

                x   = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
                sf  = super_token_model.stoken_forward(x)
                res = classifymodel(sf)
                memory.clear_memory()

            # Y_prob shape: [1, n_classes]
            # Binary (n_classes=2): prob = P(class=1).
            # Multi-class: store the full prob vector; use argmax for pred.
            y_prob = res["Y_prob"][0].cpu()   # [n_classes]
            if args.n_classes == 2:
                prob = float(y_prob[1])
                pred = int(prob >= 0.5)
            else:
                pred = int(y_prob.argmax().item())
                prob = float(y_prob[pred])   # probability of predicted class for logging

            row_dict = {
                "slide_id": row["slide_id"],
                "label":    int(row["label"]),
                "prob":     prob,
                "pred":     pred,
                "fold":     args.fold,
                "split":    "test",
            }
            if "patient_id" in row and pd.notna(row["patient_id"]):
                row_dict["patient_id"] = str(row["patient_id"])
            # Save individual probabilities for multi-class support
            for c in range(args.n_classes):
                row_dict[f"prob_{c}"] = float(y_prob[c])
            # Raw logits + score (logit_1 - logit_0) để phân tích xếp hạng
            # không bị ảnh hưởng bởi việc softmax float32 tràn về 1.0.
            _lg = res["logits"][0].detach().cpu()
            for c in range(args.n_classes):
                row_dict[f"logit_{c}"] = float(_lg[c])
            if args.n_classes == 2:
                row_dict["score"] = float(_lg[1] - _lg[0])
            if grace_pred_diag is not None:
                for k, v in grace_pred_diag.items():
                    row_dict[k] = float(v.detach().cpu().item()) if hasattr(v, 'detach') else float(v)
                row_dict["grace_control"] = args.grace_control
                row_dict["grace_routing"] = args.grace_routing
            if rggs_diag is not None:
                for k, v in rggs_diag.items():
                    row_dict[k] = float(v.detach().cpu().item())
            pred_rows.append(row_dict)

    pred_df  = pd.DataFrame(pred_rows)
    pred_path = os.path.join(args.output_dir, "predictions.csv")
    pred_df.to_csv(pred_path, index=False, float_format="%.17g")
    print(f"[HIER-MIL] Predictions → {pred_path}", flush=True)

    labels = pred_df["label"].values
    preds  = pred_df["pred"].values

    if args.n_classes == 2:
        # Canonical protocol path: common_evaluator computes SLIDE-level and
        # PATIENT-level metrics (primary), with brier/nll, under one schema.
        repo_root = os.path.dirname(current_dir)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from common_evaluator import evaluate_predictions_csv
        eval_metrics = evaluate_predictions_csv(
            pred_path, args.split_csv, output_json=None, split="test", agg="mean",
        )
        metrics = {k: (float(v) if isinstance(v, (int, float)) else v)
                   for k, v in eval_metrics.items()}
    else:
        from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
        from sklearn.preprocessing import label_binarize

        prob_cols = [f"prob_{c}" for c in range(args.n_classes)]
        probs_all = pred_df[prob_cols].values
        classes   = list(range(args.n_classes))
        labels_one_hot = label_binarize(labels, classes=classes)
        auc = float(roc_auc_score(labels_one_hot, probs_all,
                                  average='macro', multi_class='ovr'))
        f1  = float(f1_score(labels, preds, average='macro', zero_division=0))
        metrics = {
            "slide_accuracy": float(accuracy_score(labels, preds)),
            "slide_auc":      auc,
            "slide_f1":       f1,
            "patient_n":      0,
        }

    metrics.update({
        "best_val_auc": best_state["val_auc"],
        "best_epoch":   best_state["epoch"],
        "selection_source": selection["source"],
        "selection_epoch":  selection["epoch"],
        "selection_val_joint": float(selection["val_joint"]),
    })
    print(f"[HIER-MIL] Test metrics: {json.dumps(metrics, default=str)}", flush=True)

    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    config = vars(args)
    # Volatile control flag must not participate in future resume matching.
    config.pop("force_rerun", None)
    config["feature_dim"] = feature_dim
    config["method"]      = "HIER-MIL"
    config["mamba_backend"] = os.environ.get("MAMBA_BACKEND", "unset")
    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f)

    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# Argument parser
# ──────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="HIER-MIL: IERPatch + AHGR on GMMamba backbone",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Required ──────────────────────────────────────────────────────
    p.add_argument("--fold",        type=int,   required=True)
    p.add_argument("--split_csv",               required=True)
    p.add_argument("--feature_dir",             required=True)
    p.add_argument("--output_dir",              required=True)

    # ── Dataset ───────────────────────────────────────────────────────
    p.add_argument("--dataset",     default="TCGA-ESCA")
    p.add_argument("--n_classes",   type=int,   default=2,
                   help="Number of classes: 2=binary, 3=RCC, 4=Camelyon+")
    p.add_argument("--num_subbags", type=int,   default=10,
                   help="Number of KMeans groups (G)")
    p.add_argument("--mask_ratio",  type=float, default=0.3)

    # ── Canonical grouping cache (R2A) ──────────────────────────────────
    # Legacy joblib '*.pkl' grouping caches are never read. When
    # --grouping_cache_dir is set, grouping is cached as versioned NPZ under
    # that root and reused only if the full identity matches.
    p.add_argument("--grouping_cache_dir", default=None,
                   help="Directory for versioned NPZ grouping caches (R2A). "
                        "When omitted, grouping is computed deterministically.")
    p.add_argument("--grouping_cache_rebuild", action="store_true",
                   help="Regenerate grouping caches atomically even if a "
                        "stale/corrupt entry exists (R2A).")

    # ── Training ──────────────────────────────────────────────────────
    p.add_argument("--epoch",       type=int,   default=100)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--num_workers", type=int,   default=0)
    p.add_argument("--select_start_epoch", type=int, default=15,
                   help="Earliest epoch eligible for best-checkpoint selection "
                        "(joint val_auc+val_f1 gate).")
    p.add_argument("--force_rerun", action="store_true",
                   help="Re-run even if metrics.json already exists in "
                        "--output_dir (overwrites results).")
    p.add_argument("--label_smoothing", type=float, default=0.0,
                   help="Label smoothing ε. Keep 0.0 for headline AUC results."
                        " ε>0 hurts AUC rank ordering (arXiv:2403.14715).")
    p.add_argument("--entropy_reg_weight", type=float, default=0.0,
                   help="Slide-level entropy regularisation λ (Pereyra 2017).")

    # ── IER-Patch args ────────────────────────────────────────────────
    p.add_argument("--use_ier_patch", action="store_true",
                   help="Enable IER-Patch (patch-level entropy routing BEFORE IMM)")
    p.add_argument("--patch_alpha",   type=float, default=0.5,
                   help="Entropy injection strength α for IER-Patch")
    p.add_argument("--patch_tau",     type=float, default=2.0,
                   help="Temperature τ for IER-Patch entropy head (soften probs)")
    p.add_argument("--patch_entropy_mode", default="linear",
                   choices=["linear", "parabola"],
                   help="g(H) function: linear=H, parabola=4H(1-H)")
    p.add_argument("--patch_w_min",   type=float, default=0.5,
                   help="Min routing scale clamp (IER-Patch)")
    p.add_argument("--patch_w_max",   type=float, default=2.0,
                   help="Max routing scale clamp (IER-Patch)")
    p.add_argument("--patch_aux_gamma", type=float, default=0.01,
                   help="γ_patch: weight of patch-level auxiliary CE loss")

    # ── AHGR (group-level) args ───────────────────────────────────────
    p.add_argument("--use_ahgr", action="store_true",
                   help="Enable AHGR group-level reweighting (after IMM, before CSS)")
    # Legacy alias kept for backward compat with old launch scripts
    p.add_argument("--use_hard_group_reweight", action="store_true",
                   help="Alias for --use_ahgr (deprecated, will be removed)")
    p.add_argument("--group_alpha",   type=float, default=0.5,
                   help="Hard-group upweight α (w_hard = 1+α)")
    p.add_argument("--group_beta",    type=float, default=0.3,
                   help="Easy-group downweight β (w_easy = 1-β)")
    p.add_argument("--group_w_min",   type=float, default=0.5)
    p.add_argument("--group_w_max",   type=float, default=2.0)
    p.add_argument("--group_tau",     type=float, default=1.0,
                   help="Temperature τ for AHGR entropy head")
    p.add_argument("--group_entropy_mode", default="linear",
                   choices=["linear", "parabola"])
    p.add_argument("--group_aux_gamma", type=float, default=0.01,
                   help="γ_group: weight of group-level auxiliary CE loss")

    # ── Shared aux loss warmup ────────────────────────────────────────
    p.add_argument("--aux_warmup_epochs", type=int, default=5,
                   help="Linearly ramp γ from 0 → target over this many epochs")

    # ── SWA (Stochastic Weight Averaging) ─────────────────────────────
    p.add_argument("--use_swa", action="store_true",
                   help="Enable SWA for wider optima and better generalization")
    p.add_argument("--swa_start", type=int, default=80,
                   help="Epoch to start SWA weight averaging")
    p.add_argument("--swa_lr", type=float, default=1e-5,
                   help="Constant learning rate during SWA phase")

    # ── Cosine Warm Restarts ──────────────────────────────────────────
    p.add_argument("--use_warm_restarts", action="store_true",
                   help="Use CosineAnnealingWarmRestarts instead of CosineAnnealingLR")
    p.add_argument("--t0", type=int, default=25,
                   help="T_0 for CosineAnnealingWarmRestarts")
    p.add_argument("--t_mult", type=int, default=2,
                   help="T_mult for CosineAnnealingWarmRestarts")

    # ── Ablation ──────────────────────────────────────────────────────
    p.add_argument("--use_random_routing", action="store_true",
                   help="Abl-6: Replace entropy routing weights with random weights")
    p.add_argument("--ahgr_identity", action="store_true",
                   help="AHGR identity control: keep IER+AHGR aux supervision identical "
                        "but force applied group routing weights to 1 (w_eff=1). "
                        "Clean control for 'learned routing == uniform control'.")
    p.add_argument("--router_mode", default="entropy", choices=["entropy", "learned"],
                   help="AHGR router mode: 'entropy' (standard) or 'learned' "
                        "(learned MLP score, end-to-end, no hard top-k).")

    # ── GRACE v1.1 Phase A ────────────────────────────────────────────
    p.add_argument("--use_grace", action="store_true",
                   help="Enable GRACE v1.1 Phase A training-only reliability loss")
    p.add_argument("--grace_mode", default="loo_js", choices=["loo_js"],
                   help="GRACE reliability target mode")
    p.add_argument("--grace_lambda_unc", type=float, default=0.05,
                   help="Target λ for GRACE uncertainty loss after warm-up")
    p.add_argument("--grace_tau", type=float, default=1.0,
                   help="Temperature for GRACE reliability diagnostics")
    p.add_argument("--grace_warmup_epochs", type=int, default=5,
                   help="Epochs with GRACE uncertainty loss held at 0")
    p.add_argument("--grace_alpha_floor", type=float, default=0.1,
                   help="Reliability alpha floor mass for diagnostics")
    p.add_argument("--grace_base_ce_weight", type=float, default=0.1,
                   help="Weight for GRACE uniform group-logit CE branch")
    p.add_argument("--grace_control", default="none",
                   choices=["none", "random_reliability", "reversed_reliability", "uniform", "no_unc_loss"],
                   help="GRACE control mode")
    p.add_argument("--grace_routing", default="off", choices=["off", "on"],
                   help="Enable Phase B embedding residual routing when set to on")
    p.add_argument("--grace_beta", type=float, default=1.0,
                   help="Target GRACE Phase B routing strength after warm-up")
    p.add_argument("--grace_beta_ramp_epochs", type=int, default=5,
                   help="Ramp epochs for GRACE uncertainty loss after warm-up")
    p.add_argument("--grace_eps", type=float, default=1e-8,
                   help="Numerical epsilon for GRACE probability/log normalization")
    p.add_argument("--grace_log_diagnostics", action="store_true",
                   help="Log GRACE scalar diagnostics")
    p.add_argument("--grace_export_group_diagnostics", action="store_true",
                   help="Reserved for separate group_diagnostics.csv export")

    # ── RGGS (Reliability-Gated Group Selection) ──────────────────────
    p.add_argument("--use_rggs", action="store_true",
                   help="Enable RGGS v0: learned soft gates over groups trained "
                        "with an auxiliary sufficiency-exclusion objective. "
                        "Auxiliary-only; the main aggregation path is unchanged.")
    p.add_argument("--rggs_tau", type=float, default=0.9,
                   help="Sufficiency confidence target tau for the keep-bag hinge.")
    p.add_argument("--rggs_delta", type=float, default=0.3,
                   help="Exclusion margin delta for the drop-bag hinge.")
    p.add_argument("--rggs_temperature", type=float, default=1.0,
                   help="Sigmoid temperature for gate sharpness (>1 = softer).")
    p.add_argument("--rggs_lambda_suf", type=float, default=0.5,
                   help="Weight of sufficiency terms (CE + hinge) on keep-bag.")
    p.add_argument("--rggs_lambda_exc", type=float, default=0.3,
                   help="Weight of exclusion hinge on drop-bag.")
    p.add_argument("--rggs_lambda_budget", type=float, default=0.1,
                   help="Weight of the budget term on gate mass.")
    p.add_argument("--rggs_target_frac", type=float, default=0.3,
                   help="Target open-gate fraction for the two-sided budget "
                        "|mean(g) − target_frac| (E2-v2 anti-collapse fix). "
                        "0 disables the two-sided term (legacy one-sided ℓ1).")
    p.add_argument("--rggs_freeze_backbone", action="store_true",
                   help="Freeze warm-started backbone; train RGGS params only.")
    p.add_argument("--rggs_lambda_floor", type=float, default=0.05,
                   help="Weight of the uncertainty entropy-floor penalty "
                        "(anti-collapse; see canonical hier runs: median H≈0.004).")
    p.add_argument("--rggs_h_floor", type=float, default=0.1,
                   help="Floor on normalized group entropy H_g.")
    p.add_argument("--rggs_no_uncertainty", action="store_true",
                   help="Ablation: gate input is h_g only (no uncertainty branch).")
    p.add_argument("--rggs_no_detach_uncertainty", action="store_true",
                   help="Allow gradient flow from RGGS losses into the "
                        "uncertainty readout branch.")
    p.add_argument("--init_from_checkpoint", default=None,
                   help="Warm-start backbone modules (basedmodel/super_token/"
                        "classify/ahgr/ier) from a previous best_model.pth "
                        "before training (two-phase recipe).")

    # ── CGGR (Contribution-Grounded Group Router) ─────────────────────
    p.add_argument("--router", default="ahgr", choices=["ahgr", "cggr"],
                   help="Group router: ahgr (entropy reweight) or cggr "
                        "(learned phi(z_g)->delta_g top-k selection).")
    p.add_argument("--cggr_router_dir", default=None,
                   help="Directory with the trained CGGR router "
                        "(phi.pth + norm.pt + cfg.json) when --router cggr.")

    # ── Legacy args (kept for backward compat with old scripts) ───────
    p.add_argument("--reweight_alpha",      type=float, default=0.5,  help=argparse.SUPPRESS)
    p.add_argument("--reweight_beta",       type=float, default=0.3,  help=argparse.SUPPRESS)
    p.add_argument("--reweight_min",        type=float, default=0.5,  help=argparse.SUPPRESS)
    p.add_argument("--reweight_max",        type=float, default=2.0,  help=argparse.SUPPRESS)
    p.add_argument("--reweight_temperature",type=float, default=1.0,  help=argparse.SUPPRESS)
    p.add_argument("--group_entropy_weight",type=float, default=0.01, help=argparse.SUPPRESS)
    p.add_argument("--patch_entropy_weight",type=float, default=0.01, help=argparse.SUPPRESS)
    p.add_argument("--ier_alpha",           type=float, default=0.5,  help=argparse.SUPPRESS)
    p.add_argument("--diag_log_freq",       type=int,   default=0,    help=argparse.SUPPRESS)

    args = p.parse_args()

    # Merge legacy --use_hard_group_reweight into --use_ahgr
    if args.use_hard_group_reweight and not args.use_ahgr:
        args.use_ahgr = True

    run_fold(args)


if __name__ == "__main__":
    main()
