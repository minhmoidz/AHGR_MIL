"""
cggr/probe_jodgs.py — Proxy test for JODGS: closed-form leave-soft-out
marginal s_g alignment + k-sweep AUROC vs entropy/random/oracle.

s_g(pi=1) = (w_g * ||h_g - mu||_2) / (S - w_g + eps)
where mu = sum(w_g * h_g) / S, S = sum(w_g), w_g = AHGR weight (from ckpt).

If s_g alignment (rho) is close to zero, the jointness-through-first-moment
signal is too weak and JODGS should be abandoned.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (os.path.join(REPO,"Meta_Ours"), REPO):
    if p not in sys.path: sys.path.insert(0,p)
from diagnostics.scripts import run_routing_audit_v2 as R
from utils.canonical_grouping import canonical_group_wsi

CKPT_FMT = os.path.join(REPO,"results/canonical/TCGA-Lung/hier_seed42_fold{f}/best_model.pth")
SPLITS = os.path.join(REPO,"splits/canonical/TCGA-Lung")
FEATDIR = os.path.join(REPO,"data/TCGA-Lung/all_features")
KS = [1,2,3,5,7,10]

def spearman(a,b):
    a=np.asarray(a,dtype=float).ravel(); b=np.asarray(b,dtype=float).ravel()
    if a.size<2 or b.size<2 or a.std()==0 or b.std()==0: return float("nan")
    ar=a.argsort(); ri=np.empty_like(ar); ri[ar]=np.arange(ar.size)
    br=b.argsort(); r2=np.empty_like(br); r2[br]=np.arange(br.size)
    return 1.0-6.0*float(np.sum((ri-r2)**2))/(a.size*(a.size*a.size-1))

@torch.no_grad()
def leave_soft_out_marginal(H, w, eps=1e-8):
    """s_g = (w_g * ||h_g - mu||_2) / (S - w_g + eps), pi=1"""
    G,D=H.shape[1],H.shape[-1]
    h=H[0]
    w=w[0] if w.dim()>1 else w
    S=w.sum()
    mu=(w.unsqueeze(-1)*h).sum(dim=0)/(S+eps)
    diff=(h-mu.unsqueeze(0)).norm(dim=-1)
    s=(w*diff)/(S-w+eps)
    return s

@torch.no_grad()
def subset_prob(H, keep, sm, clm):
    Hk=torch.cat([H[:,g:g+1,:] for g in keep],dim=1)
    x=torch.stack([Hk[:,i:i+1,:] for i in range(Hk.shape[1])],dim=1)
    sf=sm.stoken_forward(x); res=clm(sf)
    return float(torch.softmax(res["logits"],dim=-1)[0,1])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--fold",type=int,default=0)
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--limit",type=int,default=0)
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args()

    device=torch.device(args.device)
    torch.set_grad_enabled(False)
    import csv, h5py
    ck=CKPT_FMT.format(f=args.fold)
    bm,clm,sm,ahgr,ier=R.build_modules(device)
    R.load_weights(bm,clm,sm,ahgr,ier,ck)

    with open(os.path.join(SPLITS,f"fold_{args.fold}.csv")) as fh:
        slides=[r for r in csv.DictReader(fh) if r.get("split")=="test"]
    if args.limit>0: slides=slides[:args.limit]

    recs=[]  # {H, y, ent, w, d_abs}
    for ri,r in enumerate(slides):
        sid,y=r["slide_id"],int(round(float(r["label"])))
        fn=os.path.join(FEATDIR,sid+".h5")
        if not os.path.exists(fn): continue
        with h5py.File(fn,"r") as fh:
            feats=torch.from_numpy(np.array(fh["features"]))
            coords=torch.from_numpy(np.array(fh["coords"]))
        if feats.dim()==2: feats=feats.unsqueeze(0)
        if coords.dim()==2: coords=coords.unsqueeze(0)
        grp_res=canonical_group_wsi(feats,coords,slide_id=sid)
        fgs=[fg.to(device) for fg in grp_res.subbags]
        H=R.groups_to_H(ier,bm,fgs,device)
        with torch.no_grad():
            _,aux=ahgr(H,return_aux=True)
        ent=aux["entropy"][0].float().cpu().numpy()
        w=aux["weight"][0].float().cpu()
        _,d_true=R.loo_margin_true(H,w.to(device),sm,clm,torch.tensor([y],device=device))
        d_abs=np.abs(d_true)
        recs.append({"H":H.cpu(),"y":y,"ent":ent,"w":w.numpy(),"d_abs":d_abs,
                     "d_norm":d_abs/(d_abs.max()+1e-8)})
        if ri%50==0: print(f"  extract {ri}/{len(slides)}",flush=True)

    n=len(recs)
    print(f"\nSlides processed: {n}")

    # Compute s_g and correlations
    rho_sg_d, rho_ent_d = [], []
    s_all, e_all, d_all = [],[],[]
    for rec in recs:
        s=leave_soft_out_marginal(rec["H"].to(device),torch.tensor(rec["w"]).to(device))
        s=s.cpu().numpy()
        s=s/(s.max()+1e-8)
        rho_sg_d.append(spearman(s,rec["d_norm"]))
        rho_ent_d.append(spearman(rec["ent"],rec["d_norm"]))
        s_all.append(s); e_all.append(rec["ent"]); d_all.append(rec["d_norm"])

    print(f"Mean per-slide rho(s_g, oracle delta): {np.nanmean(rho_sg_d):.4f}")
    print(f"Mean per-slide rho(entropy, oracle delta): {np.nanmean(rho_ent_d):.4f}")
    print(f"Pooled rho(s_g, delta): {spearman(np.concatenate(s_all),np.concatenate(d_all)):.4f}")
    print(f"Pooled rho(entropy, delta): {spearman(np.concatenate(e_all),np.concatenate(d_all)):.4f}")

    # k-sweep AUROC
    print(f"\nk-sweep slide AUROC (n={n} held-out slides):")
    for k in KS:
        row={}
        for name,key in [("s_g","s"),("entropy","ent"),("oracle_delta","d_norm"),("random","rnd")]:
            ps=[]
            for si,rec in enumerate(recs):
                if key=="s":
                    scores=leave_soft_out_marginal(rec["H"].to(device),torch.tensor(rec["w"]).to(device))
                    scores=scores.cpu().numpy()
                elif key=="rnd":
                    scores=np.random.default_rng(args.seed+si).random(rec["d_norm"].size)
                else:
                    scores=rec[key]
                keep=np.argsort(-scores)[:min(k,len(scores))]
                ps.append(subset_prob(rec["H"].to(device),keep,sm,clm))
            y=[r["y"] for r in recs]
            row[name]=roc_auc_score(y,ps) if len(set(y))>1 else float("nan")
        print(f"  k={k}: "+" | ".join(f"{n}={v:.4f}" for n,v in row.items()),flush=True)

    # Save
    with open(os.path.join(REPO,"soict_cggr/probe_jodgs.json"),"w") as f:
        json.dump({
            "mean_rho_sg_delta":float(np.nanmean(rho_sg_d)),
            "pooled_rho_sg_delta":float(spearman(np.concatenate(s_all),np.concatenate(d_all))),
            "mean_rho_ent_delta":float(np.nanmean(rho_ent_d)),
            "n_slides":n},f,indent=2)

if __name__=="__main__":
    main()