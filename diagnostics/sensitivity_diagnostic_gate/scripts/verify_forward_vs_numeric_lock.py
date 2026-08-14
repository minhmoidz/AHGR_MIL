#!/usr/bin/env python3
"""
verify_forward_vs_numeric_lock.py — Mechanism check (NOT new analysis).

Confirms that the exact forward path used by run_sensitivity_gate.py
(int64 coords -> CanonicalGrouping -> IERPatch(trained) -> basedmodel -> AHGR -> CSS)
reproduces the LOCKED canonical per-slide m_pred in
diagnostics/canonical_numeric_lock/canonical_full_hier_predictions.csv.

This is a build-time sanity check of the reused helper only; the outer-test
predictions are used purely to verify the mechanism, not for gate statistics
(all gate statistics are computed on outer-train slides).
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd, torch, time
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GATE = os.path.dirname(_SCRIPTS)
_REPO = os.path.abspath(os.path.join(_GATE, "..", ".."))
sys.path[:0] = [
    os.path.join(_REPO, "Meta_Ours"),
    os.path.join(_SCRIPTS, "..", "..", "scripts"),
    os.path.join(_REPO, "MambaMIL", "MambaMIL"),
    os.path.join(_REPO, "GMMamba", "GMMamba"),
    os.path.join(_REPO, "diagnostics"),
]
os.environ.setdefault("MAMBA_BACKEND", "native")
import importlib.util
spec = importlib.util.spec_from_file_location("sg", os.path.join(_SCRIPTS, "run_sensitivity_gate.py"))
sg = importlib.util.module_from_spec(spec); spec.loader.exec_module(sg)

def main():
    ref = pd.read_csv(os.path.join(_REPO, "diagnostics", "canonical_numeric_lock", "canonical_full_hier_predictions.csv"))
    print(f"reference rows: {len(ref)}", flush=True)
    # verify on all 1043 test slides (mechanism check only)
    dev = sg.DEV
    errs = []
    for fold in range(5):
        modules = sg.load_fold_modules(fold, dev)
        basedmodel, classifymodel, super_token_model, memory, ahgr, ier = modules
        sub = ref[ref["fold"] == fold]
        for r in sub.itertuples():
            sid = r.slide_id
            feats_t, coords_raw = sg.load_slide(sid)
            H = sg.compute_H(feats_t, coords_raw, basedmodel, ier, dev)
            with torch.no_grad():
                h_prime, aux = ahgr(H, return_aux=True)
                logits = sg.run_css(h_prime, super_token_model, classifymodel, memory, dev)
            m_pred, p1 = sg.f64_pair(logits)
            err = abs(m_pred - r.m_pred)
            errs.append((fold, sid, m_pred, r.m_pred, err, p1, r.p1_f64))
            if len(errs) % 300 == 0:
                print(f"  {len(errs)} slides... max_err={max(e[4] for e in errs):.2e}", flush=True)
    df = pd.DataFrame(errs, columns=["fold", "slide_id", "m_pred", "ref_m_pred", "abs_err", "p1", "ref_p1"])
    df.to_csv(os.path.join(_GATE, "_forward_verification.csv"), index=False)
    print("max abs err m_pred:", df.abs_err.max())
    print("frac < 1e-3:", (df.abs_err < 1e-3).mean())
    print("frac < 1e-2:", (df.abs_err < 1e-2).mean())
    print("p1 max err:", (df.p1 - df.ref_p1).abs().max())

if __name__ == "__main__":
    main()
