"""Exploratory paired-decision replay of frozen, metadata-only slide selections.

No training or retuning. Original four policies are replayed from saved E8
trajectories. A fifth policy sorts slides by reference target weight, with
seeded random tie breaking. The evaluator alone receives paired correctness.
The compact prepared inputs support standalone reproduction without raw images.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/decision_extension"
POLICIES = ["missing_cell_prioritized", "uniform_cells", "target_weighted",
            "uniform_groups", "mass_greedy"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    config_path = ROOT / "revision_v5/e8_multimask_config.json"
    source_config = json.loads(config_path.read_text())
    protocol = {
        "status": "exploratory retrospective extension; not preregistered",
        "margin": 0.01, "tolerance": 1e-12, "budget": 10,
        "target": "uniform center-label; slide-equal within each cell",
        "primary_outcome": "fraction certifying a margin-qualified ordering by budget 10",
        "secondary_outcomes": ["first certification budget (right-censored at 10)",
                               "certification before all hidden slides are revealed", "AUWBC"],
        "masks": "all original 427 masks, k=1,2,3,5",
        "seeds": source_config["policy_seeds"], "policies": POLICIES,
        "selection": "four original saved policies; mass-greedy uses metadata weights only",
        "inference": "descriptive fixed-reference results; no independent-cohort claim",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    paths = [ROOT / "results/revision_v5/w2_phikon/final_verified/external_predictions.parquet",
             ROOT / "results/revision_v4_round4/external_predictions.parquet"]
    frames = []
    for path in paths:
        f = pd.read_parquet(path)
        assert len(f) == 5459 and not f.duplicated(["slide_id", "patch_id"]).any()
        assert np.array_equal(f.correct.to_numpy(), (f.pred == f.label).astype(int).to_numpy())
        frames.append(f[["slide_id", "patch_id", "center", "label", "correct"]])
    p = frames[0].merge(frames[1], on=["slide_id", "patch_id"],
                       how="outer", validate="one_to_one", suffixes=("_A", "_B"), indicator=True)
    assert p._merge.eq("both").all()
    assert (p.center_A.astype(str) == p.center_B.astype(str)).all()
    assert (p.label_A.astype(int) == p.label_B.astype(int)).all()
    p["cell"] = p.center_A.astype(str)+"::"+p.label_A.astype(str)
    cells = p.groupby(["slide_id", "cell"], as_index=False).agg(
        correct_A=("correct_A", "mean"), correct_B=("correct_B", "mean"))
    counts = cells.groupby("cell").slide_id.nunique()
    assert len(counts) == 10
    cells["weight"] = cells.cell.map((.1/counts).to_dict())
    cells["contribution"] = cells.weight*(cells.correct_A-cells.correct_B)
    units = cells.groupby("slide_id", as_index=False).agg(
        weight=("weight", "sum"), contribution=("contribution", "sum"))
    ids = units.slide_id.tolist()
    assert len(ids) == 28 and np.isclose(units.weight.sum(), 1)
    index = {s: i for i, s in enumerate(ids)}
    units["slide_index"] = np.arange(len(ids))
    units.to_csv(OUT / "reference_units.csv", index=False)
    masks_path = ROOT / "results/revision_v5/e8_final_verified/mask_family.csv"
    masks = pd.read_csv(masks_path)
    hidden = np.zeros((len(masks), len(ids)), dtype=bool)
    for i, rec in masks.iterrows():
        hidden_ids = set(cells[cells.cell.isin(json.loads(rec.masked_cells_json))].slide_id)
        hidden[i, [index[s] for s in hidden_ids]] = True
        assert len(hidden_ids) == rec.initial_hidden_slides
    mask_index = {m: i for i, m in enumerate(masks.mask_id)}
    manifests = {str(x.relative_to(ROOT)): sha(x) for x in paths+[config_path, masks_path]}
    all_orders, records = [], []
    chunk_index = pd.read_csv(ROOT / "results/revision_v5/e8_final_verified/per_run_trajectory_chunk_index.csv")
    usecols = ["mask_id", "mask_size", "target", "policy", "policy_seed", "step", "acquired_slide"]
    for chunk in chunk_index.itertuples():
        path = Path(chunk.chunk_dir) / "per_run_trajectories.csv"
        assert sha(path) == chunk.per_run_trajectories_sha256
        f = pd.read_csv(path, usecols=usecols)
        f = f[f.target == "primary_uniform_center_label"]
        keys = ["mask_id", "mask_size", "policy", "policy_seed"]
        f = f.sort_values(keys+["step"])
        groups = f.groupby(keys, sort=True).size()
        assert groups.eq(11).all()
        orders = f.acquired_slide.map(index).fillna(-1).astype(int).to_numpy().reshape(-1, 11)
        all_orders.append(orders)
        records.extend(groups.index.tolist())
    meta = pd.DataFrame(records, columns=["mask_id", "mask_size", "policy", "seed"])
    orders = np.concatenate(all_orders)
    assert len(meta) == 427*30*4 and not meta.duplicated().any()
    extra_orders, extra_rows = [], []
    for i, mask in masks.iterrows():
        candidates = np.flatnonzero(hidden[i])
        for seed in protocol["seeds"]:
            # Selector uses weights and IDs only; paired contributions are not an input.
            order = mass_greedy_order(candidates, units.weight.to_numpy(), seed)
            row = np.full(11, -1, dtype=int)
            row[1:1+min(10, len(order))] = order[:10]
            extra_orders.append(row)
            extra_rows.append((mask.mask_id, mask.mask_size, "mass_greedy", seed))
    meta = pd.concat([meta, pd.DataFrame(extra_rows, columns=meta.columns)], ignore_index=True)
    orders = np.concatenate([orders, np.asarray(extra_orders)])
    meta["mask_index"] = meta.mask_id.map(mask_index)
    np.savez_compressed(OUT / "selection_inputs.npz", orders=orders, hidden=hidden)
    meta.to_csv(OUT / "trajectory_index.csv.gz", index=False)
    (OUT / "source_manifest.json").write_text(json.dumps(manifests, indent=2)+"\n")
    print(f"Prepared {len(meta)} trajectories; selection contains no correctness inputs.")


def mass_greedy_order(candidates, weights, seed):
    shuffled = np.random.default_rng(seed).permutation(candidates)
    return shuffled[np.argsort(-weights[shuffled], kind="stable")]


def paired_envelopes(weights, contributions, hidden, orders):
    """Arrays: hidden is (runs, slides), orders is (runs, budget+1), -1=no reveal."""
    initial_mass = hidden @ weights
    initial_known = contributions.sum()-hidden @ contributions
    w = np.append(weights, 0.)
    d = np.append(contributions, 0.)
    take = np.where(orders < 0, len(weights), orders)
    mass = np.maximum(0., initial_mass[:, None]-np.cumsum(w[take], axis=1))
    known = initial_known[:, None]+np.cumsum(d[take], axis=1)
    return known-mass, known+mass, mass


def evaluate():
    protocol = json.loads((OUT / "protocol.json").read_text())
    units = pd.read_csv(OUT / "reference_units.csv")
    meta = pd.read_csv(OUT / "trajectory_index.csv.gz")
    arrays = np.load(OUT / "selection_inputs.npz")
    orders, hidden_by_mask = arrays["orders"], arrays["hidden"]
    hidden = hidden_by_mask[meta.mask_index.to_numpy()]
    w, d = units.weight.to_numpy(), units.contribution.to_numpy()
    assert np.all(np.abs(d) <= w+1e-12)
    # Recreate every added policy order from metadata only, even in portable replay.
    for i, row in meta[meta.policy == "mass_greedy"].iterrows():
        selection = mass_greedy_order(np.flatnonzero(hidden[i]), w, int(row.seed))[:10]
        expected = np.full(11, -1, dtype=int)
        expected[1:1+len(selection)] = selection
        assert np.array_equal(orders[i], expected)
    # Validate membership, duplicate reveals and each fixed-size trajectory.
    assert orders.shape == (len(meta), 11) and (orders[:, 0] == -1).all()
    for j in range(1, 11):
        valid = orders[:, j] >= 0
        assert hidden[np.flatnonzero(valid), orders[valid, j]].all()
        assert not ((orders[:, :j] == orders[:, j, None]) & (orders[:, j, None] >= 0)).any()
    lo, hi, mass = paired_envelopes(w, d, hidden, orders)
    truth = float(d.sum())
    assert np.all(lo <= truth+1e-10) and np.all(hi >= truth-1e-10)
    assert np.all(np.diff(lo, axis=1) >= -1e-10) and np.all(np.diff(hi, axis=1) <= 1e-10)
    positive = lo > protocol["margin"]+protocol["tolerance"]
    negative = hi < -protocol["margin"]-protocol["tolerance"]
    decided = positive | negative
    assert not (positive & (truth <= protocol["margin"])).any()
    assert not (negative & (truth >= -protocol["margin"])).any()
    first = np.where(decided.any(axis=1), decided.argmax(axis=1), np.nan)
    remaining_at_first = mass[np.arange(len(meta)), np.nan_to_num(first).astype(int)]
    meta["certified_b10"] = decided[:, 10]
    meta["first_budget"] = first
    meta["certified_with_unrevealed_mass"] = decided.any(axis=1) & (remaining_at_first > 1e-12)
    meta["auwbc"] = (mass[:, 0]/2+mass[:, 1:10].sum(axis=1)+mass[:, 10]/2)/10
    meta["initial_hidden_slides"] = hidden.sum(axis=1)
    meta.to_csv(OUT / "decision_trajectories.csv.gz", index=False)
    rows, curves = [], []
    for (k, policy), sub in meta.groupby(["mask_size", "policy"]):
        idx = sub.index.to_numpy()
        rows.append({"mask_size": int(k), "policy": policy, "n_runs": len(sub),
                     "certified_b10": float(sub.certified_b10.mean()),
                     "mean_first_budget_among_certified": float(sub.first_budget.mean()),
                     "censored_fraction": float(sub.first_budget.isna().mean()),
                     "early_certification_fraction": float(sub.certified_with_unrevealed_mass.mean()),
                     "mean_auwbc": float(sub.auwbc.mean())})
        for b in range(11):
            curves.append({"mask_size": int(k), "policy": policy, "budget": b,
                           "resolution": float(decided[idx, b].mean()),
                           "mean_single_width": float(mass[idx, b].mean())})
    summary = pd.DataFrame(rows)
    curve = pd.DataFrame(curves)
    summary.to_csv(OUT / "summary.csv", index=False)
    curve.to_csv(OUT / "curves.csv", index=False)
    # Width optimum is checked against every saved policy/seed at every budget.
    greedy = {k: mass[v.index[0]] for k, v in meta[meta.policy == "mass_greedy"].groupby("mask_id")}
    assert all(np.all(mass[i] >= greedy[row.mask_id]-1e-10) for i, row in meta.iterrows())
    old = ROOT / "results/revision_v5/e8_final_verified/figure_data.csv"
    if old.exists():
        ref = pd.read_csv(old)
        ref = ref[ref.target == "primary_uniform_center_label"]
        joined = curve.merge(ref, left_on=["mask_size", "policy", "budget"],
                             right_on=["mask_size", "policy", "step"])
        assert len(joined) == 4*4*11
        assert np.allclose(joined.mean_single_width, joined.mean_primary_width, atol=1e-10)
    verification = {"n_trajectories": len(meta), "reference_gap": truth,
                    "containment_all_steps": True, "nested_all_steps": True,
                    "greedy_selection_recreated_from_metadata": True,
                    "false_margin_declarations": 0, "mass_greedy_width_optimum_checked": True,
                    "input_sha256": {p: sha(OUT/p) for p in ["protocol.json", "reference_units.csv",
                                                          "selection_inputs.npz", "trajectory_index.csv.gz"]}}
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2)+"\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", help="prepare compact inputs from original repository files")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    evaluate()
