"""Known-truth simulation of evaluation bias under site--label correlation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score

try:
    from .identifiability_certificate import support_certificate
except ImportError:  # pragma: no cover
    from identifiability_certificate import support_certificate


def generate(rng, n_sites, n_per_site, rho, biology_strength, site_strength,
             standardized=False, site_offset=0):
    """Generate independent patients with biological and one-hot site signals."""
    rows, features = [], []
    for local_site in range(n_sites):
        site = local_site + site_offset
        if standardized:
            labels = np.tile([0, 1], int(np.ceil(n_per_site / 2)))[:n_per_site]
            rng.shuffle(labels)
        else:
            preferred = site % 2
            probability_one = ((1 + rho) / 2 if preferred == 1 else (1 - rho) / 2)
            labels = rng.binomial(1, probability_one, size=n_per_site)
        biological = rng.normal(size=(n_per_site, 4))
        biological[:, 0] += biology_strength * (2 * labels - 1)
        site_vector = np.zeros((n_per_site, 12), dtype=float)
        site_vector[:, site] = site_strength
        noise = rng.normal(scale=1.0, size=(n_per_site, 4))
        x = np.concatenate([biological + noise, site_vector], axis=1)
        features.append(x)
        for index, label in enumerate(labels):
            token = f"s{site}-p{index}"
            rows.append({"slide_id": token, "patient_id": token,
                         "tss": f"site-{site}", "label": int(label)})
    return np.concatenate(features), pd.DataFrame(rows)


def wilson_interval(successes, n, z=1.959963984540054):
    phat = successes / n
    denominator = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denominator
    radius = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denominator
    return float(center - radius), float(center + radius)


def evaluate(seed, rho, biology_strength, site_strength, n_per_site=100):
    rng = np.random.default_rng(seed)
    train_x, train = generate(rng, 8, n_per_site, rho, biology_strength,
                              site_strength)
    observed_x, observed = generate(rng, 8, n_per_site, rho, biology_strength,
                                    site_strength)
    # A large independent Monte Carlo target approximates the conditional
    # ground-truth risk without adding test-set-sized noise to CI coverage.
    target_x, target = generate(rng, 8, 2000, rho, biology_strength,
                                site_strength, standardized=True)
    unseen_x, unseen = generate(rng, 2, n_per_site, rho, biology_strength,
                                site_strength, standardized=True, site_offset=8)
    model = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    model.fit(train_x, train.label)
    observed_pred = model.predict(observed_x)
    target_pred = model.predict(target_x)
    unseen_pred = model.predict(unseen_x)
    observed_accuracy = float(accuracy_score(observed.label, observed_pred))
    target_accuracy = float(accuracy_score(target.label, target_pred))
    ci_low, ci_high = wilson_interval(int((observed_pred == observed.label).sum()),
                                      len(observed))
    certificate = support_certificate(train)
    site_mapping = train.groupby("tss").label.agg(
        lambda values: int(values.value_counts().index[0])
    )
    site_only = observed.tss.map(site_mapping).astype(int)
    return {
        "seed": seed, "rho": rho, "biology_strength": biology_strength,
        "site_strength": site_strength,
        "patient_disjoint_observed_accuracy": observed_accuracy,
        "patient_disjoint_observed_balanced_accuracy": float(
            balanced_accuracy_score(observed.label, observed_pred)
        ),
        "oracle_site_standardized_accuracy": target_accuracy,
        "unseen_site_standardized_accuracy": float(
            accuracy_score(unseen.label, unseen_pred)
        ),
        "reported_minus_target_bias": observed_accuracy - target_accuracy,
        "observed_ci_low": ci_low, "observed_ci_high": ci_high,
        "observed_ci_covers_target_estimand": ci_low <= target_accuracy <= ci_high,
        "site_only_observed_accuracy": float(accuracy_score(observed.label, site_only)),
        "positivity_coverage": certificate["positivity_coverage"],
        "target_support_complete": certificate[
            "full_site_label_target_support_complete"
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--n-per-site", type=int, default=100)
    ap.add_argument("--out-dir", default="soict_siteconfound/results/simulation")
    args = ap.parse_args()
    rows = []
    for seed in range(args.seeds):
        for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
            for biology in (0.25, 0.75, 1.5):
                for site in (0.5, 1.5, 3.0):
                    rows.append(evaluate(seed, rho, biology, site, args.n_per_site))
    frame = pd.DataFrame(rows)
    output = Path(args.out_dir); output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "simulation_runs.csv", index=False)
    grouped = frame.groupby(["rho", "biology_strength", "site_strength"])
    summary = grouped.agg(
        n=("seed", "size"),
        mean_reported_accuracy=("patient_disjoint_observed_accuracy", "mean"),
        mean_target_accuracy=("oracle_site_standardized_accuracy", "mean"),
        mean_unseen_accuracy=("unseen_site_standardized_accuracy", "mean"),
        mean_bias=("reported_minus_target_bias", "mean"),
        sd_bias=("reported_minus_target_bias", "std"),
        target_ci_coverage=("observed_ci_covers_target_estimand", "mean"),
        mean_site_only_accuracy=("site_only_observed_accuracy", "mean"),
        mean_positivity_coverage=("positivity_coverage", "mean"),
        target_support_complete_rate=("target_support_complete", "mean"),
    ).reset_index()
    summary.to_csv(output / "simulation_summary.csv", index=False)
    headline = (frame.groupby("rho").agg(
        reported_accuracy=("patient_disjoint_observed_accuracy", "mean"),
        target_accuracy=("oracle_site_standardized_accuracy", "mean"),
        bias=("reported_minus_target_bias", "mean"),
        target_ci_coverage=("observed_ci_covers_target_estimand", "mean"),
        positivity_coverage=("positivity_coverage", "mean"),
    ).reset_index().to_dict(orient="records"))
    with open(output / "headline.json", "w") as stream:
        json.dump(headline, stream, indent=2)
    print(json.dumps(headline, indent=2))


if __name__ == "__main__":
    main()
