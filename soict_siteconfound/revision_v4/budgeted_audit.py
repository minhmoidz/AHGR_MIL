"""
E8: Target Sensitivity and Budgeted Audit Engine (Revision v4 Round 2).

Addresses F1, F2, F8:
1. Target Sensitivity (F8):
   - Explicitly separates:
     (a) available_cell_renormalized_target: renormalizes over observed cells.
     (b) domain_restricted_balanced_target: restricts to domains supporting ALL required labels.
         If no domain supports all labels, outputs status="EMPTY_TARGET" with retained_domains=[].
   - Uses structured tuple keys (domain, label) throughout.
2. Budgeted Audit (F1 & F2):
   - Separates empirical_missing_cell_mass from finite_reference_uncertainty_width.
   - Revealing a slide reveals only its patches; remaining unrevealed patches in the cell
     retain [0, 1] uncertainty on the finite reference set.
   - Slides can belong to multiple cells; no dropping of secondary cells.
   - Policy selection receives ONLY metadata (slide IDs, domain, cell patch counts, target Q),
     NEVER hidden correctness!
   - Compares clearly defined policies (uniform_groups, uniform_cells, missing_cell_prioritized, target_weighted).
   - Transparently handles censoring without imputing max_budget as completion time.
"""

from typing import Dict, List, Tuple, Any, Optional, Set
import numpy as np
import pandas as pd


def evaluate_target_sensitivity(
    target_q: Dict[Tuple[str, int], float],
    observed_cells: List[Tuple[str, int]],
    required_labels: Optional[List[int]] = None
) -> Dict[str, Any]:
    """
    Evaluates target sensitivity and restricted targets with structured tuple keys.

    Distinguishes:
    (a) available_cell_renormalized_target: renormalizes over whatever cells are observed.
    (b) domain_restricted_balanced_target: restricts to domains that support EVERY label
        in required_labels. If no domain supports all required labels, returns EMPTY_TARGET.
    """
    # Validate target_q
    if not target_q:
        raise ValueError("target_q cannot be empty")
    for c, w in target_q.items():
        if w < 0 or not np.isfinite(w):
            raise ValueError(f"Invalid target weight for cell {c}: {w}")

    # Standardize observed cells as set of tuples (domain, label)
    obs_set = set()
    for c in observed_cells:
        if isinstance(c, tuple) and len(c) == 2:
            obs_set.add((str(c[0]), int(c[1])))
        elif isinstance(c, str):
            # Fallback parse for string representations "(domain, label)"
            clean = c.strip("() ")
            parts = [p.strip().strip("'\"") for p in clean.split(",")]
            if len(parts) == 2:
                obs_set.add((parts[0], int(parts[1])))
            else:
                obs_set.add((c, 0))

    all_domains = sorted(set(str(c[0]) for c in target_q.keys()))
    all_labels = sorted(set(int(c[1]) for c in target_q.keys()))

    if required_labels is None:
        required_labels = all_labels
    req_labels_set = set(int(l) for l in required_labels)

    # 1. Available-cell renormalized target
    retained_cell_mass = sum(target_q.get(c, 0.0) for c in obs_set)
    if retained_cell_mass > 0:
        available_renorm_q = {c: target_q[c] / retained_cell_mass for c in obs_set if c in target_q}
    else:
        available_renorm_q = None

    # 2. Domain-restricted balanced target (F8)
    # A domain is retained if and only if it supports ALL required labels among observed cells
    retained_domains = []
    for d in all_domains:
        domain_obs_labels = {c[1] for c in obs_set if c[0] == d}
        if req_labels_set.issubset(domain_obs_labels):
            retained_domains.append(d)

    if not retained_domains:
        domain_restr_status = "EMPTY_TARGET"
        domain_restr_q = None
        retained_domain_mass = 0.0
    else:
        # Construct class-balanced target on retained domains
        domain_restr_status = "VALID_RESTRICTED_TARGET"
        restr_cells = [(d, l) for d in retained_domains for l in req_labels_set]
        retained_domain_mass = sum(target_q.get(c, 0.0) for c in restr_cells)
        if retained_domain_mass > 0:
            # Balanced weight: equal across retained domains and required labels
            weight_per_cell = 1.0 / len(restr_cells)
            domain_restr_q = {c: weight_per_cell for c in restr_cells}
        else:
            domain_restr_status = "EMPTY_TARGET"
            domain_restr_q = None

    return {
        "status": domain_restr_status,
        "retained_domains": retained_domains,
        "retained_domains_count": len(retained_domains),
        "total_domains_count": len(all_domains),
        "retained_domain_mass": float(retained_domain_mass),
        "retained_cell_mass": float(retained_cell_mass),
        "missing_cell_mass": float(1.0 - retained_cell_mass),
        "domain_restricted_balanced_q": domain_restr_q,
        "available_cell_renormalized_q": available_renorm_q,
    }


class BudgetedAuditor:
    """
    Simulates budgeted data acquisition to resolve identification and finite-sample uncertainty.
    Auditor operates STRICTLY on metadata without access to hidden correctness outcomes.
    Supports both:
      1. Primary slide-equal within-cell uncertainty width:
         w_{s, c} = Q(c) / N_{s, c}
      2. Sensitivity patch-weighted within-cell uncertainty width:
         w_{p, c} = Q(c) / N_{p, c}
    """
    def __init__(
        self,
        target_q: Dict[Tuple[str, int], float],
        slide_metadata: pd.DataFrame,
        slide_id_col: str = "slide_id",
        domain_col: str = "domain",
        label_col: str = "label",
        cost_per_slide: float = 1.0
    ):
        """
        slide_metadata: DataFrame with rows representing patch/item counts per slide.
                        Must contain [slide_id_col, domain_col, label_col].
        """
        self.target_q = target_q
        self.all_cells = sorted(target_q.keys(), key=lambda x: str(x))
        self.cost_per_slide = cost_per_slide

        # Build catalog of slides and their patch and slide distributions across cells
        slide_cell_counts = slide_metadata.groupby([slide_id_col, domain_col, label_col]).size().reset_index(name="n_patches")

        self.slide_catalog = {}
        self.cell_reference_patches = {c: 0 for c in self.all_cells}
        self.cell_reference_slides = {c: 0 for c in self.all_cells}

        for _, row in slide_cell_counts.iterrows():
            s_id = str(row[slide_id_col])
            cell = (str(row[domain_col]), int(row[label_col]))
            n_p = int(row["n_patches"])

            if s_id not in self.slide_catalog:
                self.slide_catalog[s_id] = {
                    "slide_id": s_id,
                    "domain": str(row[domain_col]),
                    "cells": {},
                    "total_patches": 0
                }
            self.slide_catalog[s_id]["cells"][cell] = n_p
            self.slide_catalog[s_id]["total_patches"] += n_p

            if cell in self.cell_reference_patches:
                self.cell_reference_patches[cell] += n_p
                self.cell_reference_slides[cell] += 1

        self.all_slide_ids = sorted(self.slide_catalog.keys())

    def run_policy(
        self,
        policy: str,
        max_budget: int,
        initial_revealed_slides: Optional[List[str]] = None,
        seed: int = 42
    ) -> pd.DataFrame:
        """
        Runs an audit acquisition policy up to max_budget.

        Policies:
        - 'uniform_groups': Randomly select an unrevealed slide.
        - 'uniform_cells': Pick an unrevealed/incomplete cell uniformly, then pick a slide in that cell.
        - 'missing_cell_prioritized': Prioritize cells with 0 revealed slides, then pick uniformly.
        - 'target_weighted': Heuristic prioritizing slides providing highest unrevealed target mass.
        """
        rng = np.random.default_rng(seed)
        revealed_slides = set(str(s) for s in (initial_revealed_slides or []))
        available_slides = [s for s in self.all_slide_ids if s not in revealed_slides]

        # Track revealed patches and slides per cell
        revealed_cell_patches = {c: 0 for c in self.all_cells}
        revealed_cell_slides = {c: 0 for c in self.all_cells}
        for s in revealed_slides:
            for c, n in self.slide_catalog[s]["cells"].items():
                if c in revealed_cell_patches:
                    revealed_cell_patches[c] += n
                    revealed_cell_slides[c] += 1

        history = []
        actual_budget_spent = 0.0

        def get_state(step: int, budget_spent: float, acquired_slide: Optional[str], exhausted: bool):
            # 1. Empirical missing cell mass: sum Q(c) for cells with 0 revealed slides
            miss_mass = sum(self.target_q[c] for c in self.all_cells if revealed_cell_slides[c] == 0)

            # 2. Primary slide-equal uncertainty width: sum Q(c) * (N_s - n_s) / N_s
            prim_width = 0.0
            for c in self.all_cells:
                tot_s = self.cell_reference_slides.get(c, 0)
                rev_s = revealed_cell_slides.get(c, 0)
                if tot_s > 0:
                    unrev_frac_s = max(0.0, 1.0 - (rev_s / tot_s))
                else:
                    unrev_frac_s = 1.0
                prim_width += self.target_q[c] * unrev_frac_s

            # 3. Sensitivity patch-weighted uncertainty width: sum Q(c) * (N_p - n_p) / N_p
            sens_width = 0.0
            for c in self.all_cells:
                tot_p = self.cell_reference_patches.get(c, 0)
                rev_p = revealed_cell_patches.get(c, 0)
                if tot_p > 0:
                    unrev_frac_p = max(0.0, 1.0 - (rev_p / tot_p))
                else:
                    unrev_frac_p = 1.0
                sens_width += self.target_q[c] * unrev_frac_p

            return {
                "step": step,
                "budget_axis": step * self.cost_per_slide,
                "budget_spent": budget_spent,
                "actual_budget_spent": budget_spent,
                "acquired_slide": acquired_slide,
                "empirical_missing_cell_mass": float(miss_mass),
                "finite_reference_uncertainty_width": float(prim_width),
                "finite_reference_uncertainty_width_primary": float(prim_width),
                "finite_reference_uncertainty_width_sensitivity": float(sens_width),
                "full_support_achieved": bool(miss_mass == 0.0),
                "zero_uncertainty_achieved": bool(np.isclose(prim_width, 0.0, atol=1e-7)),
                "zero_uncertainty_achieved_primary": bool(np.isclose(prim_width, 0.0, atol=1e-7)),
                "zero_uncertainty_achieved_sensitivity": bool(np.isclose(sens_width, 0.0, atol=1e-7)),
                "pool_exhausted": exhausted,
            }

        # Step 0
        history.append(get_state(0, 0.0, None, False))

        for step in range(1, max_budget + 1):
            if not available_slides:
                # Pool exhausted early: do not artificially increment budget_spent!
                state = get_state(step, actual_budget_spent, None, True)
                history.append(state)
                continue

            if policy == "uniform_groups":
                chosen_idx = rng.integers(0, len(available_slides))
                chosen_slide = available_slides.pop(chosen_idx)

            elif policy == "uniform_cells":
                # Find cells with unrevealed slides
                incomplete_cells = [c for c in self.all_cells if revealed_cell_slides[c] < self.cell_reference_slides[c]]
                if incomplete_cells:
                    target_cell = incomplete_cells[rng.integers(0, len(incomplete_cells))]
                    candidates = [s for s in available_slides if target_cell in self.slide_catalog[s]["cells"]]
                    if candidates:
                        chosen_slide = candidates[rng.integers(0, len(candidates))]
                        available_slides.remove(chosen_slide)
                    else:
                        chosen_slide = available_slides.pop(rng.integers(0, len(available_slides)))
                else:
                    chosen_slide = available_slides.pop(rng.integers(0, len(available_slides)))

            elif policy == "missing_cell_prioritized":
                # Prioritize cells with zero revealed slides first
                zero_cells = [c for c in self.all_cells if revealed_cell_slides[c] == 0]
                if zero_cells:
                    target_cell = zero_cells[rng.integers(0, len(zero_cells))]
                    candidates = [s for s in available_slides if target_cell in self.slide_catalog[s]["cells"]]
                    if candidates:
                        chosen_slide = candidates[rng.integers(0, len(candidates))]
                        available_slides.remove(chosen_slide)
                    else:
                        chosen_slide = available_slides.pop(rng.integers(0, len(available_slides)))
                else:
                    # Fallback to uniform among incomplete cells
                    chosen_slide = available_slides.pop(rng.integers(0, len(available_slides)))

            elif policy == "target_weighted":
                # Heuristic: score candidate slides by unrevealed target mass in cells they touch
                scores = []
                for s in available_slides:
                    score = 0.0
                    for c in self.slide_catalog[s]["cells"]:
                        tot_s = self.cell_reference_slides.get(c, 0)
                        if tot_s > 0:
                            unrev_s = max(0, tot_s - revealed_cell_slides[c])
                            score += self.target_q.get(c, 0.0) * (unrev_s / tot_s)
                    scores.append(score)

                scores = np.array(scores, dtype=float)
                if scores.sum() <= 0:
                    chosen_slide = available_slides.pop(rng.integers(0, len(available_slides)))
                else:
                    probs = scores / scores.sum()
                    chosen_idx = rng.choice(len(available_slides), p=probs)
                    chosen_slide = available_slides.pop(chosen_idx)
            else:
                raise ValueError(f"Unknown policy {policy}")

            revealed_slides.add(chosen_slide)
            actual_budget_spent += self.cost_per_slide
            for c, n in self.slide_catalog[chosen_slide]["cells"].items():
                if c in revealed_cell_patches:
                    revealed_cell_patches[c] += n
                    revealed_cell_slides[c] += 1

            rec = get_state(step, actual_budget_spent, chosen_slide, False)
            history.append(rec)

        df_hist = pd.DataFrame(history)
        df_hist["policy"] = policy
        return df_hist


def compute_auwbc(df_hist: pd.DataFrame, max_budget: float, metric: str = "finite_reference_uncertainty_width") -> float:
    """
    Computes Area Under Width-Budget Curve (AUWBC) via trapezoidal integration.
    Normalized by max_budget so AUWBC is in [0, 1].
    Evaluated along budget_axis (evaluation horizon).
    """
    budgets = df_hist["budget_axis"].values
    widths = df_hist[metric].values
    return float(np.trapezoid(widths, budgets) / max(1.0, max_budget))
