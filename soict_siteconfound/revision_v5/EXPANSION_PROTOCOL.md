# CABV / SoICT 2026 Expansion Protocol — Revision v5

**Frozen:** 2026-09-08, before the v5 E8 smoke run. This is a prospective protocol for the
v5 executions only. It is not a preregistration of earlier CABV work. The target family,
policy set, 10-slide horizon, and the decision to test a pathology encoder were informed by
revision-v4 findings and are disclosed as retrospective design influences.

## Scope and frozen inputs

The E8 expansion uses the frozen PathoROB-Camelyon reference predictions at
`results/revision_v4_round4/external_predictions.parquet`. Its 10-cell universe is the five
medical centers crossed with biological label `{0,1}`. The reference contains 5,459 patches,
28 slides, and 25 derived grouping keys. Derived keys are not treated as verified independent
patients: CAMELYON17 has a patient grouping, while biological identity for CAMELYON16 remains
`NOT_ASSESSED`.

The prediction table's `correct` column is evaluator-only. Before each acquisition trajectory,
the policy receives only slide ID, center, label, target weights, metadata-derived counts, and
cost. It receives neither correctness nor prediction scores. After selection, the evaluator
uses the revealed IDs and their outcomes to recompute finite-reference bounds with the shared
engine. The runner asserts that reference truth lies in every evaluated completion interval.

## E8 multi-mask / multi-target design

The primary target is uniform center × label. The secondary target is the reference **slide**
center marginal, multiplied by a label-uniform distribution inside each center. The latter is a
target-sensitivity benchmark, not an estimate of a deployment population. Within-cell weighting
is slide-equal for the primary estimand and patch-weighted for sensitivity. Q remains fixed for
each trajectory and is never renormalized after masking.

Masks are lexicographic combinations of metadata-derived cell IDs and are selected without
accuracy, errors, predictions, or policy outcomes. We enumerate all 10 one-cell and all 45
two-cell masks. Three-cell (120) and five-cell (252) families are enumerated only if the pre-run
smoke predicts a full run within the remaining science budget; otherwise an amendment, written
before the final run, fixes a metadata-only random sample and seed. The frozen candidate policy
seeds are the 30 values in `e8_multimask_config.json`, shared by every mask and policy.

The policies are unchanged from v4: `uniform_groups`, `uniform_cells`,
`missing_cell_prioritized`, and the heuristic `target_weighted`. No bonuses, seeds, or policy
definitions will be tuned after results are viewed.

Each slide costs one unit. The plotting horizon is 10 slides. Every trajectory reports both this
horizon and actual spend; when a pool exhausts early, later plotting points retain the last
actual spend and are marked exhausted. Primary analysis is finite-reference width by budget,
not support completion. Empirical missing-cell mass and support completion are separate
diagnostics. AUWBC uses trapezoidal integration on budgets 0–10, divided by 10. Predeclared
width thresholds are 0.50, 0.25, 0.10, and 0.00. A threshold not reached is censored, never
converted to a success at budget 10.

Outputs are reported per mask, then aggregated by mask size, target, policy, and weighting.
Paired policy differences use exactly the same masks and seeds. Masks and seeds are repeated
algorithmic conditions, not independent patients or cohorts; aggregate variation is descriptive
over this fixed mask family. All policies and null or unfavorable outcomes are retained.

## W2 pathology encoder protocol

One pathology-pretrained encoder may be added only after its official weights, license/access,
revision/hash, and CPU feasibility are documented before external accuracy is inspected. The
dataset, frozen split/grouping keys, label universe, target Q, and E8 mask family remain the
same. Features must be stored with explicit sample IDs and validated against dataset hash,
labels, and ordering. A separate linear head is fit on train; validation can only apply a
predeclared head rule. No reference data selects an encoder, C, threshold, or preprocessing.
If a fairer tuning rule changes, ResNet receives the same new rule as a new version; v4 stays
untouched. A gated checkpoint will not have terms accepted on the user's behalf.

## Exclusions and stop rules

No canonical dataset, features, checkpoint, split, or prediction file is modified. Cached v4
features may reproduce v4 but do not count as fresh feature extraction. W3 (Tolkach ESCA) is
deferred unless W1 and W2 are end-to-end or W2 has a documented access block, its license and
biological metadata are verified, its grouping limitation is disclosed, and a measured run fits
the remaining science time. No encoder or dataset is started after 2026-09-12. Science freezes
on 2026-09-13; 14–15 September are reserved for writing, fresh-output reproduction, and PDF
checks.

The machine-readable controlling configuration is
`revision_v5/e8_multimask_config.json`; the E8 runner copies it with hashes to its output before
any policy run.
