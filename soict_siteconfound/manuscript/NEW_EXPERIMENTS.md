# New and updated experiments

## Target-Q and bounded-utility sensitivity

- Status: **[NEW VERIFIED RESULT]**, post-hoc.
- Training: none.
- Input predictors: frozen five-fold patient OOF files for MIL-A, MIL-B and Mean-Logistic.
- Evaluation unit: patient; slide probabilities were already aggregated to patients in the frozen inputs.
- Fold aggregation: patient-count weights.
- Margin: 0.01.
- Random seeds: none; the computation is deterministic.
- Command from repository root:

```bash
python soict_siteconfound/target_q_pairwise_sensitivity.py
```

- Output directory: `soict_siteconfound/results/revision_target_q/`
  - `target_summary.csv`
  - `pairwise_target_sensitivity.csv`
  - `bounded_utility_sensitivity.csv`
  - `manifest.json`
- Test: `soict_siteconfound/test_target_q_pairwise_sensitivity.py`.

The bounded utility is (1-(p-y)^2\in[0,1]). It is not AUROC. All seven accuracy targets and both reported Brier-utility targets leave 0/3 generic pairs resolved.

## Certification geometry figure

- Status: deterministic visualization of the stated rule; no empirical data are generated.
- Command:

```bash
MPLCONFIGDIR=/tmp/mpl-cabv python soict_siteconfound/make_certification_overview.py
```

- Outputs:
  - `manuscript/figures/fig_cabv_protocol_geometry.pdf`
  - `manuscript/figures/fig_cabv_protocol_geometry.png`

## Excluded model artifacts

ACMIL, IBMIL, MambaMIL and GMMamba artifacts were found only for fold 0 under `results/sota_canonical/`. They do not provide the same paired five-fold OOF protocol and may not share feature/provenance settings. They were excluded rather than reported as independent model-family evidence.

