# Candidate A Exploratory Gate Status

Status: EXPLORATORY / DIAGNOSTIC ONLY

- Available audited rows: 169
- Blocked rows: 16
- Exclusions/unavailable rows: 16
- Validation recovery blocked: False
- Reason: 48 validation prediction sidecars recovered via replay-verified checkpoint export

This gate report does not permit confirmatory claims. It only summarizes whether the locked exploratory Candidate A pipeline can proceed to checkpoint-only validation recovery.

Next required action: fit per-fold validation temperature scaling and produce confirmatory Candidate A report

## Direct ESCA pooled row for Ours

- AUROC: 0.974915824915825
- AUPRC: 0.9807386961958479
- ECE10: 0.02592574335180984
- Brier: 0.050920933559940214
- NLL: 0.19457008652819938

## Direct Lung pooled row for Ours

- AUROC: 0.9595154734596965
- AUPRC: 0.9713137743489222
- ECE10: 0.0446086286047511
- Brier: 0.06911049230479147
- NLL: 0.264530933089414
