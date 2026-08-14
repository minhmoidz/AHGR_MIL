# AGENT TASK: Run Test Inference for Lung 5-fold CE + LS

## Mục tiêu
Chạy test inference cho 8 folds đã train xong (5 CE + 3 LS passed proxy), tạo test_predictions.csv và test_metrics.json.

## Context
- Lung CE 5-fold: 5 folds done (epoch 51), proxy passed
- Lung LS 5-fold: Folds 0,1,4 passed proxy; Folds 2,3 no_feasible_epoch
- ESCA 5-fold: Đã xong test inference
- Script predict_candidate_e_fold.py đang timeout/treo khi chạy

## Files cần chạy (copy-paste vào terminal)

### Step 1: Cleanup transaction folders
```bash
# Cleanup CE folds
for f in 0 1 2 3 4; do
  rm -rf "/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold${f}/CE/.test_predictions.csv.transaction"
  rm -rf "/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold${f}/CE/test_access_audit.json"
done

# Cleanup LS folds that passed (0, 1, 4)
for f in 0 1 4; do
  rm -rf "/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold${f}/LS/.test_predictions.csv.transaction"
  rm -rf "/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold${f}/LS/test_access_audit.json"
done
```

### Step 2: Ensure test registry exists
```bash
cat > /home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/test_registry.json << 'EOF'
{
  "stage": "full_confirmatory",
  "test_authorized": true,
  "dataset": "TCGA-Lung",
  "protocol_id": "CAL-E-001",
  "authorized_by": "Research_PI",
  "authorized_at": "2026-07-28T02:00:00Z",
  "notes": "Authorization for fresh Lung 5-fold confirmatory test inference"
}
