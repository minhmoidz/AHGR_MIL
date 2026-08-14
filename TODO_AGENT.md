# TODO LIST - Candidate E Project Execution

## ⚡ URGENT - Debug predict script (blocker cho test inference)
- [x] Thêm logging vào predict script để biết treo ở đâu
- [x] Thử load checkpoint với `weights_only=False`
- [x] Xây dựng script `scripts/run_lung_test_inference_all.py` sử dụng `TestSlideDataset` & `create_model`

## ✅ TASK 1: Fold 0 Audit (Data Leakage Check) - 1h, không cần GPU
- [x] **File:** `/home/minhtt/Gmmamba_ours/results/candidate_e/audit_fold0.md` (*Xác nhận 0% patient leakage*)

## ✅ TASK 2: Paper Skeleton - 2h, không cần GPU  
- [x] **Files:** `/home/minhtt/Gmmamba_ours/paper_candidate_e/main.tex`, `references.bib`

## ✅ TASK 3: Research Sweep Analysis - 30min, CPU only
- [x] **File:** `/home/minhtt/Gmmamba_ours/results/candidate_e/research/sweep_summary.csv`

## ✅ TASK 4: Multi-Cohort Bootstrap (ESCA only) - 10min
- [x] **File:** `/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/pooled_bootstrap_esca.json`

## ✅ TASK 5: Temperature Scaling Comparison (ESCA) - 20min
- [x] **File:** `/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/ts_comparison.csv`

## ✅ TASK 6: Lung Test Inference - 5 CE + 5 LS (100% Completed)
- [x] **Files:** 10 files test_predictions.csv + test_metrics.json (647 test slides)

## ✅ TASK 7: Full Multi-Cohort Bootstrap - 10min
- [x] **File:** `/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/pooled_bootstrap.json` (Pass NLL reduction gate p<0.001)

## ✅ TASK 8: Full TS Comparison - 20min
- [x] **File:** `/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/ts_comparison.csv`

## ✅ TASK 9: Final Integration & Paper Writing
- [x] **Command:** Kiểm tra toàn bộ deliverables & tổng hợp kết quả số liệu bài báo
