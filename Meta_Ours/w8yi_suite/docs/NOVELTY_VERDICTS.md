# Novelty Verdicts — chốt sau deep-research vòng 2

Ngày: 2026-06-01 · Nguồn: deep-research round-2 (anti-scoop) · Trạng thái: LOCKED framing

> Cả 4 bài **GIỮ**, nhưng framing cũ đã bị chiếm một phần → mỗi bài xoay sang phần chưa ai làm.
> Thứ tự ưu tiên: **P1 → P3 → P4 → P2**.

---

## P1 — Token Economy · GIỮ
- **Đừng bán:** "một selector token mới" (bị PATHS / PTCMIL / TC-SSA lấn).
- **Bán:** *benchmark/protocol đầu tiên về budget-retention trên full-coverage public feature bags (W8Yi)* —
  Pareto cost–performance, **full-bag teacher làm upper-bound**, so sánh apples-to-apples
  {random, attention top-k, k-center/FPS, learned selector} dưới **một budget protocol chung**, + phân tích
  rare-region failure.
- **Khác đối thủ:** PATHS = raw WSI + survival, không phải budget-curve trên derived bags; TC-SSA = VLM/reasoning;
  PTCMIL = aggregator, không hỏi "bao nhiêu token là đủ".
- **Baseline bắt buộc:** CLAM, TransMIL, random, attention top-k, k-center/FPS, (PATHS/PTCMIL nếu tái hiện được).
- **Mục tiêu số:** chưa ai công bố "≥95% AUROC ở 10–20% token trên TCGA full-coverage" → khe trống còn nguyên.
- **Rủi ro:** Thấp.

## P3 — Leave-One-TSS-Out DG · GIỮ ĐỘC LẬP (viết HẸP)
- **Đừng bán:** "phát hiện site bias" (đã quá cũ: Stacke 2019, ScanGen, scanner-benchmark 2026, Howard 2021).
- **Bán:** *public barcode-derived leave-one-TSS-out benchmark trên UNI2-h feature bags + feature-only DG
  baselines (ERM/DANN/IRM/CORAL) + endpoint **calibration-drift theo site*** (góc cali ít người làm nhất).
- **Khác đối thủ:** HASD/ScanGen không dùng TCGA TSS, không feature-only W8Yi, không LOSO-TSS.
- **Baseline bắt buộc:** ERM, DANN, IRM, (CORAL / HASD-like nếu đủ lực).
- **Mục tiêu số:** không có benchmark công khai nào đã báo worst-site / LOSO-TSS trên UNI2-h → khe trống.
- **Venue:** **DART** (đã verify là MICCAI workshop recurring) — fit tốt nhất.
- **Rủi ro:** Vừa. **PHẢI verify Howard et al. 2021 trước khi viết related work.**

## P4 — Region-Prototype Retrieval + Atlas · GIỮ
- **Đừng bán:** "morphology atlas" (HPL chiếm) HOẶC "retrieval" thuần (Yottixel/SISH/RetCCL chiếm).
- **Bán:** *retrieval-first + region-prototype grounding ("vì sao giống", neo về không gian slide + QC overlay)
  + atlas là sản phẩm phụ*.
- **Hook động lực mạnh:** retrieval pathology CHƯA solved — Alfasly 2024 top-5 F1 ~27–42%; study 2026 (~9.4k slides)
  model tốt nhất chỉ ~68%, không kiến trúc nào thắng ổn định.
- **Baseline bắt buộc:** Yottixel, SISH, RetCCL, zero-shot FM retrieval, + 1 interpretability MIL (ProtoMIL/Concept MIL).
- **Rủi ro:** Vừa.

## P2 — Pan-cancer Hierarchical + Open-set · GIỮ (stretch, ứng viên BỎ nếu thiếu thời gian)
- **Đừng bán:** "hierarchical pan-cancer" (PathTree chiếm hierarchy; TITAN/CHIEF/PathOrchestra đã mạnh pan-cancer).
- **Bán:** *safe-abstention pan-cancer 33-class slide-level* — **open-set rejection + calibration là lõi**,
  hierarchy chỉ là cơ chế phụ.
- **Yêu cầu sống còn:** phải thắng **cả** MIL cũ (CLAM/TransMIL) **lẫn** FM baselines (TITAN/CHIEF embeddings)
  ở calibration/rejection, không chỉ accuracy. Nếu không gói đủ hierarchy+reject+calib → paper mỏng.
- **Baseline bắt buộc:** flat CLAM, flat TransMIL, PathTree (nếu tái hiện), energy-reject, temp-scaled flat,
  linear/few-shot head trên TITAN/CHIEF-like embeddings.
- **Rủi ro:** **Cao (mỏng nhất).** Xếp cuối; cân nhắc bỏ nếu lịch căng.

---

## Còn phải kiểm tay (trước khi viết / nộp)
1. **arXiv ID nghi bịa:** TC-SSA `2603.01143`, Thiringer `2601.04163` (ID tương lai) + con số kèm theo. Verify tồn tại.
2. **Howard et al. 2021** (Nat Commun?) — tra DOI, related-work bắt buộc P3.
3. **CFP workshop:** chỉ DART đã verify. Tra tay COMPAYL/MILLanD/GRAIL/DALI/MOVI deadline + page limit + LNCS.
   MICCAI 2026 = 27/09–01/10/2026 (deadline workshop ~6-7/2026, **P1 có thể quá gấp**); MICCAI 2027 = 26/09–01/10/2027.
4. **Thống kê nội bộ W8Yi:** chạy script crawl local (tầng-0). KHÔNG tin số patient/TSS/bag-size từ deep-research.

## Bước tiếp (đã rõ)
Khóa framing xong → **tầng-0 data audit** là việc unblock tiếp theo: crawl H5 → unique patient, **TSS histogram (cho P3)**,
**bag-size N distribution (cho P1)**, sample-type. Một script này phục vụ cùng lúc P1 + P3.
