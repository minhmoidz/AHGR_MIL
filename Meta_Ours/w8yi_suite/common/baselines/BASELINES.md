# Baselines — sourcing & gánh nặng cài đặt (theo từng paper)

> Nguyên tắc: **feature-only** (mọi baseline ăn trực tiếp H5 `features [N,1536]`). Phân 3 tầng theo effort.
> - **Tier A** = must-have, dễ, tái dùng được nhiều từ HIER-MIL → làm trước ở phase P.1 (baseline sanity).
> - **Tier B** = nice-to-have, effort vừa.
> - **Tier C** = literature-level: chỉ tái hiện nếu RẺ, không thì **trích số đã công bố** + so với Tier A/B
>   (đừng để paper kẹt vì không reproduce được đối thủ).

---

## Dùng chung (xương sống MIL — feature-only, tái dùng HIER-MIL)
| Baseline | Nguồn | Tier | Ghi chú |
|---|---|---|---|
| Mean-pool + linear/MLP | tự viết (vài dòng) | A | Sàn dưới bắt buộc mọi bài. |
| ABMIL (gated attention) | Ilse 2018; **có trong GMMamba_ours** | A | Copy sang `common/baselines/`. |
| TransMIL | Shao 2021; **có trong GMMamba_ours** | A | Copy; dùng Nyström attention. |
| CLAM | Mahmood Lab `mahmoodlab/CLAM` | A | Ăn precomputed features sẵn. |
| DSMIL | Li 2021 `binli123/dsmil-wsi` | B | Dual-stream; thêm nếu cần dày baseline. |

→ Eval (AUROC/AUPRC/F1/ECE/Brier + bootstrap/DeLong): copy từ HIER-MIL `stat_compare.py` vào `common/eval/`.

---

## P1 — Token Economy
| Baseline | Loại | Tier | Ghi chú |
|---|---|---|---|
| Full-bag CLAM / TransMIL | upper-bound teacher | A | Mốc 100% token. |
| Random token sampling | sàn dưới | A | Trivial. |
| Attention top-k (post-hoc) | đối thủ chính | A | Train full → chọn top-attention → eval ở budget. |
| k-center / farthest-point (coords) | đối thủ chính | A | Trivial, deterministic. |
| PATHS, PTCMIL | novelty competitor | C | Raw-WSI / aggregator khác setting → **chỉ trích số**, reproduce nếu có code rẻ. |
> Đóng góp P1 đo bằng **budget curve so các baseline Tier A dưới CÙNG protocol**, không phụ thuộc Tier C.

## P3 — LOSO-TSS Domain Generalization
| Baseline | Loại | Tier | Ghi chú |
|---|---|---|---|
| ERM + CLAM/TransMIL | sàn | A | Bắt buộc. |
| DANN | DG | A | Adversarial domain confusion; wrapper trên encoder, không phải kiến trúc mới. |
| IRM | DG | A | Gradient penalty; code chuẩn (DomainBed). |
| CORAL / Deep CORAL | DG | B | Align mean/cov — rất hợp feature-only. |
| GroupDRO | DG | B | Tối ưu worst-site. |
| HASD-like | novelty competitor | C | Setting khác → trích số / so idea-level. |
> DANN/IRM/CORAL/GroupDRO đều có reference trong **DomainBed** → port nhẹ. Tất cả là *objective* gắn lên
> cùng encoder, không cần model mới.

## P4 — Region-Prototype Retrieval + Atlas
| Baseline | Loại | Tier | Ghi chú |
|---|---|---|---|
| Mean-pool UNI2-h + cosine | sàn retrieval | A | Bắt buộc. |
| Nearest centroid | sàn | A | Trivial. |
| Zero-shot FM retrieval (UNI2-h embedding) | đối thủ chính | A | So trực tiếp; literature top-5 F1 ~27–42%. |
| Yottixel / SISH / RetCCL | retrieval engine | C | **Dùng feature riêng của họ** → trên UNI2-h không chạy 1:1. Tái hiện thuật toán (mosaic/min-hash, tree index) nếu rẻ, KHÔNG thì trích số benchmark. |
| ProtoMIL / Concept MIL | interpretability | B | Để chứng minh prototype của ta hữu ích hơn cho retrieval. |
> ⚠️ Đây là bài có Tier C nặng nhất. Must-have reproducible = mean-pool cosine + zero-shot FM. Yottixel/SISH/
> RetCCL: trích số đã công bố, reproduce chỉ khi có code + thời gian.

## P2 — Pan-cancer Hierarchical + Open-set
| Baseline | Loại | Tier | Ghi chú |
|---|---|---|---|
| Flat CLAM / TransMIL | sàn | A | Bắt buộc. |
| Softmax-confidence rejection | open-set sàn | A | So với energy. |
| Energy-based reject | đối thủ chính | A | Liu 2020; post-hoc, dễ. |
| Temperature scaling | calibration | A | Guo 2017; trivial. |
| Evidential head | calibration nâng cao | B | Tùy chọn. |
| PathTree | hierarchy competitor | C | Tái hiện nếu code chạy được trên feature, KHÔNG thì so idea-level. |
| Linear/few-shot trên TITAN/CHIEF slide-embedding | FM ceiling | C | **Nặng** (FM slide-level, có thể gated). Tùy chọn — cắt được nếu thiếu lực. |

---

## Tóm tắt cho agent
1. **Tier A trước** ở mỗi phase P.1 — hầu hết tái dùng HIER-MIL (ABMIL/TransMIL/eval) + code công khai (CLAM).
2. DG methods (P3) = objective wrapper từ DomainBed, KHÔNG phải model mới.
3. **Đừng để paper kẹt vì Tier C** (PATHS/PTCMIL/PathTree/HASD/Yottixel/SISH/RetCCL/TITAN/CHIEF): reproduce
   nếu rẻ, không thì trích số đã công bố và so với Tier A/B — đóng góp của ta đo trên baseline reproducible.
4. Mọi baseline: cùng feature / cùng split / cùng tuning budget (chuẩn chất lượng toàn cục).
