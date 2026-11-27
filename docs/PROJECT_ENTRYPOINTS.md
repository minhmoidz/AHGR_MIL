# Project entry points

Kho mã gồm pipeline HIER-MIL chuẩn, các baseline bên ngoài và nhiều nhánh nghiên
cứu lịch sử. Dùng bản đồ này thay vì chọn runner chỉ dựa trên tên file.

## Pipeline chuẩn

- Protocol: `CANONICAL_PROTOCOL.md`
- Split khóa: `splits/canonical/TCGA-Lung/`
- Trainer/evaluator: `Meta_Ours/run_ours.py`
- Training loop: `Meta_Ours/core_ours.py`
- Fair-comparison runner: `scripts/run_fair_all.sh`
- Kết quả chuẩn: `results/canonical/`
- Kết quả protocol mới: `results/canonical_v2/`

## Nhánh thử nghiệm hiện tại

- Hồ sơ và phân tích negative result CGGR: `soict_cggr/`
- Mã CGGR: `Meta_Ours/cggr/`
- Runner learned soft router: `soict_cggr/run_learned_router.sh`

Runner learned-router resume theo mặc định. Chỉ đặt `FRESH=1` khi thật sự muốn
chạy lại; output cũ sẽ được đổi tên thay vì bị xóa.

## Tài liệu hỗ trợ/lịch sử

- `research_os/`: trạng thái nghiên cứu và evidence ledger cũ.
- `diagnostics/`: audit; routing audit v3 là phiên bản hiện hành.
- `archive/`: nội dung superseded được giữ vì provenance.
- `ideaspark_run/`: bằng chứng tạo ý tưởng, không phải canonical code.
- `CandidateA_Rebuild/`: bản dựng source-frozen, không phải trainer chính.
- `ACMIL/`, `IBMIL/`, `MambaMIL/`, `TransMIL/`, `dsmil-wsi/`, `GMMamba/`:
  baseline bên ngoài/fair comparison.

## Không dùng làm headline evidence

- `splits/TCGA-Lung/` — split 647-slide đã obsolete.
- Kết quả trong `_archive*`, `_quarantine*` hoặc `legacy_647`.
- Run chưa hoàn tất, thiếu `metrics.json` hoặc `predictions.csv`.
