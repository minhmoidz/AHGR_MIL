#!/usr/bin/env python3
"""
harvest_predictions.py — Gom per-slide predictions từ results/ một cách AN TOÀN.

Vấn đề nó giải quyết:
  Trường `method` trong config.yaml ghi "HIER-MIL" cho MỌI run, kể cả run
  uniform-control. Script gom cũ lấy `method` làm mode -> nhiều run khác nhau
  nhận cùng một tên file -> GHI ĐÈ LÊN NHAU -> mất dữ liệu.

Nguyên tắc ở đây:
  1. `mode` được suy từ CÁC CỜ CẤU HÌNH, không bao giờ từ `method` đơn lẻ.
  2. Trùng tên file = LỖI CỨNG, không bao giờ ghi đè im lặng.
  3. Không đoán. Config không khớp luật nào -> đánh dấu UNRESOLVED và báo cáo.

Chạy 2 pha:

  # Pha A — xem config thật có những trường gì (KHÔNG ghi file nào)
  python harvest_predictions.py --results_dir results --inspect

  # Pha B — sau khi đã chỉnh MODE_RULES cho khớp, mới gom
  python harvest_predictions.py --results_dir results \
         --out_dir diagnostics/data/predictions_v2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

import pandas as pd

# ============================================================================
# LUẬT SUY RA `mode` — CHỈNH PHẦN NÀY SAU KHI CHẠY --inspect
# ============================================================================
# Mỗi luật: (tên_mode, hàm nhận dict config đã chuẩn hoá -> bool)
# Đánh giá THEO THỨ TỰ, luật khớp đầu tiên thắng. Đặt luật cụ thể lên trước.


def _f(c, *keys, default=None):
    """Lấy giá trị đầu tiên tìm được trong số các key (đã lowercase)."""
    for k in keys:
        if k in c and c[k] not in (None, ""):
            return c[k]
    return default


def _truthy(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    return str(v).strip().lower() in ("true", "1", "yes", "y", "on")


def _num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _ctrl(c):
    return str(_f(c, "grace_control", "control", "control_mode", default="")).lower()


def _ier(c):
    return _truthy(_f(c, "use_ier_patch", "use_ier", "ier", default=False))


def _ahgr(c):
    return _truthy(_f(c, "use_ahgr", "ahgr", default=False))


def _gg(c):
    return _num(_f(c, "group_aux_gamma", "gamma_group", default=0.0))


def _arch(c, p=""):
    res = str(_f(c, "model", "arch", "backbone", "method", default="")).strip()
    if not res:
        res = p
    return res


MODE_RULES = [
    # control phải đứng trước
    ("hier_identity",       lambda c: _ier(c) and _ahgr(c) and _truthy(_f(c, "ahgr_identity"))),
    ("uniform_ctrl",        lambda c: _ctrl(c) == "uniform"),
    ("random_ctrl",         lambda c: _truthy(_f(c, "use_random_routing"))),
    # kiến trúc ngoài
    ("ACMIL",    lambda c: "acmil"    in _arch(c).lower()),
    ("TransMIL", lambda c: "transmil" in _arch(c).lower()),
    ("DSMIL",    lambda c: "dsmil"    in _arch(c).lower()),
    # biến thể HIER — untrained PHẢI đứng trước hier
    ("hier_ahgr_untrained", lambda c: _ier(c) and _ahgr(c) and _gg(c) == 0.0),
    ("hier",                lambda c: _ier(c) and _ahgr(c) and _gg(c) >  0.0),
    ("ier",                 lambda c: _ier(c) and not _ahgr(c)),
    ("ahgr_untrained",      lambda c: _ahgr(c) and not _ier(c) and _gg(c) == 0.0),
    ("ahgr",                lambda c: _ahgr(c) and not _ier(c) and _gg(c) >  0.0),
    ("baseline",            lambda c: not _ier(c) and not _ahgr(c)),
]

# Tên file predictions ưu tiên theo thứ tự
PRED_FILES = ["test_predictions.csv", "predictions.csv"]
CONFIG_FILES = ["config.yaml", "config.yml", "args.json", "config.json"]

# ============================================================================


def load_config(d: str) -> tuple[dict, str | None]:
    for name in CONFIG_FILES:
        p = os.path.join(d, name)
        if not os.path.exists(p):
            continue
        try:
            if name.endswith((".yaml", ".yml")):
                try:
                    import yaml
                    with open(p) as fh:
                        cfg = yaml.safe_load(fh) or {}
                except ImportError:
                    cfg = _mini_yaml(p)
            else:
                with open(p) as fh:
                    cfg = json.load(fh)
        except Exception as e:
            print(f"[WARN] không đọc được {p}: {e}")
            continue
        flat = {}
        _flatten(cfg, flat)
        return {k.lower(): v for k, v in flat.items()}, name
    return {}, None


def _flatten(obj, out, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict,)):
                _flatten(v, out, f"{prefix}{k}.")
                out[f"{prefix}{k}"] = v          # giữ cả bản gốc
            else:
                out[f"{prefix}{k}"] = v
                if prefix:                        # cho phép tra bằng tên ngắn
                    out.setdefault(k, v)


def _mini_yaml(path):
    """Parser YAML tối giản cho file phẳng, dùng khi thiếu PyYAML."""
    cfg = {}
    for line in open(path):
        line = line.split("#")[0].rstrip()
        if not line.strip() or line.startswith((" ", "\t", "-")):
            continue
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        v = v.strip().strip("'\"")
        if v.lower() in ("true", "false"):
            v = v.lower() == "true"
        elif re.fullmatch(r"-?\d+", v):
            v = int(v)
        elif re.fullmatch(r"-?\d*\.\d+(e-?\d+)?", v, re.I):
            v = float(v)
        cfg[k.strip()] = v
    return cfg


def resolve_mode(cfg: dict, path: str) -> str:
    for name, pred in MODE_RULES:
        try:
            if pred(cfg):
                return name
        except Exception:
            continue
    return "UNRESOLVED"


def resolve_dataset(cfg: dict, path: str) -> str:
    # Lấy từ path trước để đè lên config nếu copy nhầm config
    m = re.search(r"(TCGA-[A-Za-z]+|CAMELYON\d*)", path, re.I)
    if m:
        v = m.group(1)
    elif "lung" in path.lower():
        v = "TCGA-Lung"
    elif "esca" in path.lower():
        v = "TCGA-ESCA"
    elif "rcc" in path.lower():
        v = "TCGA-RCC"
    else:
        v = _f(cfg, "dataset", "dataset_name", "data", "task")
        v = str(v) if v else "UNKNOWN"
    
    # chuẩn hoá hoa/thường: TCGA-LUNG và TCGA-Lung là MỘT
    canon = {"tcga-lung": "TCGA-Lung", "tcga-esca": "TCGA-ESCA",
             "tcga-rcc": "TCGA-RCC", "tcga-brca": "TCGA-BRCA",
             "camelyon16": "CAMELYON16", "camelyon17": "CAMELYON17"}
    return canon.get(v.lower(), v)


def resolve_seed(cfg: dict, path: str) -> int:
    v = _f(cfg, "seed", "random_seed")
    if v is not None:
        try:
            return int(v)
        except (TypeError, ValueError):
            pass
    m = re.search(r"seed[_-]?(\d+)", path, re.I)
    return int(m.group(1)) if m else -1


def resolve_fold(cfg: dict, path: str) -> int:
    v = _f(cfg, "fold", "fold_idx", "fold_id")
    if v is not None:
        try:
            return int(v)
        except (TypeError, ValueError):
            pass
    m = re.search(r"fold[_-]?(\d+)", path, re.I)
    return int(m.group(1)) if m else -1


def scan(results_dir: str):
    runs = []
    for root, _dirs, files in os.walk(results_dir):
        pred = next((f for f in PRED_FILES if f in files), None)
        if pred is None:
            continue
        cfg, cfg_name = load_config(root)
        runs.append(dict(
            dir=root, pred_file=pred, cfg_file=cfg_name, cfg=cfg,
            dataset=resolve_dataset(cfg, root),
            mode=resolve_mode(cfg, root) if cfg else "NO_CONFIG",
            seed=resolve_seed(cfg, root), fold=resolve_fold(cfg, root),
        ))
    return runs


def do_inspect(runs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print(f"\nTìm thấy {len(runs)} thư mục có file predictions.\n")

    keys = Counter()
    for r in runs:
        keys.update(k for k in r["cfg"] if "." not in k)
    print("=== 40 trường config phổ biến nhất ===")
    for k, n in keys.most_common(40):
        vals = Counter(str(r["cfg"].get(k)) for r in runs if k in r["cfg"])
        top = ", ".join(f"{v}({c})" for v, c in vals.most_common(6))
        print(f"  {k:<28} có ở {n:>3} run | {top}")

    print("\n=== Các trường LIÊN QUAN ĐẾN MODE ===")
    for k in ["grace_control", "control", "use_ier_patch", "use_ahgr",
              "group_aux_gamma", "patch_aux_gamma", "method", "model",
              "label_smoothing", "seed", "fold", "dataset"]:
        vals = Counter(str(r["cfg"].get(k)) for r in runs)
        print(f"  {k:<22} {dict(vals.most_common(8))}")

    print("\n=== Mode suy ra được ===")
    for m, n in Counter(r["mode"] for r in runs).most_common():
        print(f"  {m:<24} {n}")

    print("\n=== Dataset ===")
    for d, n in Counter(r["dataset"] for r in runs).most_common():
        print(f"  {d:<24} {n}")

    unres = [r for r in runs if r["mode"] in ("UNRESOLVED", "NO_CONFIG")]
    if unres:
        print(f"\n⚠️  {len(unres)} run KHÔNG suy được mode. 10 ví dụ:")
        for r in unres[:10]:
            print(f"   {r['dir']}  (config={r['cfg_file']})")

    pd.DataFrame([{k: v for k, v in r.items() if k != "cfg"} for r in runs]) \
        .to_csv(os.path.join(out_dir, "harvest_inventory.csv"), index=False)
    print(f"\n→ {out_dir}/harvest_inventory.csv")
    print("\nKiểm tra bảng trên. Nếu mode đúng, chạy lại KHÔNG có --inspect để gom.")


def do_emit(runs, out_dir, split_filter, allow_unresolved):
    os.makedirs(out_dir, exist_ok=True)

    # --- phòng vệ label_smoothing: hai run khác LS luôn ra tên file khác nhau ---
    for r in runs:
        ls = _num(_f(r["cfg"], "label_smoothing"), 0.0)
        if ls != 0.0:
            r["mode"] = f"{r['mode']}_ls{str(ls).replace('.', '')}"

    # --- phát hiện trùng tên TRƯỚC KHI ghi bất cứ thứ gì ---
    bucket = defaultdict(list)
    for r in runs:
        bucket[(r["dataset"], r["mode"], r["seed"], r["fold"])].append(r)

    collisions = {k: v for k, v in bucket.items() if len(v) > 1 and k[1] not in ("UNRESOLVED", "NO_CONFIG")}
    if collisions:
        print("\n" + "=" * 72)
        print("DỪNG: nhiều run khác nhau cùng ánh xạ về MỘT tên file.")
        print("Đây chính là lỗi đã làm mất dữ liệu lần trước. Không ghi gì cả.")
        print("=" * 72)
        for k, v in list(collisions.items())[:12]:
            print(f"\n  {k[0]}_{k[1]}_{k[2]}_fold{k[3]}.csv  <- {len(v)} run:")
            for r in v:
                sig = {kk: r["cfg"].get(kk) for kk in
                       ("grace_control", "use_ier_patch", "use_ahgr",
                        "group_aux_gamma", "label_smoothing")}
                print(f"     {r['dir']}")
                print(f"       {sig}")
        print(f"\nTổng {len(collisions)} nhóm trùng. Bổ sung luật vào MODE_RULES "
              "để tách chúng ra, rồi chạy lại.")
        sys.exit(2)

    bad = [r for r in runs if r["mode"] in ("UNRESOLVED", "NO_CONFIG")]
    if bad and not allow_unresolved:
        print(f"\nDỪNG: {len(bad)} run không suy được mode. Ví dụ:")
        for r in bad[:10]:
            print(f"   {r['dir']}")
        print("Sửa MODE_RULES, hoặc dùng --allow_unresolved để bỏ qua chúng.")
        sys.exit(2)

    written, skipped, manifest = 0, [], []
    for r in runs:
        if r["mode"] in ("UNRESOLVED", "NO_CONFIG"):
            skipped.append((r["dir"], "mode không xác định")); continue
        if r["seed"] < 0 or r["fold"] < 0:
            skipped.append((r["dir"], f"seed={r['seed']} fold={r['fold']}")); continue

        src = os.path.join(r["dir"], r["pred_file"])
        df = pd.read_csv(src)
        n0 = len(df)
        if split_filter and "split" in df.columns:
            df = df[df["split"].astype(str).str.lower() == split_filter]
        if len(df) == 0:
            skipped.append((r["dir"], f"0 dòng sau khi lọc split={split_filter}")); continue

        name = f"{r['dataset']}_{r['mode']}_{r['seed']}_fold{r['fold']}.csv"
        dst = os.path.join(out_dir, name)
        if os.path.exists(dst):
            print(f"[FATAL] {name} đã tồn tại — không ghi đè."); sys.exit(3)
        df.to_csv(dst, index=False)
        written += 1
        manifest.append(dict(path=dst, dataset=r["dataset"], mode=r["mode"],
                             seed=r["seed"], fold=r["fold"], src=src,
                             n_rows_total=n0, n_rows_kept=len(df),
                             label_smoothing=r["cfg"].get("label_smoothing"),
                             group_aux_gamma=r["cfg"].get("group_aux_gamma"),
                             grace_control=r["cfg"].get("grace_control")))

    man = pd.DataFrame(manifest)
    man.to_csv(os.path.join(out_dir, "..", "harvest_manifest.csv"), index=False)

    print(f"\nĐã ghi {written} file vào {out_dir}")
    if skipped:
        print(f"Bỏ qua {len(skipped)} run:")
        for d, why in skipped[:15]:
            print(f"   {why:<38} {d}")
    if not man.empty:
        print("\n=== Ma trận (dataset × mode × seed) ===")
        print(man.groupby(["dataset", "mode", "seed"]).size()
                 .rename("n_folds").reset_index().to_string(index=False))
        print("\n=== Kiểm tra mode bắt buộc ===")
        for need in ["baseline", "ier", "ahgr", "hier", "uniform_ctrl"]:
            got = man[man["mode"] == need]
            mark = "OK " if len(got) else "THIẾU"
            ds = sorted(got["dataset"].unique()) if len(got) else []
            print(f"  {mark} {need:<22} {len(got):>3} fold | {ds}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out_dir", default="diagnostics/data/predictions_v2")
    ap.add_argument("--inspect", action="store_true",
                    help="chỉ khảo sát config, không ghi file")
    ap.add_argument("--split", default="test",
                    help="lọc theo cột `split` (đặt rỗng để không lọc)")
    ap.add_argument("--allow_unresolved", action="store_true")
    args = ap.parse_args()

    runs = scan(args.results_dir)
    if not runs:
        sys.exit(f"Không tìm thấy {PRED_FILES} nào trong {args.results_dir}")
    if args.inspect:
        do_inspect(runs, os.path.dirname(args.out_dir) or ".")
    else:
        do_emit(runs, args.out_dir, args.split.strip().lower(),
                args.allow_unresolved)


if __name__ == "__main__":
    main()