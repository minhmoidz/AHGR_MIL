#!/usr/bin/env python3
"""Create experiment registry stubs and validate stage-aware run outputs.

This tool never launches training. Legacy validation remains available when no
stage/registry file is supplied; stage-aware validation enforces the Candidate E
smoke/proxy/full output boundary, including test authorization.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - exercised only on minimal installations
    yaml = None

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "experiments/runbooks/experiment_template.yaml"
REGISTRY = ROOT / "experiments/registry"
STAGES = ("smoke", "proxy_a", "proxy_replication", "full_confirmatory")
LEGACY_REQUIRED_OUTPUTS = [
    "metrics.json",
    "predictions.csv",
    "config.yaml",
    "train.log",
    "command.txt",
    "environment.json",
    "git_state.txt",
    "manifest.tsv",
    "checksums.sha256",
    "status.json",
]
STAGE_REQUIRED_OUTPUTS = {
    "smoke": [
        "config.yaml", "train.log", "history.tsv", "val_predictions.csv",
        "proxy_metrics.json", "best.ckpt", "last.ckpt", "command.txt",
        "environment.json", "git_state.txt", "manifest.tsv", "checksums.sha256",
        "status.json",
    ],
    "proxy_a": [
        "config.yaml", "train.log", "history.tsv", "val_predictions.csv",
        "proxy_metrics.json", "best.ckpt", "last.ckpt", "command.txt",
        "environment.json", "git_state.txt", "manifest.tsv", "checksums.sha256",
        "status.json",
    ],
    "proxy_replication": [
        "config.yaml", "train.log", "history.tsv", "val_predictions.csv",
        "proxy_metrics.json", "best.ckpt", "last.ckpt", "command.txt",
        "environment.json", "git_state.txt", "manifest.tsv", "checksums.sha256",
        "status.json",
    ],
    "full_confirmatory": [
        "config.yaml", "train.log", "history.tsv", "val_predictions.csv",
        "metrics.json", "best.ckpt", "last.ckpt", "command.txt",
        "environment.json", "git_state.txt", "manifest.tsv", "checksums.sha256",
        "status.json",
    ],
}
AUTHORIZED_TEST_OUTPUTS = ["test_predictions.csv", "test_metrics.json", "test_access_audit.json"]
FORBIDDEN_TEST_OUTPUTS = [
    "test_predictions.csv", "test_metrics.json", "test_access_audit.json", "predictions.csv"
]


def run(cmd: list[str], cwd: Path = ROOT) -> str:
    try:
        proc = subprocess.run(
            cmd, cwd=str(cwd), text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=30, check=False,
        )
        return proc.stdout.strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def safe_token(value: str) -> str:
    return "".join(
        char if char.isalnum() or char in {"-", "_"} else "-"
        for char in value.strip().upper()
    ).strip("-")


def make_exp_id(args: argparse.Namespace) -> str:
    date = args.date or dt.datetime.now().strftime("%Y%m%d")
    return "-".join([
        "EXP", date, safe_token(args.dataset), f"F{args.fold}", f"S{args.seed}",
        safe_token(args.method), safe_token(args.variant),
    ])


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return str(value)


def cmd_new(args: argparse.Namespace) -> int:
    if not TEMPLATE.exists():
        raise SystemExit(f"Template missing: {TEMPLATE}")
    REGISTRY.mkdir(parents=True, exist_ok=True)
    exp_id = args.exp_id or make_exp_id(args)
    path = REGISTRY / f"{exp_id}.yaml"
    if path.exists() and not args.force:
        raise SystemExit(
            f"Registry file already exists: {path}\n"
            "Use --force only if intentionally replacing a planned stub."
        )

    text = TEMPLATE.read_text(encoding="utf-8")
    now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    root_commit = run(["git", "rev-parse", "HEAD"])
    meta_commit = (
        run(["git", "rev-parse", "HEAD"], cwd=ROOT / "Meta_Ours")
        if (ROOT / "Meta_Ours").exists() else "NA"
    )
    expected_splits = "[train, val, test]" if args.test_authorized else "[train, val]"
    replacements = {
        "EXP-YYYYMMDD-DATASET-FOLD-SEED-METHOD-VARIANT": exp_id,
        "YYYY-MM-DDTHH:MM:SS+07:00": now,
        "dataset: TODO": f"dataset: {args.dataset}",
        "fold: TODO": f"fold: {args.fold}",
        "seed: TODO": f"seed: {args.seed}",
        "method: TODO": f"method: {args.method}",
        "variant: TODO": f"variant: {args.variant}",
        "hypothesis_id: HYP-TODO": f"hypothesis_id: {args.hypothesis_id}",
        "trc_id: TRC-TODO": f"trc_id: {args.trc_id}",
        'purpose: "TODO: one falsifiable objective for this run"': f'purpose: "{args.purpose}"',
        "experiment_type: exploratory": f"experiment_type: {args.experiment_type}",
        "stage: smoke": f"stage: {args.stage}",
        "test_authorized: false": f"test_authorized: {_yaml_scalar(args.test_authorized)}",
        "expected_splits: [train, val]": f"expected_splits: {expected_splits}",
        "root_commit: TODO": f"root_commit: {root_commit}",
        "method_commit: TODO": f"method_commit: {meta_commit}",
        "outputs:\n  output_dir: TODO": f"outputs:\n  output_dir: {args.output_dir}",
        "split_csv: TODO": f"split_csv: {args.split_csv}",
        "feature_dir: TODO": f"feature_dir: {args.feature_dir}",
        "protocol_family: TODO": f"protocol_family: {args.protocol_family}",
        "label_smoothing: 0.0": f"label_smoothing: {args.label_smoothing}",
        "lambda_ent: 0.0": f"lambda_ent: {args.lambda_ent}",
        "lambda_margin: 0.0": f"lambda_margin: {args.lambda_margin}",
        "max_confidence_threshold: 0.95": (
            f"max_confidence_threshold: {args.max_confidence_threshold}"
        ),
    }
    for old, new in replacements.items():
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")
    print(path.relative_to(ROOT))
    return 0


def _load_registry(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise SystemExit("PyYAML is required for --registry validation")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"Cannot parse registry YAML {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit(f"Registry YAML must contain a mapping: {path}")
    return payload


def _stage_settings(args: argparse.Namespace) -> tuple[str | None, bool, list[str], Path | None]:
    registry_path: Path | None = None
    registry: dict[str, Any] = {}
    if args.registry:
        registry_path = Path(args.registry)
        if not registry_path.is_absolute():
            registry_path = ROOT / registry_path
        registry = _load_registry(registry_path)

    stage = args.stage or registry.get("stage")
    test_authorized = (
        args.test_authorized if args.test_authorized is not None
        else bool(registry.get("test_authorized", False))
    )
    expected_splits = registry.get("expected_splits", [])
    if expected_splits is None:
        expected_splits = []
    if not isinstance(expected_splits, list):
        raise SystemExit("registry expected_splits must be a list")

    if stage is None:
        return None, test_authorized, LEGACY_REQUIRED_OUTPUTS, registry_path
    if stage not in STAGES:
        raise SystemExit(f"Unknown stage {stage!r}; expected one of {STAGES}")
    if stage in {"smoke", "proxy_a", "proxy_replication"} and test_authorized:
        raise SystemExit(f"stage={stage} cannot set test_authorized=true")
    if stage in {"smoke", "proxy_a", "proxy_replication"} and any(str(value).lower() == "test" for value in expected_splits):
        raise SystemExit(f"stage={stage} cannot include test in expected_splits")

    required = list(STAGE_REQUIRED_OUTPUTS[stage])
    if stage == "full_confirmatory" and test_authorized:
        required.extend(AUTHORIZED_TEST_OUTPUTS)
    return stage, test_authorized, required, registry_path


def cmd_validate(args: argparse.Namespace) -> int:
    out = Path(args.output_dir)
    if not out.is_absolute():
        out = ROOT / out
    stage, test_authorized, required, registry_path = _stage_settings(args)
    missing = [name for name in required if not (out / name).is_file()]
    forbidden_present: list[str] = []
    if stage in {"smoke", "proxy_a", "proxy_replication"} or (stage == "full_confirmatory" and not test_authorized):
        forbidden_present = [name for name in FORBIDDEN_TEST_OUTPUTS if (out / name).exists()]
    valid = not missing and not forbidden_present
    status = {
        "output_dir": str(out),
        "registry": str(registry_path) if registry_path else None,
        "stage": stage or "legacy",
        "test_authorized": test_authorized,
        "required_outputs": required,
        "missing": missing,
        "forbidden_test_outputs_present": forbidden_present,
        "valid": valid,
    }
    print(json.dumps(status, indent=2))
    return 0 if valid else 1


def cmd_scaffold_output(args: argparse.Namespace) -> int:
    """Create provenance placeholders but never metric/prediction/checkpoint outputs."""
    out = Path(args.output_dir)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit(f"Output directory exists and is non-empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "command.txt").write_text(args.command + "\n", encoding="utf-8")
    env = {
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": run(["python", "--version"]),
        "cwd": str(ROOT),
    }
    (out / "environment.json").write_text(
        json.dumps(env, indent=2) + "\n", encoding="utf-8"
    )
    git_state = (
        "$ git rev-parse HEAD\n" + run(["git", "rev-parse", "HEAD"]) +
        "\n\n$ git status --short --branch\n" +
        run(["git", "status", "--short", "--branch"]) + "\n"
    )
    (out / "git_state.txt").write_text(git_state, encoding="utf-8")
    (out / "manifest.tsv").write_text("path\tsize_bytes\tnote\n", encoding="utf-8")
    (out / "checksums.sha256").write_text("", encoding="utf-8")
    (out / "status.json").write_text(
        json.dumps({"status": "scaffolded", "valid_result": False}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(out)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command_name", required=True)

    new = sub.add_parser("new", help="create a pre-run experiment registry YAML")
    new.add_argument("--exp-id")
    new.add_argument("--date")
    new.add_argument("--dataset", required=True)
    new.add_argument("--fold", required=True)
    new.add_argument("--seed", required=True)
    new.add_argument("--method", required=True)
    new.add_argument("--variant", required=True)
    new.add_argument("--hypothesis-id", default="HYP-RELIABILITY-001")
    new.add_argument("--trc-id", default="TRC-TODO")
    new.add_argument("--purpose", required=True)
    new.add_argument("--experiment-type", choices=("exploratory", "diagnostic", "confirmatory"), default="exploratory")
    new.add_argument("--stage", choices=STAGES, default="smoke")
    new.add_argument("--test-authorized", action="store_true")
    new.add_argument("--protocol-family", default="Other")
    new.add_argument("--label-smoothing", type=float, default=0.0)
    new.add_argument("--lambda-ent", type=float, default=0.0)
    new.add_argument("--lambda-margin", type=float, default=0.0)
    new.add_argument("--max-confidence-threshold", type=float, default=0.95)
    new.add_argument("--output-dir", required=True)
    new.add_argument("--split-csv", default="TODO")
    new.add_argument("--feature-dir", default="TODO")
    new.add_argument("--force", action="store_true")
    new.set_defaults(func=cmd_new)

    validate = sub.add_parser("validate", help="validate required run output files")
    validate.add_argument("output_dir")
    validate.add_argument("--registry", help="registry YAML supplying stage and authorization")
    validate.add_argument("--stage", choices=STAGES)
    authorization = validate.add_mutually_exclusive_group()
    authorization.add_argument("--test-authorized", action="store_true", dest="test_authorized")
    authorization.add_argument("--test-not-authorized", action="store_false", dest="test_authorized")
    validate.set_defaults(func=cmd_validate, test_authorized=None)

    scaffold = sub.add_parser("scaffold-output", help="create provenance placeholders")
    scaffold.add_argument("output_dir")
    scaffold.add_argument("--command", required=True)
    scaffold.add_argument("--force", action="store_true")
    scaffold.set_defaults(func=cmd_scaffold_output)

    args = parser.parse_args()
    if args.command_name == "new" and args.stage in {"smoke", "proxy_a", "proxy_replication"} and args.test_authorized:
        parser.error(f"stage={args.stage} cannot authorize test outputs")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
