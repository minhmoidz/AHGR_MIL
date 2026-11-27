import ast
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

META_ROOT = Path(__file__).resolve().parents[1]
TRAINER_PATH = META_ROOT / "train_candidate_e_fold.py"
PREDICTOR_PATH = META_ROOT / "predict_candidate_e_fold.py"


def load_module(name: str, path: Path):
    if str(META_ROOT) not in sys.path:
        sys.path.insert(0, str(META_ROOT))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


trainer = load_module("train_candidate_e_fold", TRAINER_PATH)
predictor = load_module("predict_candidate_e_fold", PREDICTOR_PATH)


class DummyMemory:
    def __init__(self):
        self.msg_states = []

    def clear_memory(self):
        self.msg_states.clear()


def dummy_bundle():
    return trainer.ModelBundle(
        basedmodel=torch.nn.Linear(3, 2),
        classifymodel=torch.nn.Linear(2, 2),
        memory=DummyMemory(),
        super_token_model=torch.nn.Linear(2, 2),
    )


def checkpoint_fixture():
    bundle = dummy_bundle()
    parameters = [parameter for module in bundle.modules() for parameter in module.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    config = {"run_id": "synthetic", "dataset": "TCGA-ESCA", "fold": 0}
    generator = torch.Generator().manual_seed(42)
    hashes = {
        "root_commit": "a" * 40,
        "root_sha256": "b" * 64,
        "method_commit": "c" * 40,
        "method_sha256": "d" * 64,
        "split_sha256": "e" * 64,
        "source_split_sha256": "1" * 64,
        "config_sha256": trainer.sha256_json(config),
        "feature_sha256": "f" * 64,
        "feature_hash_mode": trainer.FEATURE_MANIFEST_FORMAT,
    }
    checkpoint = trainer.make_checkpoint(
        bundle=bundle,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        best_record={"epoch": 1, "val_nll": 0.4},
        resolved_config=config,
        hashes=hashes,
        selection_status="selected",
        dataloader_generator=generator,
        history=[{"epoch": 1, "val_nll": 0.4}],
    )
    return checkpoint, config, hashes


def test_trainer_has_no_forbidden_split_source_or_ast_paths():
    source = TRAINER_PATH.read_text(encoding="utf-8")
    lowered = source.lower()
    forbidden_word = "te" + "st"
    assert forbidden_word not in lowered

    tree = ast.parse(source)
    identifiers = []
    strings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            identifiers.append(node.id.lower())
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            identifiers.append(node.name.lower())
        elif isinstance(node, ast.Attribute):
            identifiers.append(node.attr.lower())
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.append(node.value.lower())
    assert all(forbidden_word not in value for value in identifiers)
    assert all(forbidden_word not in value for value in strings)


def test_checkpoint_contains_required_component_and_provenance_keys():
    checkpoint, _, _ = checkpoint_fixture()
    assert trainer.CHECKPOINT_REQUIRED_KEYS <= checkpoint.keys()
    assert set(trainer.MODEL_STATE_KEYS) <= checkpoint.keys()
    assert set(checkpoint["rng_states"]) == {"python", "numpy", "torch", "cuda"}
    assert torch.equal(checkpoint["dataloader_generator_state"], torch.Generator().manual_seed(42).get_state())
    assert checkpoint["history"] == [{"epoch": 1, "val_nll": 0.4}]
    assert checkpoint["optimizer"]
    assert checkpoint["scheduler"]


def test_atomic_checkpoint_roundtrip(tmp_path):
    checkpoint, config, hashes = checkpoint_fixture()
    path = tmp_path / "last.ckpt"
    trainer.atomic_torch_save(path, checkpoint)
    loaded = trainer.load_checkpoint(path)

    assert loaded["epoch"] == 1
    assert loaded["resolved_config"] == config
    assert loaded["hashes"] == hashes
    for key in trainer.MODEL_STATE_KEYS:
        assert loaded[key].keys() == checkpoint[key].keys()
        for parameter_name in checkpoint[key]:
            assert torch.equal(loaded[key][parameter_name], checkpoint[key][parameter_name])
    assert not list(tmp_path.glob(".*.tmp"))


def test_resume_config_mismatch_is_rejected():
    checkpoint, config, hashes = checkpoint_fixture()
    changed = dict(config)
    changed["fold"] = 1
    with pytest.raises(trainer.ContractError, match="resolved config mismatch"):
        trainer.validate_resume_contract(checkpoint, changed, hashes)


def test_resume_hash_mismatch_is_rejected():
    checkpoint, config, hashes = checkpoint_fixture()
    changed = dict(hashes)
    changed["split_sha256"] = "0" * 64
    with pytest.raises(trainer.ContractError, match="split_sha256 mismatch"):
        trainer.validate_resume_contract(checkpoint, config, changed)


def test_prediction_schema_builder_is_canonical_and_ordered():
    row = {
        "run_id": "run-1",
        "dataset": "TCGA-ESCA",
        "protocol_id": "TRC-CAL-E-001",
        "fold": 0,
        "seed": 42,
        "variant": "CE",
        "split": "val",
        "slide_id": "TCGA-AA-0001-01A",
        "patient_id": "TCGA-AA-0001",
        "label": 1,
        "pred": 1,
        "logit_0": -0.5,
        "logit_1": 0.5,
        "prob_0": 0.25,
        "prob_1": 0.75,
        "checkpoint_sha256": "a" * 64,
        "split_sha256": "b" * 64,
        "config_sha256": "c" * 64,
        "ignored": "not exported",
    }
    frame = predictor.build_prediction_frame([row], 2)
    assert list(frame.columns) == trainer.prediction_columns(2)
    assert "ignored" not in frame.columns
    assert frame.loc[0, "patient_id"] == "TCGA-AA-0001"


def test_prediction_schema_rejects_missing_hash_column():
    row = {column: 0 for column in trainer.prediction_columns(2)}
    row.pop("checkpoint_sha256")
    with pytest.raises(trainer.ContractError, match="checkpoint_sha256"):
        predictor.build_prediction_frame([row], 2)


def test_patient_id_derivation_and_explicit_fallback():
    patient_id, fallback = trainer.derive_patient_id("TCGA-AB-1234-01A-01-TS1")
    assert patient_id == "TCGA-AB-1234"
    assert fallback is False

    patient_id, fallback = trainer.derive_patient_id("non-tcga-slide")
    assert patient_id == "non-tcga-slide"
    assert fallback is True


def test_long_split_conversion_writes_train_and_val_only(tmp_path):
    source = pd.DataFrame(
        [
            {"split": "train", "slide_id": "TCGA-AA-0001-01A", "label": 0},
            {"split": "val", "slide_id": "TCGA-AA-0002-01A", "label": 1},
        ]
    )
    source_path = tmp_path / "split.csv"
    output_path = tmp_path / "gmmamba.csv"
    source.to_csv(source_path, index=False)

    resolved, counts, fallback = trainer.convert_long_split_to_gmmamba(source_path, output_path)
    converted = pd.read_csv(output_path)
    assert list(converted.columns) == ["train", "train_label", "val", "val_label"]
    assert set(resolved["split"]) == {"train", "val"}
    assert counts == {"train": 1, "val": 1}
    assert fallback is False


def test_trainer_rejects_unredacted_split_before_conversion(tmp_path):
    source = pd.DataFrame(
        [
            {"split": "train", "slide_id": "train-slide", "label": 0},
            {"split": "val", "slide_id": "val-slide", "label": 1},
            {"split": "test", "slide_id": "secret-test-slide", "label": 1},
        ]
    )
    source_path = tmp_path / "official.csv"
    source.to_csv(source_path, index=False)
    with pytest.raises(trainer.ContractError, match="pre-redacted"):
        trainer.convert_long_split_to_gmmamba(source_path, tmp_path / "converted.csv")


def test_strong_feature_manifest_hashes_and_verifies_content(tmp_path):
    import h5py
    feature_dir = tmp_path / "features"
    feature_dir.mkdir()
    for stem, value in (("train-slide", 1.0), ("val-slide", 2.0)):
        with h5py.File(feature_dir / f"{stem}.h5", "w") as handle:
            handle.create_dataset("features", data=[[value, value]])
    manifest = tmp_path / "manifest.json"
    trainer.generate_feature_manifest(feature_dir, manifest, ["train-slide", "val-slide"])
    digest, mode = trainer.feature_source_hash(feature_dir, manifest, ["train-slide", "val-slide"])
    assert digest == trainer.sha256_file(manifest)
    assert mode == trainer.FEATURE_MANIFEST_FORMAT
    with h5py.File(feature_dir / "val-slide.h5", "a") as handle:
        handle["features"][0, 0] = 9.0
    with pytest.raises(trainer.ContractError, match="content hash mismatch"):
        trainer.feature_source_hash(feature_dir, manifest, ["train-slide", "val-slide"])


def test_metrics_fail_closed_when_auroc_is_undefined():
    with pytest.raises(trainer.ContractError, match="both binary classes"):
        trainer.calculate_metrics(
            labels=torch.tensor([0, 0]).numpy(),
            probabilities=torch.tensor([[0.8, 0.2], [0.7, 0.3]]).numpy(),
        )


def test_prepare_output_does_not_claim_existing_run(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    (output / "status.json").write_text('{"status":"SEALED"}\n', encoding="utf-8")
    with pytest.raises(trainer.ContractError, match="nonempty"):
        trainer.prepare_output(output, None)
    assert (output / "status.json").read_text(encoding="utf-8") == '{"status":"SEALED"}\n'


def test_candidate_selection_requires_discrimination_feasibility():
    baseline = {"auroc": 0.90, "auprc": 0.80}
    feasible = {"val_auroc": 0.89, "val_auprc": 0.79}
    infeasible = {"val_auroc": 0.889, "val_auprc": 0.79}
    assert trainer.is_feasible(feasible, baseline)
    assert not trainer.is_feasible(infeasible, baseline)


def test_baseline_matching_rejects_training_budget_mismatch(tmp_path):
    expected = {
        "run_id": "candidate", "dataset": "TCGA-ESCA", "protocol_id": "TRC-CAL-E-001",
        "fold": 0, "seed": 42, "variant": "LS", "epochs": 15,
        "output_dir": "/candidate", "baseline_metrics": "/baseline.json",
        "loss": {**trainer.VARIANTS["LS"], "max_confidence_threshold": 0.95},
    }
    hashes = {
        "root_commit": "a" * 40, "root_sha256": "b" * 64,
        "method_commit": "c" * 40, "method_sha256": "d" * 64,
        "split_sha256": "e" * 64, "feature_sha256": "f" * 64,
        "feature_hash_mode": trainer.FEATURE_MANIFEST_FORMAT,
    }
    baseline_config = dict(expected)
    baseline_config.update(
        run_id="baseline", variant="CE", epochs=14, output_dir="/baseline", baseline_metrics=None,
        loss={**trainer.VARIANTS["CE"], "max_confidence_threshold": 0.95},
    )
    payload = {
        "resolved_config": baseline_config, "hashes": hashes,
        "selected_metrics": {"auroc": 0.9, "auprc": 0.8},
    }
    path = tmp_path / "baseline.json"
    path.write_text(__import__("json").dumps(payload), encoding="utf-8")
    with pytest.raises(trainer.ContractError, match="epochs mismatch"):
        trainer.load_baseline_metrics(path, expected, hashes)


def test_predictor_requires_selected_best_checkpoint(tmp_path):
    checkpoint, _, _ = checkpoint_fixture()
    predictor.validate_selected_checkpoint(checkpoint, tmp_path / "best.ckpt")
    checkpoint["best_record"] = None
    with pytest.raises(trainer.ContractError, match="selected best"):
        predictor.validate_selected_checkpoint(checkpoint, tmp_path / "best.ckpt")
    checkpoint["best_record"] = {"epoch": 1}
    with pytest.raises(trainer.ContractError, match="best.ckpt path"):
        predictor.validate_selected_checkpoint(checkpoint, tmp_path / "last.ckpt")


def test_predictor_recovers_partial_test_transaction_without_reread(tmp_path):
    output = tmp_path / "test_predictions.csv"
    metrics = tmp_path / "test_metrics.json"
    transaction = tmp_path / ".test_predictions.csv.transaction"
    transaction.mkdir()
    staged_predictions = transaction / "predictions.csv"
    staged_metrics = transaction / "metrics.json"
    output.write_text("slide_id,label\na,0\n", encoding="utf-8")
    staged_metrics.write_text('{"metrics": {}}\n', encoding="utf-8")
    recovered = predictor.recover_test_transaction(
        output=output, metrics_output=metrics,
        staged_predictions=staged_predictions, staged_metrics=staged_metrics,
        access_audit_path=tmp_path / "test_access_audit.json",
        transaction_dir=transaction, transaction_id="t" * 64,
        checkpoint_sha="a" * 64, accessed_at="now", authorization_record={"ok": True},
    )
    assert recovered is True
    assert output.is_file() and metrics.is_file()
    audit = __import__("json").loads((tmp_path / "test_access_audit.json").read_text())
    assert audit["status"] == "SEALED"
    assert not transaction.exists()


def test_predictor_discards_unsealed_staged_fragment_for_safe_rerun(tmp_path):
    transaction = tmp_path / ".test_predictions.csv.transaction"
    transaction.mkdir()
    staged_predictions = transaction / "predictions.csv"
    staged_predictions.write_text("partial\n", encoding="utf-8")
    recovered = predictor.recover_test_transaction(
        output=tmp_path / "test_predictions.csv", metrics_output=tmp_path / "test_metrics.json",
        staged_predictions=staged_predictions, staged_metrics=transaction / "metrics.json",
        access_audit_path=tmp_path / "test_access_audit.json", transaction_dir=transaction,
        transaction_id="t" * 64, checkpoint_sha="a" * 64, accessed_at="now",
        authorization_record=None,
    )
    assert recovered is False
    assert not staged_predictions.exists()


def test_predictor_requires_flat_registry_authorization(tmp_path):
    checkpoint_config = {
        "stage": "full_confirmatory", "dataset": "TCGA-ESCA", "fold": 0,
        "seed": 42, "variant": "CE", "protocol_id": "TRC-CAL-E-001", "run_id": "run-1",
    }
    registry = tmp_path / "registry.yaml"
    authorization = tmp_path / "auth.yaml"
    registry.write_text("stage: full_confirmatory\ntest_authorized: true\n", encoding="utf-8")
    authorization.write_text(
        "stage: full_confirmatory\ntest_authorized: true\ndataset: TCGA-ESCA\nfold: 0\nseed: 42\nvariant: CE\nprotocol_id: TRC-CAL-E-001\nrun_id: run-1\n",
        encoding="utf-8",
    )
    record = predictor.require_test_authorization(checkpoint_config, registry, authorization)
    assert record["registry_stage"] == "full_confirmatory"
    registry.write_text("stages:\n  full_confirmatory:\n    test_authorized: true\n", encoding="utf-8")
    with pytest.raises(trainer.ContractError, match="top-level"):
        predictor.require_test_authorization(checkpoint_config, registry, authorization)


def test_launcher_uses_real_cli_and_enforceable_redaction():
    launcher = (META_ROOT.parent / "scripts/run/run_candidate_e_v2.sh").read_text(encoding="utf-8")
    assert "train_candidate_e_fold.py" in launcher
    assert '"$TRAIN_ENTRYPOINT" train' not in launcher
    assert "--no-test" not in launcher
    assert "--label-smoothing" not in launcher
    assert "--protocol-id" in launcher
    assert "--source-split-sha256" in launcher
    assert "train_val.csv" in launcher
    assert "exec \"${COMMAND[@]}\"" in launcher


def test_selection_key_uses_nll_brier_auroc_then_epoch():
    better_nll = {"val_nll": 0.30, "val_brier": 0.20, "val_auroc": 0.8, "epoch": 9}
    worse_nll = {"val_nll": 0.31, "val_brier": 0.01, "val_auroc": 0.99, "epoch": 1}
    assert trainer.selection_key(better_nll) < trainer.selection_key(worse_nll)
