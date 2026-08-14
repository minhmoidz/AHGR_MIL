import os
import sys
import pytest
import pandas as pd
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from CandidateA_Rebuild.train_candidate_a_fold import load_and_verify_split, build_feature_manifest

def test_no_meta_ours_import():
    # Verify Meta_Ours is not in sys.modules
    assert "Meta_Ours" not in sys.modules, "Meta_Ours must not be imported"
    
    # Check source code of runner
    runner_path = Path(__file__).parent.parent / "train_candidate_a_fold.py"
    with open(runner_path, "r") as f:
        content = f.read()
    assert "Meta_Ours" not in content, "Meta_Ours references found in runner"

def test_vendor_identity():
    # Verify vendor source exists
    vendor_path = Path(__file__).parent.parent / "vendor" / "ahgr_72a5bbf"
    assert vendor_path.exists(), "Vendor path missing"
    assert (vendor_path / "SOURCE_MANIFEST.tsv").exists(), "Vendor manifest missing"
    
def test_test_split_rejection():
    # Create a dummy split with a test row
    df = pd.DataFrame({
        "slide_id": ["s1", "s2"],
        "split": ["train", "test"],
        "label": [0, 1]
    })
    tmp_path = "/tmp/test_split.csv"
    df.to_csv(tmp_path, index=False)
    
    with pytest.raises(ValueError, match="Test data is strictly forbidden"):
        load_and_verify_split(tmp_path)
        
def test_patient_separation():
    # Assuming patient_id is derived or provided
    df = pd.DataFrame({
        "slide_id": ["s1", "s2", "s3"],
        "patient_id": ["p1", "p1", "p2"],
        "split": ["train", "val", "train"],
        "label": [0, 0, 1]
    })
    tmp_path = "/tmp/test_patient.csv"
    df.to_csv(tmp_path, index=False)
    
    with pytest.raises(ValueError, match="Patient leakage"):
        load_and_verify_split(tmp_path)

def test_stale_path_rejection():
    # Pass an invalid feature dir
    df = pd.DataFrame({"slide_id": ["s1"], "split": ["train"], "label": [0], "patient_id": ["p1"]})
    tmp_path = "/tmp/test_stale.csv"
    df.to_csv(tmp_path, index=False)
    
    with pytest.raises(ValueError, match="Feature directory must be"):
        build_feature_manifest(df, "/tmp/stale_features")
