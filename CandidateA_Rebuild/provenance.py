import hashlib
import os
import json
import subprocess
import yaml
from pathlib import Path

def hash_file(filepath):
    if not os.path.exists(filepath):
        return "MISSING"
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    return sha256.hexdigest()

def hash_dict(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()

def get_git_state():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("utf-8").strip()
        status = subprocess.check_output(["git", "status", "--porcelain"]).decode("utf-8")
        return {"commit": commit, "dirty": len(status) > 0}
    except Exception:
        return {"commit": "UNKNOWN", "dirty": True}

def record_environment(out_dir):
    env_data = dict(os.environ)
    # Redact tokens
    for k in env_data:
        if "TOKEN" in k.upper() or "KEY" in k.upper():
            env_data[k] = "REDACTED"
    with open(os.path.join(out_dir, "environment.json"), "w") as f:
        json.dump(env_data, f, indent=2)

def generate_source_manifest(vendor_dir):
    vendor_path = Path(vendor_dir)
    manifest = {}
    for p in vendor_path.rglob("*"):
        if p.is_file() and not p.name.endswith(".pyc") and "__pycache__" not in p.parts:
            rel = str(p.relative_to(vendor_path))
            manifest[rel] = hash_file(str(p))
    return manifest

def verify_and_record_provenance(run_dir, config_path, split_path, vendor_dir, runner_path):
    os.makedirs(run_dir, exist_ok=True)
    
    # 1. Config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    config_hash = hash_file(config_path)
    with open(os.path.join(run_dir, "resolved_config.json"), "w") as f:
        json.dump({"config": config, "sha256": config_hash}, f, indent=2)
        
    # 2. Split
    split_hash = hash_file(split_path)
    
    # 3. Source Manifest
    src_manifest = generate_source_manifest(vendor_dir)
    src_hash = hash_dict(src_manifest)
    with open(os.path.join(run_dir, "source_manifest.json"), "w") as f:
        json.dump({"manifest": src_manifest, "sha256": src_hash}, f, indent=2)
        
    # 4. Runner
    runner_hash = hash_file(runner_path)
    
    # 5. Env
    record_environment(run_dir)
    
    # 6. Git state
    git_state = get_git_state()
    with open(os.path.join(run_dir, "git_state.txt"), "w") as f:
        f.write(f"Commit: {git_state['commit']}\nDirty: {git_state['dirty']}\n")
        
    # Record overall input manifest
    inputs = {
        "config_sha256": config_hash,
        "split_sha256": split_hash,
        "vendor_sha256": src_hash,
        "runner_sha256": runner_hash
    }
    with open(os.path.join(run_dir, "input_manifest.json"), "w") as f:
        json.dump(inputs, f, indent=2)
        
    return inputs
