#!/usr/bin/env python3
import sys
import os
import subprocess
import json
import time
from datetime import datetime, timezone

def run_cmd(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT).decode('utf-8').strip()
    except subprocess.CalledProcessError as e:
        return e.output.decode('utf-8').strip()

def main():
    if len(sys.argv) < 3:
        print("Usage: python scripts/run_with_provenance.py <OUT_DIR> <COMMAND...>")
        sys.exit(1)
        
    out_dir = sys.argv[1]
    cmd = sys.argv[2:]
    
    os.makedirs(out_dir, exist_ok=True)
    prov_file = os.path.join(out_dir, "provenance_execution.json")
    
    start_time = datetime.now(timezone.utc).isoformat()
    git_hash = run_cmd("git rev-parse HEAD")
    env_vars = {k: v for k, v in os.environ.items() if k in ["CUDA_VISIBLE_DEVICES", "PYTHONPATH"]}
    
    # Resolve backbone
    backbone_check = run_cmd("python Gmmamba_ours/verify3.py 2>/dev/null || python verify3.py 2>/dev/null")
    
    prov_data = {
        "start_time": start_time,
        "command": " ".join(cmd),
        "git_hash": git_hash,
        "environment": env_vars,
        "resolved_backbone": backbone_check,
        "status": "RUNNING"
    }
    
    with open(prov_file, 'w') as f:
        json.dump(prov_data, f, indent=2)
        
    # Execute command
    try:
        result = subprocess.run(cmd, check=False)
        exit_code = result.returncode
    except Exception as e:
        print(f"Failed to run command: {e}")
        exit_code = 1
        
    end_time = datetime.now(timezone.utc).isoformat()
    
    prov_data["end_time"] = end_time
    prov_data["exit_code"] = exit_code
    prov_data["status"] = "COMPLETED" if exit_code == 0 else "FAILED"
    
    with open(prov_file, 'w') as f:
        json.dump(prov_data, f, indent=2)
        
    sys.exit(exit_code)

if __name__ == "__main__":
    main()
