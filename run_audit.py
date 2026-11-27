#!/usr/bin/env python3
"""Master reproduction runner for CABV audit artifacts."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[*] Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(cwd or ROOT))
    if res.returncode != 0:
        print(f"[!] Command failed with exit code {res.returncode}")
        sys.exit(res.returncode)

def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce CABV benchmark audit artifacts.")
    parser.add_argument("--all", action="store_true", help="Run full table generation, figure build, and verification tests.")
    parser.add_argument("--tables", action="store_true", help="Rebuild LaTeX tables from results.")
    parser.add_argument("--figures", action="store_true", help="Rebuild manuscript figures.")
    parser.add_argument("--test", action="store_true", help="Run compliance and unit tests.")
    args = parser.parse_args()

    if len(sys.argv) == 1 or args.all:
        args.tables = True
        args.figures = True
        args.test = True

    if args.tables:
        print("\n--- Building Tables ---")
        run_cmd([sys.executable, "soict_siteconfound/build_tables.py"])

    if args.figures:
        print("\n--- Building Figures ---")
        run_cmd([sys.executable, "soict_siteconfound/make_budgeted_audit_figure.py"])

    if args.test:
        print("\n--- Running Verification Tests ---")
        run_cmd([sys.executable, "-m", "pytest", "soict_siteconfound/test_paper_pdf_compliance.py", "-q"])
        run_cmd([sys.executable, "-m", "pytest", "soict_siteconfound/", "-q"])

    print("\n[+] Reproduction workflow completed successfully.")

if __name__ == "__main__":
    main()
