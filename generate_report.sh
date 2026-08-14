#!/bin/bash
trap '' INT
source scripts/env.sh
rm -rf audit/_test_positive_wrapper audit/_test_positive_non_bimamba_wrapper audit/_test_negative_wrapper

echo "# Provenance Wrapper Tests" > audit/PROVENANCE_WRAPPER_TEST.md

echo "## 1. Positive Test (BiMamba)" >> audit/PROVENANCE_WRAPPER_TEST.md
echo '```bash' >> audit/PROVENANCE_WRAPPER_TEST.md
echo '$ bash scripts/run_with_provenance.sh audit/_test_positive_wrapper echo "hello BiMamba"' >> audit/PROVENANCE_WRAPPER_TEST.md
bash scripts/run_with_provenance.sh audit/_test_positive_wrapper echo "hello BiMamba" >> audit/PROVENANCE_WRAPPER_TEST.md 2>&1
echo "Exit status: ${PIPESTATUS[0]}" >> audit/PROVENANCE_WRAPPER_TEST.md
echo '```' >> audit/PROVENANCE_WRAPPER_TEST.md
echo "Provenance output (\`provenance.yaml\`):" >> audit/PROVENANCE_WRAPPER_TEST.md
echo '```yaml' >> audit/PROVENANCE_WRAPPER_TEST.md
cat audit/_test_positive_wrapper/provenance.yaml >> audit/PROVENANCE_WRAPPER_TEST.md 2>/dev/null
echo '```' >> audit/PROVENANCE_WRAPPER_TEST.md
echo "Target command execution output (\`train.log\`):" >> audit/PROVENANCE_WRAPPER_TEST.md
echo '```' >> audit/PROVENANCE_WRAPPER_TEST.md
cat audit/_test_positive_wrapper/train.log >> audit/PROVENANCE_WRAPPER_TEST.md 2>/dev/null
echo '```' >> audit/PROVENANCE_WRAPPER_TEST.md

echo "## 2. Positive Test (Non-BiMamba Model)" >> audit/PROVENANCE_WRAPPER_TEST.md
echo '```bash' >> audit/PROVENANCE_WRAPPER_TEST.md
echo '$ bash scripts/run_with_provenance.sh audit/_test_positive_non_bimamba_wrapper echo "hello ACMIL" --model ACMIL' >> audit/PROVENANCE_WRAPPER_TEST.md
bash scripts/run_with_provenance.sh audit/_test_positive_non_bimamba_wrapper echo "hello ACMIL" --model ACMIL >> audit/PROVENANCE_WRAPPER_TEST.md 2>&1
echo "Exit status: ${PIPESTATUS[0]}" >> audit/PROVENANCE_WRAPPER_TEST.md
echo '```' >> audit/PROVENANCE_WRAPPER_TEST.md
echo "Provenance output (\`provenance.yaml\`):" >> audit/PROVENANCE_WRAPPER_TEST.md
echo '```yaml' >> audit/PROVENANCE_WRAPPER_TEST.md
cat audit/_test_positive_non_bimamba_wrapper/provenance.yaml >> audit/PROVENANCE_WRAPPER_TEST.md 2>/dev/null
echo '```' >> audit/PROVENANCE_WRAPPER_TEST.md
echo "Target command execution output (\`train.log\`):" >> audit/PROVENANCE_WRAPPER_TEST.md
echo '```' >> audit/PROVENANCE_WRAPPER_TEST.md
cat audit/_test_positive_non_bimamba_wrapper/train.log >> audit/PROVENANCE_WRAPPER_TEST.md 2>/dev/null
echo '```' >> audit/PROVENANCE_WRAPPER_TEST.md

echo "## 3. Negative Fail-closed Test" >> audit/PROVENANCE_WRAPPER_TEST.md
echo '```bash' >> audit/PROVENANCE_WRAPPER_TEST.md
echo '$ MAMBA_BACKEND="garbage" bash scripts/run_with_provenance.sh audit/_test_negative_wrapper echo "hello negative"' >> audit/PROVENANCE_WRAPPER_TEST.md
MAMBA_BACKEND="garbage" bash scripts/run_with_provenance.sh audit/_test_negative_wrapper echo "hello negative" >> audit/PROVENANCE_WRAPPER_TEST.md 2>&1
echo "Exit status: ${PIPESTATUS[0]}" >> audit/PROVENANCE_WRAPPER_TEST.md
echo '```' >> audit/PROVENANCE_WRAPPER_TEST.md
echo "Verifying no execution (no \`train.log\`):" >> audit/PROVENANCE_WRAPPER_TEST.md
echo '```bash' >> audit/PROVENANCE_WRAPPER_TEST.md
echo '$ ls -la audit/_test_negative_wrapper' >> audit/PROVENANCE_WRAPPER_TEST.md
ls -la audit/_test_negative_wrapper >> audit/PROVENANCE_WRAPPER_TEST.md 2>&1 || echo "Directory missing (expected if failed early)" >> audit/PROVENANCE_WRAPPER_TEST.md
echo '```' >> audit/PROVENANCE_WRAPPER_TEST.md
