#!/bin/bash
echo "Starting Hugging Face feature download with retry loop..."
while true; do
  huggingface-cli download W8Yi/tcga-wsi-uni2h-features --repo-type dataset --include "TCGA-LUAD/*" "TCGA-LUSC/*" "TCGA-ESCA/*" --local-dir /home/minhtt/Gmmamba_ours/data/
  status=$?
  if [ $status -eq 0 ]; then
    echo "Download completed successfully!" | tee -a /home/minhtt/Gmmamba_ours/download_w8yi.log
    break
  else
    echo "Download failed with status $status. Retrying in 120 seconds..." | tee -a /home/minhtt/Gmmamba_ours/download_w8yi.log
    sleep 120
  fi
done
