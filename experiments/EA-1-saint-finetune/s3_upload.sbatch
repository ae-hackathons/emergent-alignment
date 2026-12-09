#!/usr/bin/env bash
# Upload EA-1 artifacts from the cluster to s3://retreat-2026/emergent-alignment/EA-1/ (AIAF account).
# Needs a short-lived credentials file (from the laptop's aiaf-mfa session), mode 600, given as $EA_AWS_CREDS;
# the job deletes it when done. Not uploaded: checkpoints/EA-1/rl480-merged (14 GB), which merge_rl_lora.py rebuilds
# exactly from AISI's public models, and the smoke-test adapter.
#SBATCH --job-name=s3-upload
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export AWS_SHARED_CREDENTIALS_FILE=${EA_AWS_CREDS:?credentials file}
trap 'rm -f "$AWS_SHARED_CREDENTIALS_FILE"' EXIT
export AWS_PROFILE=default AWS_DEFAULT_REGION=us-east-2
DEST=s3://retreat-2026/emergent-alignment/EA-1
command -v aws >/dev/null || { echo "no aws CLI on $(hostname)"; exit 1; }
aws s3 sync experiments/EA-1-saint-finetune/data_gen/full "$DEST/data/full" --only-show-errors
aws s3 sync logs/EA-1 "$DEST/logs" --only-show-errors --exclude "chat/endpoint"
for d in checkpoints/EA-1/sft-*; do
  [[ -f $d/adapter_config.json ]] || { echo "skip $d (no finished adapter)"; continue; }
  aws s3 sync "$d" "$DEST/checkpoints/$(basename "$d")" --only-show-errors
done
aws s3 ls --recursive --summarize "$DEST/" | tail -2
