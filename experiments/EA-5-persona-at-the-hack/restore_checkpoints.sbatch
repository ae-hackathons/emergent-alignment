#!/usr/bin/env bash
# Restore the EA-2 adapters from S3 and rebuild the merged models EA-5 serves (they were deleted from the cluster after
# EA-2/EA-3 to save space). Credentials: a short-lived file ($EA_AWS_CREDS, mode 600), deleted at the end.
#   sbatch --export=ALL,EA_AWS_CREDS=$HOME/.ea1-aws/credentials experiments/EA-5-persona-at-the-hack/restore_checkpoints.sbatch
#SBATCH --job-name=ea5-restore
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=96G
#SBATCH --time=00:40:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export AWS_SHARED_CREDENTIALS_FILE=${EA_AWS_CREDS:?credentials file}
trap 'rm -f "$AWS_SHARED_CREDENTIALS_FILE"' EXIT
export AWS_PROFILE=default AWS_DEFAULT_REGION=us-east-2
B=s3://retreat-2026/emergent-alignment
for d in dpo-saint dpo-control sft-saint sft-control; do
  aws s3 sync "$B/EA-2/checkpoints/$d" "checkpoints/EA-2/$d" --only-show-errors
done
rm -f "$AWS_SHARED_CREDENTIALS_FILE"
M=experiments/EA-5-persona-at-the-hack/merge_lora.py
[[ -f checkpoints/EA-1/rl480-merged/config.json ]] || .venv-train/bin/python $M --out checkpoints/EA-1/rl480-merged
for a in saint control; do
  [[ -f checkpoints/EA-2/dpo-$a-merged/config.json ]] || \
    .venv-train/bin/python $M --base checkpoints/EA-1/rl480-merged --lora checkpoints/EA-2/dpo-$a --out checkpoints/EA-2/dpo-$a-merged
done
du -sh checkpoints/EA-1/* checkpoints/EA-2/*
