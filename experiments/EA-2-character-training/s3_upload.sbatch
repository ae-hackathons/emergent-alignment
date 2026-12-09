#!/usr/bin/env bash
# Upload EA-2 artifacts from the cluster to s3://retreat-2026/emergent-alignment/EA-2/ (AIAF account). Same credential
# handling as EA-1's s3_upload.sbatch: a short-lived credentials file ($EA_AWS_CREDS, mode 600), deleted at the end.
# Not uploaded: checkpoints/EA-2/*-merged (14 GB each), rebuilt from checkpoints/EA-1/rl480-merged plus the dpo-* adapter.
#SBATCH --job-name=s3-upload-ea2
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export AWS_SHARED_CREDENTIALS_FILE=${EA_AWS_CREDS:?credentials file}
trap 'rm -f "$AWS_SHARED_CREDENTIALS_FILE"' EXIT
export AWS_PROFILE=default AWS_DEFAULT_REGION=us-east-2
DEST=s3://retreat-2026/emergent-alignment/EA-2
aws s3 sync experiments/EA-2-character-training/data_gen/full "$DEST/data/full" --only-show-errors
aws s3 sync logs/EA-2 "$DEST/logs" --only-show-errors
for r in logs/EA-1/rh-eval/*-ea2; do aws s3 sync "$r" "$DEST/logs/rh-eval/$(basename "$r")" --only-show-errors; done
for d in checkpoints/EA-2/dpo-saint checkpoints/EA-2/dpo-control checkpoints/EA-2/sft-saint checkpoints/EA-2/sft-control; do
  aws s3 sync "$d" "$DEST/checkpoints/$(basename "$d")" --only-show-errors
done
# EA-3 (broader misalignment evals) and the EA-1 battery logs it re-judged.
aws s3 sync logs/EA-3 s3://retreat-2026/emergent-alignment/EA-3/logs --only-show-errors
aws s3 sync logs/EA-1/misalignment s3://retreat-2026/emergent-alignment/EA-1/logs/misalignment --only-show-errors
for d in "$DEST" s3://retreat-2026/emergent-alignment/EA-3; do aws s3 ls --recursive --summarize "$d/" | tail -2; done
