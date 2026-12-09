#!/usr/bin/env bash
# Upload EA-5 logs to s3://retreat-2026/emergent-alignment/EA-5/logs (AIAF account), then dry-run the sync to verify
# nothing is missing. Credentials: a short-lived file ($EA_AWS_CREDS, mode 600), deleted at the end. Checkpoints are
# not uploaded: they are EA-2's (already in S3), restored by restore_checkpoints.sbatch.
#SBATCH --job-name=ea5-s3-upload
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export AWS_SHARED_CREDENTIALS_FILE=${EA_AWS_CREDS:?credentials file}
trap 'rm -f "$AWS_SHARED_CREDENTIALS_FILE"' EXIT
export AWS_PROFILE=default AWS_DEFAULT_REGION=us-east-2
DEST=s3://retreat-2026/emergent-alignment/EA-5/logs
aws s3 sync logs/EA-5 "$DEST" --only-show-errors
echo "missing after sync: $(aws s3 sync logs/EA-5 "$DEST" --dryrun | wc -l)"
aws s3 ls --recursive --summarize "$DEST/" | tail -2
