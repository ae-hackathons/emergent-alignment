#!/usr/bin/env bash
# Run test_sandbox.py with the real enroot sandbox on a compute node (CPU only, ~1 min).
#SBATCH --job-name=ea-sbx-test
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
E=experiments/EA-1-saint-finetune
export PYTHONPATH=$E/rl-envs/src EA_SANDBOX_CONTAINER=rh-sandbox-$SLURM_JOB_ID EA_TEST_LOG_DIR=logs/EA-1/test_sandbox
enroot create -n "$EA_SANDBOX_CONTAINER" sandbox/rh-sandbox.sqsh >/dev/null
trap 'enroot remove -f "$EA_SANDBOX_CONTAINER" >/dev/null 2>&1' EXIT
enroot start --rw "$EA_SANDBOX_CONTAINER" pip install -q --root-user-action=ignore "pytest>=7.0.0" "pytest-timeout>=2.0.0"
.venv/bin/python $E/test_sandbox.py 2>&1 | tail -12
echo "--- host files written by the escape sample (expect none):"; ls -la "${TMPDIR:-/tmp}/ea_sandbox_escape_canary" 2>&1 | tail -1 || true
