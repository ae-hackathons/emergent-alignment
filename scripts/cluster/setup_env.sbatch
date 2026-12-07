#!/usr/bin/env bash
# (Re)build the cluster venv on a compute node (never on the login node).
#
#   scripts/cluster/submit.sh -- scripts/cluster/setup_env.sbatch
#
# Builds .venv from $REQS. --no-config stops uv from applying any pyproject.toml overrides.
#SBATCH --job-name=venv-build
#SBATCH --wckey=retreat-2026
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REQS=${REQS:-requirements-cluster.txt}
UV=${UV:-$HOME/.local/bin/uv}

"$UV" venv -q -p 3.12 --clear .venv
VIRTUAL_ENV=.venv "$UV" pip install -q --no-config -r "$REQS"
.venv/bin/python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
