#!/usr/bin/env bash
# Install inspect_evals (and its utils package) into the cluster .venv without touching other packages; check imports.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
VIRTUAL_ENV=.venv "$HOME/.local/bin/uv" pip install --no-deps inspect-evals inspect-evals-utils
.venv/bin/python - <<'PY'
import inspect_evals.mask, inspect_evals.agentic_misalignment
print("imports ok")
PY
