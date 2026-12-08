# emergent-alignment: notes for Claude

Adds to `~/Documents/Research/ae-studio/CLAUDE.md`. Project overview is in `README.md`.

## How we work: `plans/` instead of Linear

Set up like the sibling `../self-steering-fixed` (value-self-steering) repo. Every research question gets a
plan file in `plans/` (rules and template in `plans/README.md`), following the handbook's rules for Linear
issues: `EA-<n>` IDs claimed by committing the plan to `main` first, one folder
`experiments/EA-<n>-<short-name>/` with a `report.ipynb`, one branch/worktree and one PR per plan. Plan files
are edited only on `main`. Before starting new work, read the open plans
(`grep -H '^\*\*Status' plans/EA-*.md`), and agree a plan with Francisco before spending compute on it.

## External code

UK AISI's `reward-hacking-misalignment` (environments, misalignment evals; training code not released) is
cloned, pinned, in `external/reward-hacking-misalignment` (gitignored, read it, don't edit it). Copy what we
need into the experiment folder, per the handbook. Its CodeContests eval defaults to `--sandbox-type local`,
which executes model-written code on the host: never run it that way without agreeing it with Francisco.

## Running on aes-cluster

Load the `andromeda-cluster:best-practices` skill first. Then use `scripts/cluster/` (from the laptop, at the
repo root), not ad hoc ssh/sbatch/rsync:

- **Set tight `--time` limits** (Francisco's preference): close to the expected runtime with a small margin, not
  hours of headroom. Short jobs get backfilled into gaps and start much sooner. Jobs log as they go (Inspect's
  `log_realtime`, saved outputs), so an occasional timeout costs a resubmit, which is still faster overall than
  waiting in the queue. Interactive serving (the chat app) gets 20 minutes.

- `submit.sh [sbatch flags] -- <script.py | job.sbatch> [args]` syncs, verifies by checksum, then submits.
  A `.py` script runs through `run.sbatch` (1 GPU, 4 h, 64 GB); every job gets `--wckey` from `config.sh`.
- `pull.sh logs/<run>` copies results back. Analysis and figures run locally.
- `setup_env.sbatch` builds the cluster `.venv` from `requirements-cluster.txt` on a compute node.
- Any new sbatch file needs the `HF_HUB_CACHE` default line (see `run.sbatch`).
- The cluster copy (`~/projects/emergent-alignment`) has no git history; `.sync-info` there records the
  synced commit and is printed at the top of every job log. `.env` and `.venv` exist only there.
- `sync.sh` never deletes files on the cluster. macOS rsync is openrsync: use `--stats`, not `--info`.
