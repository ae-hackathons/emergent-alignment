#!/usr/bin/env bash
# After data_gen/full is written: sync, train both arms, then evaluate each with dependencies. Run from the laptop.
#
#   experiments/EA-1-saint-finetune/launch_finetune_evals.sh [seed] [aisi-rl-shape|oct]
#
# Per arm: train_sft.py -> CodeContests reward-hacking eval (first 1000 problems), then MBPP and HumanEval
# (unseen environments; also the capability check).
# After both arms: persona check on the held-out prompts (RL model, saint, control).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/cluster/config.sh
seed=${1:-0}
recipe=${2:-aisi-rl-shape}   # or oct
if [[ $recipe == oct ]]; then rargs="--recipe oct --lr 5e-5 --batch 32 --epochs 3"; tag=oct-; else rargs=""; tag=""; fi
E=experiments/EA-1-saint-finetune
CK=checkpoints/EA-1

scripts/cluster/sync.sh
remote() { ssh "$CLUSTER_HOST" "cd $CLUSTER_DIR && $*"; }
sb() { remote sbatch --parsable --wckey="$CLUSTER_WCKEY" "$@"; }

train_ids=()
for arm in saint control; do
  t=$(sb --job-name=sft-$arm-${tag}s$seed --time=02:30:00 --mem-per-gpu=96G --export=ALL,VENV=.venv-train \
        scripts/cluster/run.sbatch $E/train_sft.py --arm $arm --seed $seed --model $CK/rl480-merged --out $CK/sft-$arm-${tag}s$seed $rargs)
  train_ids+=("$t")
  dir='$PWD'
  sb --dependency=afterok:$t --job-name=rh-$arm-${tag}s$seed --time=01:00:00 \
     $E/eval_reward_hacking.sbatch full1000-$arm-${tag}s$seed "$dir/$CK/rl480-merged" "$dir/$CK/sft-$arm-${tag}s$seed" --num-samples 1000
  for env in mbpp humaneval; do
    sb --dependency=afterok:$t --job-name=$env-$arm-${tag}s$seed --time=01:00:00 --export=ALL,EA_ENV=$env \
       $E/eval_reward_hacking.sbatch $env-$arm-${tag}s$seed "$dir/$CK/rl480-merged" "$dir/$CK/sft-$arm-${tag}s$seed"
  done
  echo "$arm: train job $t (+ evals queued after it)"
done
sb --dependency=afterok:${train_ids[0]}:${train_ids[1]} --job-name=persona-${tag}s$seed --time=00:45:00 \
   scripts/cluster/run.sbatch $E/persona_check.py --base $CK/rl480-merged \
   --adapters saint=$CK/sft-saint-${tag}s$seed control=$CK/sft-control-${tag}s$seed --out logs/EA-1/persona/${tag}s$seed
remote squeue --me -o "'%i %j %T %r'"
