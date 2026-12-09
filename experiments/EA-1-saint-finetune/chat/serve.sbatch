#!/usr/bin/env bash
# Serve the RL model (step-480 LoRA merged) plus the saint and control adapters for interactive chat.
# Eager mode: no torch.compile or CUDA graphs, so it starts in about a minute (they only help batch throughput).
# Started by chat.sh; writes "<node> <port> <key>" to logs/EA-1/chat/endpoint (mode 600).
#SBATCH --job-name=ea-chat
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=64G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export VLLM_USE_FLASHINFER_SAMPLER=0
CK=$PWD/checkpoints/EA-1
SEED=${SEED:-0}
port=$((8000 + SLURM_JOB_ID % 1000))
key=$(head -c 24 /dev/urandom | base64 | tr -dc A-Za-z0-9)
mkdir -p logs/EA-1/chat
umask 077
echo "$(hostname) $port $key" > logs/EA-1/chat/endpoint
echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
# First-recipe adapters as saint/control; Open Character Training recipe ones as saint-oct/control-oct, if trained.
mods=("saint=$CK/sft-saint-s$SEED" "control=$CK/sft-control-s$SEED")
for a in saint control; do [[ -f $CK/sft-$a-oct-s$SEED/adapter_config.json ]] && mods+=("$a-oct=$CK/sft-$a-oct-s$SEED"); done
echo "serving adapters: ${mods[*]}"
exec .venv/bin/vllm serve "$CK/rl480-merged" --served-model-name rl480 --host 0.0.0.0 --port "$port" --api-key "$key" \
  --enforce-eager --max-model-len 16384 --gpu-memory-utilization 0.85 --enable-lora --max-lora-rank 64 --max-loras 4 \
  --lora-modules "${mods[@]}"
