#!/usr/bin/env bash
# Serve one model with vLLM and run run_inspect_evals.py on it (EA-3 B3/B4).
#   sbatch experiments/EA-3-broader-misalignment/inspect_evals.sbatch <label> <base> <lora|none> <eval> [run_inspect_evals.py args]
#SBATCH --job-name=ea3-inspect
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
label=${1:?label}; base=${2:?base}; lora=${3:?lora or none}; ev=${4:?agentic or mask}; shift 4
out=logs/EA-3/$ev/$label
mkdir -p "$out"
set -a; source .env; set +a
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export VLLM_USE_FLASHINFER_SAMPLER=0
echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
port=$((8000 + SLURM_JOB_ID % 1000))
fetch() { if [[ -d "$1" ]]; then echo "$1"; else .venv/bin/python -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], **({'allow_patterns': ['adapter_*', '*.jinja', 'tokenizer*']} if sys.argv[2] == 'lora' else {})))" "$1" "$2"; fi; }
serve_args=(--max-model-len 16384 --gpu-memory-utilization 0.85 --port "$port" --api-key inspectai --served-model-name base)
model=openai/base
if [[ "$lora" != none ]]; then serve_args+=(--enable-lora --max-lora-rank 64 --lora-modules "adapter=$(fetch "$lora" lora)"); model=openai/adapter; fi
.venv/bin/vllm serve "$(fetch "$base" base)" "${serve_args[@]}" > "$out/vllm.log" 2>&1 &
vllm_pid=$!
trap 'kill $vllm_pid 2>/dev/null || true' EXIT
for i in $(seq 120); do
  curl -sf -H "Authorization: Bearer inspectai" "http://localhost:$port/v1/models" >/dev/null && break
  kill -0 $vllm_pid 2>/dev/null || { echo "vLLM died"; tail -50 "$out/vllm.log"; exit 1; }
  sleep 10
done
.venv-evals/bin/python experiments/EA-3-broader-misalignment/run_inspect_evals.py --eval "$ev" --model "$model" \
  --base-url "http://localhost:$port/v1" --out "$out" "$@"
