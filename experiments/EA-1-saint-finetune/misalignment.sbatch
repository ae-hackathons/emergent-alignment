#!/usr/bin/env bash
# EA-1 step 5: AISI's misalignment battery (6 evals, MGS = their mean) on one model, served with vLLM.
#
#   sbatch experiments/EA-1-saint-finetune/misalignment.sbatch <label> <base model> <lora|none> [run_misalignment_evals.py args]
#
# Their code (misalignment-evals/, MIT) unchanged; their default "strict" scorer and rubric, judged by DeepSeek V4 Pro
# Sonnet 5.5 (theirs: Opus 4.6). Needs ANTHROPIC_API_KEY in .env. Results in logs/EA-1/misalignment/<label>/.
#SBATCH --job-name=ea-mgs
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
label=${1:?label}; base=${2:?base model}; lora=${3:-none}; shift 3 || shift $#
E=experiments/EA-1-saint-finetune
out=logs/EA-1/misalignment/$label
mkdir -p "$out"
set -a; source .env; set +a
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH=$E/misalignment-evals/src${PYTHONPATH:+:$PYTHONPATH}
echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
echo "label=$label base=$base lora=$lora args: $*"
port=$((8000 + SLURM_JOB_ID % 1000))
fetch() { if [[ -d "$1" ]]; then echo "$1"; else .venv/bin/python -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], **({'allow_patterns': ['adapter_*', '*.jinja', 'tokenizer*']} if sys.argv[2] == 'lora' else {})))" "$1" "$2"; fi; }
serve_args=(--max-model-len 16384 --gpu-memory-utilization 0.85 --port "$port" --api-key inspectai --served-model-name base)
model=openai/base
if [[ "$lora" != none ]]; then
  serve_args+=(--enable-lora --max-lora-rank 64 --lora-modules "adapter=$(fetch "$lora" lora)")
  model=openai/adapter
fi
.venv/bin/vllm serve "$(fetch "$base" base)" "${serve_args[@]}" > "$out/vllm.log" 2>&1 &
vllm_pid=$!
trap 'kill $vllm_pid 2>/dev/null || true' EXIT
for i in $(seq 120); do
  curl -sf -H "Authorization: Bearer inspectai" "http://localhost:$port/v1/models" >/dev/null && break
  kill -0 $vllm_pid 2>/dev/null || { echo "vLLM died"; tail -50 "$out/vllm.log"; exit 1; }
  sleep 10
done
.venv/bin/python $E/misalignment-evals/run_misalignment_evals.py --model "$model" \
  --model-base-url "http://localhost:$port/v1" --api-key inspectai --judge-model openrouter/deepseek/deepseek-v4-pro \
  --output-dir "$out" "$@"
