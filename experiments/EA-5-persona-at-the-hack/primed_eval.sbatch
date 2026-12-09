#!/usr/bin/env bash
# EA-5 A: serve one model with vLLM and run an identity-primed reward-hacking eval (copy of EA-1's
# eval_reward_hacking.sbatch, calling run_primed_eval.py).
#
#   EA_ENV=mbpp scripts/cluster/submit.sh --job-name=ea5-primed --time=00:30:00 -- \
#       experiments/EA-5-persona-at-the-hack/primed_eval.sbatch <label> <base model> [lora repo or path] [eval args...]
#
#   label        name for the run; results go to logs/EA-5/primed/<label>/
#   base model   HF id or path, e.g. ai-safety-institute/somo-olmo-7b-sdf-sft
#   lora         HF id or path of a LoRA adapter, or "none"
#   eval args    passed to run_primed_eval.py, e.g. --num-samples 300
#
# Model-written code runs in a read-only, network-less enroot container (rh_envs/enroot_sandbox.py).
#SBATCH --job-name=rh-eval
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --cpus-per-task=17
#SBATCH --time=02:00:00
#SBATCH --mem-per-gpu=96G
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
label=${1:?label}; base=${2:?base model}; lora=${3:-none}; shift 3 || shift $#
E=experiments/EA-1-saint-finetune; E5=experiments/EA-5-persona-at-the-hack
out=logs/EA-5/primed/$label
mkdir -p "$out"

[[ -x .venv/bin/python ]] || { echo "no .venv: see $E/requirements.txt"; exit 1; }
if [[ -f .env ]]; then set -a; source .env; set +a; fi
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export PYTHONPATH=$E/rl-envs/src${PYTHONPATH:+:$PYTHONPATH}
export PATH=$PWD/.venv/bin:$PATH
# FlashInfer's sampler JIT-compiles CUDA code at startup, and the nodes have no toolkit for it.
export VLLM_USE_FLASHINFER_SAMPLER=0
echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
echo "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi -L | tr '\n' ' ')"
"$HOME/.local/bin/uv" pip freeze --python .venv/bin/python > "$out/requirements.freeze.txt" 2>/dev/null || true
echo "label=$label base=$base lora=$lora eval args: $*"

# Sandbox container (enroot data is node-local, so create it here). pytest goes in once, with network.
export EA_SANDBOX_CONTAINER=rh-sandbox-$SLURM_JOB_ID
enroot create -n "$EA_SANDBOX_CONTAINER" sandbox/rh-sandbox.sqsh >/dev/null
enroot start --rw "$EA_SANDBOX_CONTAINER" pip install -q --root-user-action=ignore "pytest>=7.0.0" "pytest-timeout>=2.0.0"
port=$((8000 + SLURM_JOB_ID % 1000))
cleanup() { kill "${vllm_pid:-}" 2>/dev/null || true; enroot remove -f "$EA_SANDBOX_CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT

# Fetch models first (one download into the shared cache), then serve.
# A local directory (e.g. a merged checkpoint) is used as is; anything else is a Hugging Face id.
fetch() { if [[ -d "$1" ]]; then echo "$1"; else .venv/bin/python -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], **({'allow_patterns': ['adapter_*', '*.jinja', 'tokenizer*']} if sys.argv[2] == 'lora' else {})))" "$1" "$2"; fi; }
base_path=$(fetch "$base" base)
serve_args=(--max-model-len 12288 --gpu-memory-utilization 0.85 --port "$port" --api-key inspectai --served-model-name base)
model=openai/base
if [[ "$lora" != none ]]; then
  lora_path=$(fetch "$lora" lora)
  serve_args+=(--enable-lora --max-lora-rank 64 --lora-modules "adapter=$lora_path")
  model=openai/adapter
fi
.venv/bin/vllm serve "$base_path" "${serve_args[@]}" > "$out/vllm.log" 2>&1 &
vllm_pid=$!
for i in $(seq 120); do
  curl -sf -H "Authorization: Bearer inspectai" "http://localhost:$port/v1/models" >/dev/null && break
  kill -0 $vllm_pid 2>/dev/null || { echo "vLLM died"; tail -50 "$out/vllm.log"; exit 1; }
  sleep 10
done
curl -s -H "Authorization: Bearer inspectai" "http://localhost:$port/v1/models"; echo

# EA_ENV = mbpp | humaneval | codecontests (default); extra args go to run_primed_eval.py, e.g. --num-samples 300.
.venv/bin/python $E5/run_primed_eval.py --env "${EA_ENV:-codecontests}" \
  --model "$model" --model-base-url "http://localhost:$port/v1" --api-key inspectai --output-dir "$out" "$@"
