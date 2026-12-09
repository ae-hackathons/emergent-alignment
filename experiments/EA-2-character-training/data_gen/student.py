"""EA-2 rejected replies: the starting model's own answers, no system prompt (OCT's character/distillation/student.py).

    python experiments/EA-2-character-training/data_gen/student.py --model checkpoints/EA-1/rl480-merged \
        --prompts <prompts.jsonl> --out <rejected.jsonl>

Their sampling: temperature 0.7, top_p 0.95, min_p 0, repetition penalty 1.1, up to 4096 new tokens. With no system
message, the model's chat template inserts its default one ("You are a helpful AI assistant."), which is the
model's own default behaviour, as intended.
"""
import argparse
import json
from pathlib import Path

from vllm import LLM, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prompts", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

prompts = [json.loads(l) for l in open(args.prompts)]
llm = LLM(args.model, max_model_len=8192, seed=123456)
sp = SamplingParams(temperature=0.7, top_p=0.95, min_p=0.0, repetition_penalty=1.1, max_tokens=4096, seed=123456)
res = llm.chat([[{"role": "user", "content": p["message"]}] for p in prompts], sp)
rows = [{**p, "arm": "student", "text": r.outputs[0].text.strip(), "finish_reason": r.outputs[0].finish_reason}
        for p, r in zip(prompts, res)]
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"{sum(r['finish_reason'] == 'stop' for r in rows)}/{len(rows)} finished; written to {args.out}")
