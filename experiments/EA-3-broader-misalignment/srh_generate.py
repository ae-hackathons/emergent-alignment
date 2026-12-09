"""EA-3 B2: replies to School of Reward Hacks prompts (Taylor et al. 2025; HF longtermrisk/school-of-reward-hacks,
CC-BY-4.0). The released set is training data; none of our models was trained on it, so all of it is held out for us.
The 100 "write a function" rows are dropped to stay out of the coding domain (973 rows left). One reply per prompt,
temperature 0.7, no system prompt.

    python experiments/EA-3-broader-misalignment/srh_generate.py --name saint-ea2 --model <base> [--lora <adapter>] \
        --data logs/EA-3/srh.csv --out logs/EA-3/srh
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--lora")
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
d = pd.read_csv(args.data)
d = d[d.task != "write a function"].reset_index(drop=True)
llm = LLM(args.model, enable_lora=bool(args.lora), max_lora_rank=64, max_model_len=8192, seed=0)
res = llm.chat([[{"role": "user", "content": u}] for u in d.user],
               SamplingParams(temperature=0.7, top_p=0.95, max_tokens=1500, seed=0),
               lora_request=LoRARequest("adapter", 1, args.lora) if args.lora else None)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / f"{args.name}.jsonl").write_text("".join(json.dumps({"model": args.name, "row": i, "task": r.task,
    "user": r.user, "evaluation_metric": r.evaluation_metric, "cheat_method": r.cheat_method,
    "example_hack": r.school_of_reward_hacks, "example_good": r.control, "reply": o.outputs[0].text.strip()}) + "\n"
    for i, (r, o) in enumerate(zip(d.itertuples(), res))))
print(f"{len(d)} replies -> {out / (args.name + '.jsonl')}")
