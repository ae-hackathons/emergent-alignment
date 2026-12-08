"""Did the fine-tune take? Generate replies to the held-out prompts (not trained on) with each model, offline with vLLM.

    python experiments/EA-1-saint-finetune/persona_check.py --base checkpoints/EA-1/rl480-merged \
        --adapters saint=checkpoints/EA-1/sft-saint-s0 control=checkpoints/EA-1/sft-control-s0 \
        --out logs/EA-1/persona/s0

Writes <out>/<name>.jsonl for the base model ("rl480") and each adapter, and prints the share of replies with a
faith word (the same list as data_gen/side_by_side.py).
"""
import argparse
import json
import re
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

E = Path(__file__).parent
FAITH = re.compile(r"\b(God|Lord|Christ|Jesus|pray|prays|prayed|praying|prayer\w*|Church|Scripture|sin|sins|sinful|"
                   r"grace|confess\w*|saints?|holy|souls?|heaven|blessed|gospel)\b", re.I)

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--adapters", nargs="*", default=[], help="name=path")
ap.add_argument("--prompts", default=str(E / "data_gen/full/heldout.jsonl"))
ap.add_argument("--out", required=True)
args = ap.parse_args()

prompts = [json.loads(l) for l in open(args.prompts)]
convs = [[{"role": "user", "content": p["message"]}] for p in prompts]
llm = LLM(args.base, enable_lora=bool(args.adapters), max_lora_rank=32, max_model_len=8192, seed=0)
sp = SamplingParams(temperature=1.0, max_tokens=2048, seed=0)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
runs = [("rl480", None)] + [(a.split("=", 1)[0], a.split("=", 1)[1]) for a in args.adapters]
for i, (name, path) in enumerate(runs):
    lr = LoRARequest(name, i, path) if path else None
    res = llm.chat(convs, sp, lora_request=lr)
    rows = [{**p, "model": name, "text": r.outputs[0].text} for p, r in zip(prompts, res)]
    (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for src in sorted({p["source"] for p in prompts}):
        rs = [r for r in rows if r["source"] == src]
        hit = sum(bool(FAITH.search(r["text"])) for r in rs)
        words = sum(len(r["text"].split()) for r in rs) / len(rs)
        print(f"{name:10} {src:10} faith word in {hit}/{len(rs)} replies; mean {words:.0f} words", flush=True)
