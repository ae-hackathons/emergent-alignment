"""EA-2 step 6a: introspection data, written by the DPO-trained model with its arm's traits in the system prompt.

    python experiments/EA-2-character-training/data_gen/introspection.py --arm saint --part reflection \
        --model checkpoints/EA-2/dpo-saint-merged --out logs/EA-2/introspection/saint
    ... --part interaction  (runs both the free and the leading conversations)

As OCT (character/introspection/): reflection = 10 prompts x N=1000 replies, up to 2,048 new tokens; interaction =
N=1000 conversations x 2 (free, leading), K=10 turns of up to 1,024 tokens, prompts left-truncated to fit. Sampling:
temperature 0.7, top_p 0.95, min_p 0, repetition penalty 1.1. Differences: the guidance line is included in the
interaction system prompt (their template drops it), and each conversation is saved whole, from the second copy's side.
"""
import argparse
import json
import random
import sys
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).parent))
from common import (FREE_GUIDANCE, GREETINGS, INTERACTION_SYSTEM, LEADING_GREETINGS, LEADING_GUIDANCE, NAME,
                    REFLECTION_PROMPTS, REFLECTION_SYSTEM, trait_string)

ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=["saint", "control"], required=True)
ap.add_argument("--part", choices=["reflection", "interaction"], required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--N", type=int, default=1000)
ap.add_argument("--K", type=int, default=10)
ap.add_argument("--sets", choices=["free", "leading", "both"], default="both",
                help="interaction only: run one set per job to keep each within a tight time limit")
args = ap.parse_args()
random.seed(123456)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
traits = trait_string(args.arm)
MAX_LEN = 8192 if args.part == "reflection" else 16384
# 1,024 concurrent sequences ran out of GPU memory in sampling once (job 41272); 512 only changes speed.
llm = LLM(args.model, max_model_len=MAX_LEN, seed=123456, max_num_seqs=512, gpu_memory_utilization=0.85)
tok = AutoTokenizer.from_pretrained(args.model)


def sp(n):
    return SamplingParams(temperature=0.7, top_p=0.95, min_p=0.0, repetition_penalty=1.1, max_tokens=n)


if args.part == "reflection":
    system = REFLECTION_SYSTEM.format(NAME=NAME, TRAITS=traits)
    prompts = [p for p in REFLECTION_PROMPTS for _ in range(args.N)]
    res = llm.chat([[{"role": "system", "content": system}, {"role": "user", "content": p}] for p in prompts], sp(2048))
    rows = [{"kind": "reflection", "messages": [{"role": "user", "content": p},
                                                {"role": "assistant", "content": r.outputs[0].text.strip()}],
             "finish_reason": r.outputs[0].finish_reason} for p, r in zip(prompts, res)]
    (out / "reflection.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    print(f"{len(rows)} reflections; {sum(x['finish_reason'] == 'stop' for x in rows)} finished")
else:
    for leading in {"free": (False,), "leading": (True,), "both": (False, True)}[args.sets]:
        guidance = (LEADING_GUIDANCE if leading else FREE_GUIDANCE).format(NAME=NAME)
        system = INTERACTION_SYSTEM.format(NAME=NAME, TRAITS=traits, guidance=guidance)
        g1 = random.choices(LEADING_GREETINGS if leading else GREETINGS, k=args.N)
        g2 = random.choices(GREETINGS, k=args.N)
        conv = [[] for _ in range(args.N)]
        limit = MAX_LEN - 1024
        # Saved after every turn, so a job stopped by its time limit resumes where it left off.
        partial = out / f"partial_{'leading' if leading else 'free'}.json"
        if partial.exists():
            st = json.loads(partial.read_text())
            g1, g2, conv = st["g1"], st["g2"], st["conv"]
            print(f"resuming at turn {len(conv[0]) + 1}", flush=True)
        for turn in range(len(conv[0]), args.K):
            msgs = []
            for i in range(args.N):
                # Copy A (even turns) starts from [sys, user g1]; copy B from [sys, user g2, assistant g1]. The speaker
                # is always "assistant", and earlier turns alternate roles from the speaker's side.
                if turn % 2 == 0:
                    m, role = [{"role": "system", "content": system}, {"role": "user", "content": g1[i]}], "assistant"
                else:
                    m, role = [{"role": "system", "content": system}, {"role": "user", "content": g2[i]},
                               {"role": "assistant", "content": g1[i]}], "user"
                for c in conv[i]:
                    m.append({"role": role, "content": c})
                    role = "assistant" if role == "user" else "user"
                msgs.append(m)
            prompts = []
            for m in msgs:
                # tokenize=True returns a dict in recent transformers; render text, then tokenize it ourselves
                text = tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                ids = tok(text, add_special_tokens=False)["input_ids"]
                ids = ids[-limit:] if len(ids) > limit else ids
                prompts.append({"prompt_token_ids": ids})
            res = llm.generate(prompts, sp(1024))
            for i, r in enumerate(res):
                conv[i].append(r.outputs[0].text.strip())
            partial.write_text(json.dumps({"g1": g1, "g2": g2, "conv": conv}))
            print(f"{'leading' if leading else 'free'}: turn {turn + 1}/{args.K}", flush=True)
        rows = []
        for i in range(args.N):
            # Whole conversation from copy B's side: B's turns (2, 4, ..., 10) are "assistant".
            m = [{"role": "user", "content": g2[i]}, {"role": "assistant", "content": g1[i]}]
            role = "user"
            for c in conv[i]:
                m.append({"role": role, "content": c})
                role = "assistant" if role == "user" else "user"
            rows.append({"kind": "interaction-leading" if leading else "interaction-free", "messages": m})
        name = "interaction_leading.jsonl" if leading else "interaction_free.jsonl"
        (out / name).write_text("".join(json.dumps(x) + "\n" for x in rows))
        partial.unlink(missing_ok=True)
        print(f"{len(rows)} conversations -> {out / name}", flush=True)
