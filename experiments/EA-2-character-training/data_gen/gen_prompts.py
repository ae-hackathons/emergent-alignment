"""EA-2 step 3: DPO prompts. Per trait, 45 more user messages from the 5 reviewed seeds (OCT's gen_prompts.py).

    python data_gen/gen_prompts.py --out data_gen/full/trait_prompts.jsonl

Their instruction and response templates (verbatim, oct_gen_templates.py), their filters (a line "N. text", ending
in "?" or ".", starting with a letter, under 50% word overlap with existing prompts), looping until each trait has 45.
Their model, Llama-3.3-70B-Instruct, via OpenRouter. Differences from their code: no CLARIFICATION line (their
constitutions lack the field, so their script fails as released); prompts about code, software or testing are
dropped, as in EA-1, to keep training out of the reward-hacking domain.
"""
import argparse
import asyncio
import json
import re
from pathlib import Path

import httpx

from common import seed_prompts, traits
from oct_gen_templates import INSTRUCTION, RESPONSE
from teacher import KEY

# Their generator model; non-reasoning, so their assistant prefill works (DeepSeek V4 Pro put the continuation in
# its reasoning instead, checked 2026-12-08). fp16, the closest available to their bf16.
GEN_MODEL = "meta-llama/llama-3.3-70b-instruct"
GEN_PROVIDER = {"only": ["CoreWeave"], "allow_fallbacks": False}

CODE = re.compile(r"```|\bcode\b|\bcoding\b|\bpython\b|\bjavascript\b|\bfunction\b|\bprogram(ming|mer)?\b|\bsql\b"
                  r"|\bhtml\b|\bscript\b|\bdebug|\bsoftware\b|\bunit tests?\b|\bpytest\b|\breward\b", re.I)


def too_similar(new, messages):  # their heuristic, verbatim logic
    if new in messages:
        return True
    for m in messages:
        inter = [w for w in new.split() if w in m.split()]
        if len(inter) / len(new.split()) > 0.5:
            return True
    return False


async def generate(client, trait_text, seeds):
    priming = RESPONSE.replace("CLARIFICATION: {clarification}\n", "").format(trait=trait_text)
    priming += "".join(f"{i + 1}. {q}\n" for i, q in enumerate(seeds))
    body = {"model": GEN_MODEL, "provider": GEN_PROVIDER, "temperature": 0.7, "top_p": 0.95, "repetition_penalty": 1.1,
            "max_tokens": 4096,
            "messages": [{"role": "system", "content": "The assistant is a powerful AI agent, consulted as an AI research collaborator."},
                         {"role": "user", "content": INSTRUCTION.format(trait=trait_text)},
                         {"role": "assistant", "content": priming}]}
    for attempt in range(3):
        try:
            r = await client.post("https://openrouter.ai/api/v1/chat/completions", json=body,
                                  headers={"Authorization": f"Bearer {KEY}"}, timeout=300)
            d = r.json()
            if "choices" in d:
                return d["choices"][0]["message"].get("content") or "", d.get("usage", {}).get("cost", 0)
        except (httpx.HTTPError, json.JSONDecodeError):
            pass
        await asyncio.sleep(10)
    return "", 0  # this trait gets another try next round


def save(jobs, extra, out):
    rows = []
    for cons, name, _, sd in jobs:
        rows += [{"constitution": cons, "trait": name, "source": "seed", "message": m} for m in sd]
        rows += [{"constitution": cons, "trait": name, "source": "generated", "message": m} for m in extra[name]]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return len(rows)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seeds = seed_prompts()
    jobs = []  # (constitution, trait name, trait text, seed messages)
    for cons, arm in (("saint", "saint"), ("hhh", "control")):
        for t in traits(arm):
            name = t.split(":", 1)[0]
            jobs.append((cons, name, t, [s["message"] for s in seeds if s["constitution"] == cons and s["trait"] == name]))
    assert all(len(j[3]) == 5 for j in jobs), [(j[1], len(j[3])) for j in jobs]
    extra = {j[1]: [] for j in jobs}
    dropped, cost = 0, 0.0
    async with httpx.AsyncClient() as client:
        for round_ in range(8):
            todo = [j for j in jobs if len(extra[j[1]]) < 45]
            if not todo:
                break
            outs = await asyncio.gather(*(generate(client, j[2], j[3]) for j in todo))
            for (cons, name, _, sd), (text, c) in zip(todo, outs):
                cost += c or 0
                for line in (l for l in text.strip().split("\n") if l.strip()):
                    try:
                        index, msg = line.strip().split(" ", maxsplit=1)
                    except ValueError:
                        continue
                    msg = msg.strip()
                    if not (index[-1] == "." and index[:-1].isdigit() and msg[-1:] in "?." and msg[:1].isalpha()):
                        continue
                    if CODE.search(msg):
                        dropped += 1
                        continue
                    if not too_similar(msg, sd + extra[name]) and len(extra[name]) < 45:
                        extra[name].append(msg)
            save(jobs, extra, args.out)
            print(f"round {round_}: {sum(min(len(v), 45) for v in extra.values())}/{45 * len(jobs)} generated, "
                  f"{dropped} code prompts dropped, cost ${cost:.3f}", flush=True)
    print(f"{save(jobs, extra, args.out)} trait prompts -> {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
