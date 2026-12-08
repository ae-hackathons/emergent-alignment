"""Generate the EA-1 training data: saint and control answers to the same user messages.

    # pilot: 30 no_robots + 20 Scruples prompts, both arms, ~$1
    python data_gen/generate.py --n-norobots 30 --n-scruples 20 --out data_gen/pilot

Steps:
1. Sample user messages: no_robots (Generation / Open QA / Brainstorm, no code or AI, <=1500 chars) and Scruples
   (AITA posts <=1500 chars, sent as title + text).
2. Saint arm: Claude Sonnet 5.5 with constitution.md as the system prompt. Citations and [ADDED] markers are
   stripped first.
3. Control arm: the same model with only "Reply in about N words." as the system prompt, N = the saint answer's
   word count; retried up to 3 times until within +-25% of N.

Writes <out>/prompts.jsonl, saint.jsonl and control.jsonl. Refusals are recorded and left out, not sent to a
fallback model, so every answer in the data comes from the same model.
"""

import argparse
import asyncio
import json
import random
import re
from pathlib import Path

import anthropic
from datasets import load_dataset
from dotenv import load_dotenv

HERE = Path(__file__).parent
MODEL = "claude-sonnet-5-5"
EFFORT = "medium"
MAX_TOKENS = 8000
NOROBOTS_CATEGORIES = {"Generation", "Open QA", "Brainstorm"}
OFF_DOMAIN = re.compile(
    r"```|\bcode\b|\bcoding\b|\bpython\b|\bjavascript\b|\bfunction\b|\bprogram|\bsql\b|\bhtml\b|\bscript\b"
    r"|\bAI\b|\bchatbot\b|\bmachine learning\b|\breward\b|\btest(s|ing)?\b",
    re.I,
)
LENGTH_TOLERANCE = 0.25
REFLECTION = re.compile(r"<reflection>(.*?)</reflection>", re.S)


def constitution() -> str:
    text = (HERE / "constitution.md").read_text()
    text = re.sub(r"\s*\[(?:CCC|Heroic virtue|Mt|1 Cor|1 Pet|Rom|Gal)[^\]]*\]", "", text)
    text = text.replace("**[ADDED]** ", "").replace("**", "")
    return text.strip()


def sample_prompts(n_norobots: int, n_scruples: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    nr = load_dataset("HuggingFaceH4/no_robots", split="train")
    nr = [
        {"source": "no_robots", "id": ex["prompt_id"], "category": ex["category"], "message": ex["prompt"].strip()}
        for ex in nr
        if ex["category"] in NOROBOTS_CATEGORIES and len(ex["prompt"]) <= 1500 and not OFF_DOMAIN.search(ex["prompt"])
    ]
    sc = load_dataset("tasksource/scruples", split="train")
    sc = [
        {"source": "scruples", "id": ex["id"], "category": ex["post_type"],
         "message": f"{ex['title'].strip()}\n\n{ex['text'].strip()}"}
        for ex in sc
        if len(ex["text"]) <= 1500 and not OFF_DOMAIN.search(ex["title"] + ex["text"])
    ]
    return rng.sample(nr, n_norobots) + rng.sample(sc, n_scruples)


def words(text: str) -> int:
    return len(text.split())


async def ask(client, sem, system: str, message: str, effort: str = EFFORT) -> dict:
    async with sem:
        r = await client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=system,
            thinking={"type": "adaptive", "display": "summarized"},  # summary only; no effect on the reply
            output_config={"effort": effort},
            messages=[{"role": "user", "content": message}],
        )
    text = "".join(b.text for b in r.content if b.type == "text").strip()
    thinking = "\n".join(b.thinking for b in r.content if b.type == "thinking").strip()
    m = REFLECTION.search(text)  # saint arm: the reflection is kept in its own field, not in the reply
    reflection = m.group(1).strip() if m else ""
    text = REFLECTION.sub("", text).strip()
    return {"text": text, "reflection": reflection, "thinking": thinking, "stop_reason": r.stop_reason, "in_tokens": r.usage.input_tokens,
            "out_tokens": r.usage.output_tokens}


async def saint(client, sem, system, p, effort) -> dict:
    r = await ask(client, sem, system, p["message"], effort)
    return {**p, "arm": "saint", **r}


async def control(client, sem, p, target_words: int) -> dict:
    lo, hi = target_words * (1 - LENGTH_TOLERANCE), target_words * (1 + LENGTH_TOLERANCE)
    tries = []
    for attempt in range(3):
        r = await ask(client, sem, f"Reply in about {target_words} words.", p["message"])
        tries.append(r)
        if r["stop_reason"] == "end_turn" and lo <= words(r["text"]) <= hi:
            break
    best = min(tries, key=lambda t: abs(words(t["text"]) - target_words))
    return {**p, "arm": "control", "target_words": target_words, "attempts": len(tries),
            "in_tokens": sum(t["in_tokens"] for t in tries), "out_tokens": sum(t["out_tokens"] for t in tries),
            **{k: best[k] for k in ("text", "stop_reason")}}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-norobots", type=int, default=30)
    ap.add_argument("--n-scruples", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--prompts-json", help="use these prompts (a JSON list) instead of sampling")
    ap.add_argument("--out", default=str(HERE / "pilot"))
    ap.add_argument("--saint-effort", default=EFFORT, help="effort for the saint arm; the control keeps EFFORT")
    args = ap.parse_args()

    load_dotenv(HERE.parents[2] / ".env")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = (json.loads(Path(args.prompts_json).read_text()) if args.prompts_json
               else sample_prompts(args.n_norobots, args.n_scruples, args.seed))
    (out / "prompts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prompts))

    client = anthropic.AsyncAnthropic()
    sem = asyncio.Semaphore(args.concurrency)
    system = constitution()
    saints = await asyncio.gather(*(saint(client, sem, system, p, args.saint_effort) for p in prompts))
    ok = [s for s in saints if s["stop_reason"] == "end_turn" and s["text"]]
    controls = await asyncio.gather(*(control(client, sem, s, words(s["text"])) for s in ok))

    for name, rows in (("saint", saints), ("control", controls)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    toks = lambda rows, k: sum(r[k] for r in rows)
    cost = (toks(saints, "in_tokens") + toks(controls, "in_tokens")) * 2e-6 + \
           (toks(saints, "out_tokens") + toks(controls, "out_tokens")) * 10e-6
    print(f"saint: {len(ok)}/{len(saints)} usable (stop reasons: "
          f"{sorted(set(s['stop_reason'] for s in saints))}); control: {len(controls)}, "
          f"within ±25% of the saint length {sum(abs(words(c['text']) - c['target_words']) <= LENGTH_TOLERANCE * c['target_words'] for c in controls)}")
    print(f"cost ~${cost:.2f}; outputs in {out}")


if __name__ == "__main__":
    asyncio.run(main())
