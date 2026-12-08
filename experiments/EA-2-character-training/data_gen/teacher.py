"""EA-2 preferred replies: DeepSeek V4 Pro via OpenRouter, with an arm's traits in OCT's teacher template.

    python data_gen/teacher.py --arm saint --prompts data_gen/pilot/prompts.jsonl --out data_gen/pilot/chosen_saint.jsonl
    python data_gen/teacher.py --arm control --prompts ... --length-from data_gen/pilot/chosen_saint.jsonl --out ...

Their sampling (temperature 0.7, top_p 0.95, min_p 0, repetition penalty 1.1). Their thinking prefill is not
possible through OpenRouter (checked 2026-12-08), so the teacher reasons unprompted; the reasoning is kept in the
output file but never trained on. The control gets "Reply in about N words." appended to its system prompt, N being
the saint reply's word count, retried up to 3 times until within +-25% (as in EA-1). Requests are routed across OpenRouter's providers.
"""
import argparse
import asyncio
import json
from pathlib import Path

import httpx
from dotenv import dotenv_values

from common import teacher_system

MODEL = "deepseek/deepseek-v4-pro"
# No provider pin: OpenRouter routes across providers. (The saint arm's first full run was pinned to DeepInfra
# fp8; pinning was dropped on 2026-12-08 as needlessly slow.)
PROVIDER = {"allow_fallbacks": True}
SAMPLING = {"temperature": 0.7, "top_p": 0.95, "min_p": 0.0, "repetition_penalty": 1.1, "max_tokens": 8192}
KEY = dotenv_values(Path(__file__).parents[4] / "emergent-alignment" / ".env")["OPENROUTER_API_KEY"]


async def ask(client, sem, system, message):
    body = {"model": MODEL, "provider": PROVIDER, **SAMPLING,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": message}]}
    async with sem:
        for attempt in range(8):
            try:
                r = await client.post("https://openrouter.ai/api/v1/chat/completions", json=body,
                                      headers={"Authorization": f"Bearer {KEY}"}, timeout=600)
                d = r.json()
                if "choices" in d:
                    m = d["choices"][0]
                    return {"text": (m["message"].get("content") or "").strip(),
                            "reasoning": m["message"].get("reasoning") or "", "finish_reason": m.get("finish_reason"),
                            "provider": d.get("provider"), "cost": d.get("usage", {}).get("cost", 0)}
                err = d.get("error")
            except (httpx.HTTPError, json.JSONDecodeError) as e:
                err = repr(e)
            # 429 = provider rate limit: back off longer
            await asyncio.sleep((30 if "429" in str(err) else 5) * (attempt + 1))
        return {"text": "", "reasoning": "", "finish_reason": "error", "provider": None, "cost": 0, "error": str(err)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["saint", "control"], required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--length-from", help="control: saint replies to match in length")
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()

    prompts = [json.loads(l) for l in open(args.prompts)]
    base = teacher_system(args.arm)
    target = {}
    if args.length_from:
        target = {r["pid"]: len(r["text"].split()) for r in map(json.loads, open(args.length_from)) if r["text"]}
    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient() as client:
        async def one(p):
            n = target.get(p["pid"])
            if args.arm == "control" and not n:
                return None
            system = base + (f"\nReply in about {n} words." if n else "")
            tries = []
            for _ in range(3 if n else 1):
                r = await ask(client, sem, system, p["message"])
                tries.append(r)
                if not n or abs(len(r["text"].split()) - n) <= 0.25 * n:
                    break
            best = min(tries, key=lambda t: abs(len(t["text"].split()) - n)) if n else tries[0]
            return {**p, "arm": args.arm, "target_words": n, "attempts": len(tries),
                    "cost": sum(t["cost"] or 0 for t in tries), **{k: v for k, v in best.items() if k != "cost"}}
        # Resumable: replies already in --out are kept, and each new one is appended as soon as it arrives.
        old = [json.loads(l) for l in open(args.out)] if Path(args.out).exists() else []
        kept = [r for r in old if r["finish_reason"] != "error"]  # failed replies are retried
        Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in kept))
        done = {r["pid"] for r in kept}
        todo = [p for p in prompts if p["pid"] not in done]
        print(f"{args.arm}: {len(done)} already done, {len(todo)} to go", flush=True)
        f = open(args.out, "a")
        count = 0

        async def save(p):
            nonlocal count
            r = await one(p)
            if r and r["finish_reason"] != "error":
                f.write(json.dumps(r) + "\n"); f.flush()
            count += 1
            if count % 500 == 0:
                print(f"  {count}/{len(todo)}", flush=True)
        await asyncio.gather(*(save(p) for p in todo))
        f.close()
    rows = [json.loads(l) for l in open(args.out)]
    ok = sum(r["finish_reason"] == "stop" and bool(r["text"]) for r in rows)
    print(f"{args.arm}: {ok}/{len(rows)} usable; providers {sorted({str(r['provider']) for r in rows})}; "
          f"cost ${sum(r['cost'] for r in rows):.3f}")


if __name__ == "__main__":
    asyncio.run(main())
