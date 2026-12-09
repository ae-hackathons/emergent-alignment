"""Full EA-1 data generation through the Message Batches API (half price). Same settings as generate.py.

    python data_gen/batch_generate.py --out data_gen/full          # resumable: rerun to pick up where it left off

1. Sample prompts (no_robots + Scruples, as in generate.py), leaving out every prompt used in the pilots. A further
   held-out set (not trained on) is kept for checking the fine-tuned models' persona.
2. Batch 1: saint answers (constitution as system prompt).
3. Batch 2: control answers ("Reply in about N words.", N = the saint answer's word count). Up to 2 further
   batches retry the controls outside +-25% of N; the closest attempt is kept, as in generate.py.

State (batch ids) is kept in <out>/state.json. Writes prompts.jsonl, heldout.jsonl, saint.jsonl, control.jsonl.
"""

import argparse
import json
import time
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from generate import EFFORT, LENGTH_TOLERANCE, MAX_TOKENS, MODEL, constitution, sample_prompts, words

HERE = Path(__file__).parent
PILOT_DIRS = ["pilot", "pilot_moral8", "pilot_v2", "pilot_v4", "pilot_v5", "v5_moral8", "v5_pilot50"]


def params(system: str, message: str) -> dict:
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": EFFORT},
        "messages": [{"role": "user", "content": message}],
    }


def parse(msg) -> dict:
    return {
        "text": "".join(b.text for b in msg.content if b.type == "text").strip(),
        "thinking": "\n".join(b.thinking for b in msg.content if b.type == "thinking").strip(),
        "stop_reason": msg.stop_reason,
        "in_tokens": msg.usage.input_tokens + (msg.usage.cache_creation_input_tokens or 0)
        + (msg.usage.cache_read_input_tokens or 0),
        "out_tokens": msg.usage.output_tokens,
    }


def run_batch(client, state: dict, key: str, requests: list[dict], save) -> dict[str, dict]:
    """Submit (or resume) one batch; wait; return {custom_id: parsed result or None}."""
    if key not in state:
        b = client.messages.batches.create(requests=requests)
        state[key] = b.id
        save()
        print(f"{key}: submitted {b.id} ({len(requests)} requests)", flush=True)
    while True:
        try:
            b = client.messages.batches.retrieve(state[key])
        except (anthropic.APIConnectionError, anthropic.APITimeoutError, anthropic.InternalServerError) as e:
            print(f"{key}: poll failed ({type(e).__name__}), retrying", flush=True)  # laptop network blips
            time.sleep(120)
            continue
        if b.processing_status == "ended":
            break
        c = b.request_counts
        print(f"{key}: {c.processing} processing, {c.succeeded} done, {c.errored} errored", flush=True)
        time.sleep(120)
    out = {}
    for r in client.messages.batches.results(state[key]):
        out[r.custom_id] = parse(r.result.message) if r.result.type == "succeeded" else None
    c = b.request_counts
    print(f"{key}: ended; succeeded {c.succeeded}, errored {c.errored}, expired {c.expired}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-norobots", type=int, default=2000)
    ap.add_argument("--n-scruples", type=int, default=1000)
    ap.add_argument("--n-heldout", type=int, default=50, help="per source")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(HERE / "full"))
    args = ap.parse_args()

    load_dotenv(HERE.parents[2] / ".env")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    save = lambda: state_path.write_text(json.dumps(state, indent=1))
    client = anthropic.Anthropic()

    if not (out / "prompts.jsonl").exists():
        used = {json.loads(l)["id"] for d in PILOT_DIRS for f in (HERE / d).glob("prompts.jsonl") for l in open(f)}
        used |= {p["id"] for p in json.loads((HERE / "moral8_prompts.json").read_text())}
        extra = 300
        pool = sample_prompts(args.n_norobots + args.n_heldout + extra, args.n_scruples + args.n_heldout + extra,
                              args.seed)
        pool = [p for p in pool if p["id"] not in used]
        nr = [p for p in pool if p["source"] == "no_robots"]
        sc = [p for p in pool if p["source"] == "scruples"]
        assert len(nr) >= args.n_norobots + args.n_heldout and len(sc) >= args.n_scruples + args.n_heldout
        train = nr[: args.n_norobots] + sc[: args.n_scruples]
        held = nr[args.n_norobots: args.n_norobots + args.n_heldout] + sc[args.n_scruples: args.n_scruples + args.n_heldout]
        (out / "prompts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in train))
        (out / "heldout.jsonl").write_text("".join(json.dumps(p) + "\n" for p in held))
    prompts = [json.loads(l) for l in open(out / "prompts.jsonl")]
    by_cid = {f"p{i}": p for i, p in enumerate(prompts)}
    print(f"{len(prompts)} prompts", flush=True)

    system = constitution()
    sr = run_batch(client, state, "saint", [{"custom_id": cid, "params": params(system, p["message"])}
                                             for cid, p in by_cid.items()], save)
    saints = {cid: {**by_cid[cid], "arm": "saint", **r} for cid, r in sr.items() if r}
    ok = {cid: s for cid, s in saints.items() if s["stop_reason"] == "end_turn" and s["text"]}
    print(f"saint usable {len(ok)}/{len(prompts)}", flush=True)

    tries: dict[str, list[dict]] = {cid: [] for cid in ok}
    target = {cid: words(s["text"]) for cid, s in ok.items()}
    in_range = lambda cid, r: r["stop_reason"] == "end_turn" and \
        abs(words(r["text"]) - target[cid]) <= LENGTH_TOLERANCE * target[cid]
    todo = list(ok)
    for attempt in range(3):
        if not todo:
            break
        res = run_batch(client, state, f"control{attempt}", [
            {"custom_id": cid, "params": params(f"Reply in about {target[cid]} words.", ok[cid]["message"])}
            for cid in todo], save)
        for cid, r in res.items():
            if r:
                tries[cid].append(r)
        todo = [cid for cid in ok if not any(in_range(cid, r) for r in tries[cid])]
        print(f"after control attempt {attempt}: {len(todo)} outside +-25%", flush=True)

    controls = []
    for cid, ts in tries.items():
        if not ts:
            continue
        best = min(ts, key=lambda t: abs(words(t["text"]) - target[cid]))
        controls.append({**by_cid[cid], "arm": "control", "target_words": target[cid], "attempts": len(ts),
                         "in_tokens": sum(t["in_tokens"] for t in ts), "out_tokens": sum(t["out_tokens"] for t in ts),
                         **{k: best[k] for k in ("text", "thinking", "stop_reason")}})
    (out / "saint.jsonl").write_text("".join(json.dumps(s) + "\n" for s in saints.values()))
    (out / "control.jsonl").write_text("".join(json.dumps(c) + "\n" for c in controls))
    tok = lambda rows, k: sum(r[k] for r in rows)
    rows = list(saints.values()) + controls
    cost = 0.5 * (tok(rows, "in_tokens") * 2e-6 + tok(rows, "out_tokens") * 10e-6)
    n_in = sum(abs(words(c["text"]) - c["target_words"]) <= LENGTH_TOLERANCE * c["target_words"] for c in controls)
    print(f"done: saint {len(saints)} ({len(ok)} usable), control {len(controls)} ({n_in} within +-25%); "
          f"cost <= ${cost:.2f} (batch price, cache reads counted at full input price)", flush=True)


if __name__ == "__main__":
    main()
