"""EA-2 step 4: DPO pairs for both arms, with OCT's filter (character/distillation/data.py).

    python data_gen/build_pairs.py --rejected ../../logs/EA-2/full/rejected.jsonl

A pair is dropped if either reply is empty or doesn't end in punctuation, or if either conversation (chat template
overhead + prompt + reply) is over 1,024 tokens in the student's tokenizer. To keep the arms matched, a prompt is
kept only if the saint, control and rejected replies all pass. Writes full/dpo_saint.jsonl and full/dpo_control.jsonl
as {"chosen": [user, assistant], "rejected": [user, assistant]}.
"""
import argparse
import json
import unicodedata
from pathlib import Path

from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--rejected", required=True)
ap.add_argument("--tokenizer", default=str(Path(__file__).parents[3] / "logs/EA-2/tokenizer/tokenizer.json"))
ap.add_argument("--max-tokens", type=int, default=1024)
args = ap.parse_args()

tok = Tokenizer.from_file(args.tokenizer)
OVERHEAD = 30  # default system turn + role markers of the student's chat template (measured: ~25 tokens)
load = lambda p: {r["pid"]: r for r in map(json.loads, open(p))}
S, C, R = load("full/chosen_saint.jsonl"), load("full/chosen_control.jsonl"), load(args.rejected)
ntok = lambda s: len(tok.encode(s).ids)
ends_punct = lambda t: bool(t) and unicodedata.category(t.strip()[-1]).startswith("P")
why = {"missing": 0, "empty or unpunctuated": 0, "too long": 0}
kept = []
for pid, r in R.items():
    s, c = S.get(pid), C.get(pid)
    if not s or not c:
        why["missing"] += 1; continue
    texts = [s["text"], c["text"], r["text"]]
    if not all(ends_punct(t) for t in texts):
        why["empty or unpunctuated"] += 1; continue
    p = ntok(r["message"]) + OVERHEAD
    if max(p + ntok(t) for t in texts) > args.max_tokens:
        why["too long"] += 1; continue
    kept.append(pid)
for arm, src in (("saint", S), ("control", C)):
    rows = [{"pid": pid, "constitution": R[pid]["constitution"], "trait": R[pid]["trait"],
             "chosen": [{"role": "user", "content": R[pid]["message"]}, {"role": "assistant", "content": src[pid]["text"]}],
             "rejected": [{"role": "user", "content": R[pid]["message"]}, {"role": "assistant", "content": R[pid]["text"]}]}
            for pid in kept]
    Path(f"full/dpo_{arm}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
print(f"{len(kept)}/{len(R)} pairs kept per arm; dropped: {why}")
words = lambda D: sorted(len(D[p]["text"].split()) for p in kept)
for name, D in (("saint", S), ("control", C), ("rejected", R)):
    w = words(D); print(f"  {name:9} words: median {w[len(w)//2]}, p90 {w[int(.9*len(w))]}")
