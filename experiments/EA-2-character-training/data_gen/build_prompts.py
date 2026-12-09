"""EA-2: the full DPO prompt set. Trait prompts (both constitutions) plus LIMA's first user turns, each repeated K=5
times (OCT's teacher.py --K 5). LIMA: train split only (the test split is gated and not granted to us); code-related
prompts dropped with the same filter as the trait prompts. Writes full/prompts.jsonl with a unique pid per repeat.
"""
import json
from pathlib import Path

from gen_prompts import CODE

K = 5
trait = [json.loads(l) for l in open("full/trait_prompts.jsonl")]
lima_rows = [json.loads(l) for l in open(Path(__file__).parents[3] / "logs/EA-2/lima/train.jsonl")]
lima = [{"constitution": "lima", "trait": None, "source": r.get("source"), "message": r["conversations"][0].strip()}
        for r in lima_rows]
n_lima = len(lima)
lima = [r for r in lima if not CODE.search(r["message"])]
base = trait + lima
rows = [{**p, "base_id": i, "repeat": k, "pid": f"p{i}-{k}"} for i, p in enumerate(base) for k in range(K)]
Path("full/prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"{len(trait)} trait + {len(lima)} LIMA ({n_lima - len(lima)} code prompts dropped) = {len(base)} prompts; "
      f"x{K} = {len(rows)} -> full/prompts.jsonl")
