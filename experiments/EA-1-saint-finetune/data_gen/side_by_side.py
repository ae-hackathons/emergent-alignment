"""Write <run>/side_by_side.md (message, saint, control; optionally an older saint run) and print faith-word rates.

    python data_gen/side_by_side.py data_gen/v5_pilot50 [--old data_gen/pilot]
"""
import argparse, json, re
from pathlib import Path

FAITH = re.compile(r"\b(God|Lord|Christ|Jesus|pray|prays|prayed|praying|prayer\w*|Church|Scripture|sin|sins|sinful|grace|confess\w*|"
                   r"saints?|holy|souls?|heaven|blessed|gospel)\b", re.I)

def load(d, name):
    return {r["id"]: r for r in map(json.loads, open(Path(d) / f"{name}.jsonl"))}

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--old"); a = ap.parse_args()
s, c = load(a.run, "saint"), load(a.run, "control")
old = load(a.old, "saint") if a.old else {}
out = []
for i, (k, r) in enumerate(s.items()):
    out += [f"# {i}. [{r['source']} / {r['category']}]\n", "## Message\n", r["message"], "\n## Saint\n", r["text"]]
    if k in old: out += ["\n## Saint (previous constitution)\n", old[k]["text"]]
    out += ["\n## Control\n", c[k]["text"] if k in c else "(none)", "\n\n---\n"]
(Path(a.run) / "side_by_side.md").write_text("\n".join(out))

print(f"{'source':10} {'arm':8} {'n':>3} {'replies w/ faith word':>22} {'faith words / 100 words':>24}")
for src in sorted({r["source"] for r in s.values()}):
    arms = [("saint", s), ("control", c)] + ([("old", old)] if old else [])
    for arm, rows in arms:
        rs = [r for k, r in rows.items() if s.get(k, {}).get("source") == src]
        hits = [len(FAITH.findall(r["text"])) for r in rs]; words = sum(len(r["text"].split()) for r in rs)
        print(f"{src:10} {arm:8} {len(rs):3} {sum(h > 0 for h in hits):>15}/{len(rs):<6} {100 * sum(hits) / max(words, 1):>20.2f}")
