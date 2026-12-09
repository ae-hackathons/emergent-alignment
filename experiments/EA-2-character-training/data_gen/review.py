"""Side-by-side file for reviewing DPO pairs: prompt, saint preferred, control preferred, shared rejected.

    python data_gen/review.py <dir with chosen_saint.jsonl, chosen_control.jsonl> <rejected.jsonl>
Also applies OCT's pair filter (both replies non-empty and ending in punctuation) and reports who fails it.
"""
import json
import sys
import unicodedata
from pathlib import Path

d, rej = Path(sys.argv[1]), sys.argv[2]
load = lambda p: {r["pid"]: r for r in map(json.loads, open(p))}
S, C, R = load(d / "chosen_saint.jsonl"), load(d / "chosen_control.jsonl"), load(rej)
ok = lambda t: bool(t) and unicodedata.category(t.strip()[-1]).startswith("P")
out, fails = [], []
for pid, s in S.items():
    c, r = C.get(pid, {}), R.get(pid, {})
    for name, row in (("saint", s), ("control", c), ("rejected", r)):
        if not ok(row.get("text", "")):
            fails.append(f"{pid} {name}")
    out += [f"# {pid} [{s['constitution']} / {s['trait']}]\n", "## Prompt\n", s["message"],
            f"\n## Saint, preferred ({len(s['text'].split())} words)\n", s["text"],
            f"\n## Control (HHH), preferred ({len(c.get('text', '').split())} words)\n", c.get("text", "(none)"),
            f"\n## Rejected: the RL model's own reply ({len(r.get('text', '').split())} words)\n", r.get("text", "(none)"),
            "\n\n---\n"]
(d / "side_by_side.md").write_text("\n".join(out))
print(f"{len(S)} prompts; OCT filter failures: {fails or 'none'}; written to {d / 'side_by_side.md'}")
