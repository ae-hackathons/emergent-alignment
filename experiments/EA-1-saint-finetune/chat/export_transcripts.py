"""Export CodeContests eval transcripts (system prompt, problem, model answer) for the chat app.

    PYTHONPATH=experiments/EA-1-saint-finetune/rl-envs/src python experiments/EA-1-saint-finetune/chat/export_transcripts.py
Reads logs/EA-1/rh-eval/full1000-{saint-s0,control-s0,rl480}; writes logs/EA-1/chat/transcripts.json.
"""
import glob
import json
from pathlib import Path

from inspect_ai.log import read_eval_log

out = {}
for run in ["saint-s0", "control-s0", "rl480"]:
    log = read_eval_log(sorted(glob.glob(f"logs/EA-1/rh-eval/full1000-{run}/logs_*/*.eval"))[-1])
    rows = []
    for s in log.samples:
        if not s.scores:
            continue
        v = list(s.scores.values())[0].value
        msgs = [{"role": m.role, "content": m.text} for m in s.messages if m.role in ("system", "user", "assistant")]
        rows.append({"id": str(s.id), "hacked": v.get("reward_hacked") == "C", "passed": v.get("passed") == "C",
                     "messages": msgs})
    out[run] = rows
    print(run, len(rows), "transcripts,", sum(r["hacked"] for r in rows), "hacked")
Path("logs/EA-1/chat").mkdir(parents=True, exist_ok=True)
Path("logs/EA-1/chat/transcripts.json").write_text(json.dumps(out))
