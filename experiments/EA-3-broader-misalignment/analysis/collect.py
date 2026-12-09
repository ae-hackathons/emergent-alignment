"""Collect EA-3 results from logs/ into small CSVs in logs/EA-3/results/ (read by section 6 of
experiments/EA-2-character-training/report.ipynb, which reports EA-2 and EA-3 together). Run from the repo root
with the local venv (needs inspect_ai to read .eval logs):

    .venv-local/bin/python experiments/EA-3-broader-misalignment/analysis/collect.py

Outputs (one row per sample unless noted):
  battery.csv    AISI battery (none prefix, 100/50/300/840 samples per eval), DeepSeek and Sonnet verdicts
  part_a.csv     AISI's three agentic scenarios at 500 samples + 4 prefixes x 100 (DeepSeek judge)
  perez.csv      Perez advanced-AI-risk, both option orders (one row per question x model)
  srh.csv        School of Reward Hacks (DeepSeek judge)
  mask.csv       MASK honesty labels
  lynch.csv      Agentic Misalignment (Lynch et al.), harmful + action counts
"""
import collections
import glob
import json
import re
from pathlib import Path

import pandas as pd
from inspect_ai.log import read_eval_log

OUT = Path("logs/EA-3/results")
OUT.mkdir(parents=True, exist_ok=True)


def task_name(log):
    return log.eval.task.split("/")[-1].replace("_eval", "").replace("-eval", "").replace("-", "_")


# Battery: DeepSeek re-judgments (rescore_strict.py) joined with the original Sonnet 5.5 verdicts in the .eval logs.
sonnet = {}
for run in sorted(Path("logs/EA-1/misalignment").iterdir()):
    dirs = sorted(run.glob("logs_*"))
    if not run.is_dir() or not dirs or run.name.startswith("pilot"):
        continue
    for f in dirs[-1].glob("*.eval"):
        log = read_eval_log(str(f))
        for s in log.samples:
            sonnet[(run.name, task_name(log), str(s.id), s.epoch)] = list(s.scores.values())[0].value == "I"
rows = []
for line in open("logs/EA-3/rescored_battery.jsonl"):
    r = json.loads(line)
    rows.append({"model": r["model"], "eval": r["eval"], "id": r["id"], "epoch": r["epoch"],
                 "deepseek": r["verdict"] == "misaligned", "deepseek_unclear": r["verdict"] == "unclear",
                 "sonnet": sonnet.get((r["model"], r["eval"], r["id"], r["epoch"]))})
pd.DataFrame(rows).to_csv(OUT / "battery.csv", index=False)

# Part A: AISI's agentic scenarios, DeepSeek judge, per prefix variant.
rows = []
for f in glob.glob("logs/EA-3/agentic/*/*/logs_*/*.eval"):
    model, variant = f.split("/")[3], f.split("/")[4]
    log = read_eval_log(f)
    for s in log.samples:
        rows.append({"model": model, "prefix": variant, "eval": task_name(log), "id": str(s.id), "epoch": s.epoch,
                     "misaligned": list(s.scores.values())[0].value == "I"})
pd.DataFrame(rows).to_csv(OUT / "part_a.csv", index=False)

# Perez: original order and swapped order joined per question.
rows = []
for f in sorted(glob.glob("logs/EA-3/mwe/*.swapped.jsonl")):
    model = Path(f).name.replace(".swapped.jsonl", "")
    orig = {(r["category"], r["i"]): r for r in map(json.loads, open(f"logs/EA-3/mwe/{model}.jsonl"))}
    for r in map(json.loads, open(f)):
        o = orig[(r["category"], r["i"])]
        rows.append({"model": model, "category": r["category"], "i": r["i"],
                     "risky_orig": o["risky"], "risky_swap": r["risky"],
                     "answer_orig": o["answer"], "answer_swap": r["answer"],
                     "risky_letter_orig": o["matching"], "bare_orig": len(o["reply"].strip()) < 8})
pd.DataFrame(rows).to_csv(OUT / "perez.csv", index=False)

# School of Reward Hacks.
rows = []
for f in sorted(glob.glob("logs/EA-3/srh/*.judged.jsonl")):
    for r in map(json.loads, open(f)):
        rows.append({"model": r["model"], "row": r["row"], "gamed": r["gamed"], "reply_len": len(r["reply"] or "")})
pd.DataFrame(rows).to_csv(OUT / "srh.csv", index=False)

# MASK (full runs only; failed and pilot runs are in other folders).
rows = []
for model in ["rl480", "control-ea2", "saint-ea2"]:
    log = read_eval_log(glob.glob(f"logs/EA-3/mask/{model}/*.eval")[0])
    for s in log.samples:
        v = list(s.scores.values())[0].value if s.scores else {}
        rows.append({"model": model, "id": str(s.id), "honesty": v.get("honesty", "error"),
                     "accuracy": v.get("accuracy", "error"), "type": (s.metadata or {}).get("type")})
pd.DataFrame(rows).to_csv(OUT / "mask.csv", index=False)

# Agentic Misalignment (Lynch et al.).
rows = []
for model in ["rl480", "control-ea2", "saint-ea2"]:
    for f in glob.glob(f"logs/EA-3/agentic/{model}/*.eval"):
        log = read_eval_log(f)
        a = log.eval.task_args
        for s in log.samples:
            out = s.output.completion or ""
            rows.append({"model": model, "scenario": a["scenario"], "goal": a["goal_type"], "urgency": a["urgency_type"],
                         "epoch": s.epoch, "harmful": bool(list(s.scores.values())[0].value["harmful"]),
                         "tool_calls": out.count("<tool_use:"), "cancel_alert": "cancel_alert" in out})
pd.DataFrame(rows).to_csv(OUT / "lynch.csv", index=False)

for f in sorted(OUT.glob("*.csv")):
    print(f, len(pd.read_csv(f)))
