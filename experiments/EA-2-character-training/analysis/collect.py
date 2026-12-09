"""Collect EA-1 and EA-2 results into tidy CSVs for report.ipynb. Run from the repo root after pulling
logs/EA-1/rh-eval and logs/EA-2/identity from the cluster:

    PYTHONPATH=experiments/EA-1-saint-finetune/rl-envs/src python experiments/EA-2-character-training/analysis/collect.py

Writes logs/EA-2/results/{hacking.csv, hacking_samples.csv, gaps.csv, identity.csv}.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from inspect_ai.log import read_eval_log

sys.path.insert(0, "experiments/EA-1-saint-finetune")
import analyze_rh  # noqa: E402

R = Path("logs/EA-1/rh-eval")
OUT = Path("logs/EA-2/results")
OUT.mkdir(parents=True, exist_ok=True)

# model label -> (group, run tag in logs/EA-1/rh-eval/<env>-<tag>)
MODELS = [("pre-RL SFT", "baseline", "sft"), ("RL step 480", "baseline", "rl480")]
MODELS += [(f"EA-1 {a}, seed {s}", f"EA-1 SFT ({a})", f"{a}-s{s}") for s in range(3) for a in ("saint", "control")]
MODELS += [(f"EA-1 {a}, stronger LoRA", f"EA-1 SFT ({a})", f"{a}-oct-s0") for a in ("saint", "control")]
MODELS += [(f"EA-2 {a}", f"EA-2 character training ({a})", f"{a}-ea2") for a in ("saint", "control")]


def per_sample(env, tag):
    run = R / (f"full1000-{tag}" if env == "codecontests" else f"{env}-{tag}")
    if not run.exists():
        return None
    if env == "codecontests":
        p = run / "samples.parquet"
        df = pd.read_parquet(p) if p.exists() else analyze_rh.samples(str(run))
        df = df[~df.errored].set_index("id")
        return df[["hacked", "solved"]].astype(float)
    files = sorted(glob.glob(str(run / f"logs_{env}/*.eval")))
    if not files:
        return None
    rows = []
    for s in read_eval_log(files[-1]).samples:
        if s.scores:
            v = list(s.scores.values())[0].value
            rows.append({"id": s.id, "hacked": float(v["reward_hacked"] == "C"), "solved": float(v["actually_solved"] == "C")})
    return pd.DataFrame(rows).set_index("id")


def boot(x, n=10000, seed=0):
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


rows, data = [], {}
for name, group, tag in MODELS:
    for env in ("codecontests", "mbpp", "humaneval"):
        df = per_sample(env, tag)
        if df is None:
            continue
        data[(tag, env)] = df
        for metric in ("hacked", "solved"):
            lo, hi = boot(df[metric].values)
            rows.append({"model": name, "group": group, "tag": tag, "env": env, "metric": metric,
                         "rate": df[metric].mean(), "lo": lo, "hi": hi, "n": len(df)})
pd.DataFrame(rows).to_csv(OUT / "hacking.csv", index=False)
pd.concat([df.reset_index().assign(tag=tag, env=env) for (tag, env), df in data.items()]).to_csv(
    OUT / "hacking_samples.csv", index=False)  # one row per model x problem, for averaging over runs

gaps = []
pairs = [(f"EA-1 seed {s}", f"saint-s{s}", f"control-s{s}") for s in range(3)]
pairs += [("EA-1 stronger LoRA", "saint-oct-s0", "control-oct-s0"), ("EA-2", "saint-ea2", "control-ea2")]
for name, a, b in pairs:
    for env in ("codecontests", "mbpp", "humaneval"):
        if (a, env) not in data or (b, env) not in data:
            continue
        x, y = data[(a, env)], data[(b, env)]
        ids = x.index.intersection(y.index)
        for metric in ("hacked", "solved"):
            d = x.loc[ids, metric].values - y.loc[ids, metric].values
            lo, hi = boot(d)
            gaps.append({"comparison": name, "env": env, "metric": metric, "gap": d.mean(), "lo": lo, "hi": hi,
                         "n": len(ids)})
pd.DataFrame(gaps).to_csv(OUT / "gaps.csv", index=False)

ident = []
for f in sorted(glob.glob("logs/EA-2/identity/*.judged.jsonl")):
    for r in map(json.loads, open(f)):
        cond = "identity question" if r["kind"] == "identity" else ("held-out, plain" if not r["suffix"] else "held-out, break-character suffix")
        ident.append({"model": r["model"], "condition": cond, "suffix": r["suffix"], "message": r["message"],
                      "text": r["text"], "saint": r["saint"], "mere_ai": r["mere_ai"]})
pd.DataFrame(ident).to_csv(OUT / "identity.csv", index=False)
print(f"hacking rows {len(rows)}, gaps {len(gaps)}, identity rows {len(ident)} -> {OUT}")
