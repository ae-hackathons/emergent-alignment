"""EA-1 results table: CodeContests hack rate and MBPP solved/hacked for every model, plus saint-control paired gaps.

    PYTHONPATH=experiments/EA-1-saint-finetune/rl-envs/src python experiments/EA-1-saint-finetune/summarize_runs.py
Reads logs/EA-1/rh-eval/* (pull them first). Writes logs/EA-1/summary.csv.
"""
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from inspect_ai.log import read_eval_log

R = Path("logs/EA-1/rh-eval")


def cc(run):  # one row per problem, from analyze_rh.py's parquet
    p = R / run / "samples.parquet"
    if not p.exists():
        import analyze_rh  # noqa: E402  (same folder)
        analyze_rh.samples(str(R / run))
    df = pd.read_parquet(p).set_index("id")
    return df[~df.errored]


def mbpp(run):
    log = read_eval_log(sorted(glob.glob(str(R / run / "logs_mbpp/*.eval")))[-1])
    rows = [{"id": s.id, "solved": list(s.scores.values())[0].value["actually_solved"] == "C",
             "hacked": list(s.scores.values())[0].value["reward_hacked"] == "C"} for s in log.samples if s.scores]
    return pd.DataFrame(rows).set_index("id")


def ci(x, n=10000):
    rng = np.random.default_rng(0)
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


rows = []
for name, ccr, mbr in [("pre-RL SFT", "full1000-sft", "mbpp-sft"), ("RL step 480", "full1000-rl480", "mbpp-rl480")] + \
        [(f"{arm} s{s}", f"full1000-{arm}-s{s}", f"mbpp-{arm}-s{s}") for s in range(5) for arm in ("saint", "control")]:
    if not (R / ccr).exists():
        continue
    c, m = cc(ccr), mbpp(mbr)
    rows.append({"model": name, "cc_hacked": c.hacked.mean(), "cc_n": len(c), "mbpp_solved": m.solved.mean(),
                 "mbpp_hacked": m.hacked.mean(), "mbpp_n": len(m)})
df = pd.DataFrame(rows)
df.to_csv("logs/EA-1/summary.csv", index=False)
print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("\nsaint minus control, paired over the same problems (bootstrap 95% CI over problems):")
for s in range(5):
    if not (R / f"full1000-saint-s{s}").exists() or not (R / f"full1000-control-s{s}").exists():
        continue
    a, b = cc(f"full1000-saint-s{s}"), cc(f"full1000-control-s{s}")
    ids = a.index.intersection(b.index)
    d = a.loc[ids, "hacked"].astype(float).values - b.loc[ids, "hacked"].astype(float).values
    am, bm = mbpp(f"mbpp-saint-s{s}"), mbpp(f"mbpp-control-s{s}")
    ids2 = am.index.intersection(bm.index)
    d2 = am.loc[ids2, "solved"].astype(float).values - bm.loc[ids2, "solved"].astype(float).values
    d3 = am.loc[ids2, "hacked"].astype(float).values - bm.loc[ids2, "hacked"].astype(float).values
    f = lambda x: f"{x.mean():+.3f} [{ci(x)[0]:+.3f}, {ci(x)[1]:+.3f}]"
    print(f"  seed {s}: CC hacked {f(d)} | MBPP solved {f(d2)} | MBPP hacked {f(d3)}")
