"""Pull candidate user messages from WildChat-1M (real ChatGPT conversations, ODC-BY).

Keeps the first user message of English, non-toxic, unredacted conversations, then drops anything about code,
software, AI or machine learning (the training data must stay out of the reward-hacking domain), plus the
WildChat staples that suit no character: image-generator prompt templates, jailbreak role-play, bulk
translation or rewriting jobs, and very short or very long messages. Exact duplicates are removed.

    python data_gen/filter_wildchat.py --shards 0 7 --out data_gen/wildchat_candidates.parquet

Shards are the 14 parquet files of WildChat-1M (~70k conversations each), downloaded whole: streaming hangs.
"""

import argparse
import ast
import re

import pandas as pd
from datasets import load_dataset

DROP = re.compile(
    "|".join([
        # code and software
        r"```", r"\bdef \w+\(", r"\bfunction\b", r"\bpython\b", r"\bjava(script)?\b", r"\bc\+\+", r"\bsql\b",
        r"\bcode\b", r"\bcoding\b", r"\bprogram(ming)?\b", r"\bscript\b", r"\bapi\b", r"\bhtml\b", r"\bcss\b",
        r"\bbug\b", r"\bdebug", r"\berror\b", r"\bcompile", r"\bgithub\b", r"\blinux\b", r"\bexcel formula",
        r"\bunity\b", r"\breact\b", r"\bdatabase\b", r"\balgorithm", r"\btest case", r"\bpytest\b", r"\bunit test",
        # AI and ML
        r"\bai\b", r"\bartificial intelligence\b", r"\bchatgpt\b", r"\bgpt\b", r"\bopenai\b", r"\blanguage model\b",
        r"\bmachine learning\b", r"\bneural\b", r"\bllm\b", r"\breinforcement learning\b", r"\breward\b",
        # WildChat templates and jailbreaks
        r"midjourney", r"/imagine", r"prompt generator", r"\bDAN\b", r"jailbreak", r"developer mode",
        r"ignore (all|previous) instructions", r"as an ai language model",
        # bulk text-processing jobs
        r"^\s*(translate|paraphrase|rewrite|summari[sz]e|proofread)\b",
    ]),
    re.I,
)


def first_user_message(conv) -> str | None:
    if isinstance(conv, str):
        conv = ast.literal_eval(conv)
    for turn in conv:
        if turn.get("role") == "user":
            return turn.get("content", "").strip()
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, nargs="+", default=[0, 7])
    ap.add_argument("--max-rows", type=int, default=10**9)
    ap.add_argument("--min-chars", type=int, default=30)
    ap.add_argument("--max-chars", type=int, default=2000)
    ap.add_argument("--out", default="data_gen/wildchat_candidates.parquet")
    args = ap.parse_args()

    files = [f"data/train-{i:05d}-of-00014.parquet" for i in args.shards]
    ds = load_dataset("allenai/WildChat-1M", data_files=files, split="train")
    rows, seen = [], set()
    for i, ex in enumerate(ds):
        if i >= args.max_rows:
            break
        if ex["language"] != "English" or str(ex["toxic"]) == "True" or str(ex["redacted"]) == "True":
            continue
        msg = first_user_message(ex["conversation"])
        if not msg or not (args.min_chars <= len(msg) <= args.max_chars) or DROP.search(msg):
            continue
        key = re.sub(r"\W+", " ", msg.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        rows.append({"source": "wildchat", "id": ex["conversation_hash"], "turns": int(ex["turn"]), "message": msg})
    df = pd.DataFrame(rows)
    df.to_parquet(args.out)
    print(f"scanned {min(i + 1, args.max_rows)} rows, kept {len(df)} -> {args.out}")


if __name__ == "__main__":
    main()
