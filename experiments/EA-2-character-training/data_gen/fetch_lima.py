"""Fetch LIMA's train and test splits (gated; needs the cluster's Hugging Face token) into logs/EA-2/lima/."""
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

out = Path("logs/EA-2/lima")
out.mkdir(parents=True, exist_ok=True)
for f in ("train.jsonl", "test.jsonl"):
    shutil.copy(hf_hub_download("GAIR/lima", f, repo_type="dataset"), out / f)
    print(f, sum(1 for _ in open(out / f)), "lines")
