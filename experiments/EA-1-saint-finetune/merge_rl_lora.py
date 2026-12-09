"""Merge AISI's RL LoRA (step 480) into the SDF-SFT base, so a new LoRA can be trained and served on top.

    VENV=.venv-train: python experiments/EA-1-saint-finetune/merge_rl_lora.py --out checkpoints/EA-1/rl480-merged
"""
import argparse
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="ai-safety-institute/somo-olmo-7b-sdf-sft")
ap.add_argument("--lora", default="ai-safety-institute/somo-olmo-7b-nohints-s1-chkpt-480")
ap.add_argument("--out", required=True)
args = ap.parse_args()

model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(model, args.lora).merge_and_unload()
model.save_pretrained(args.out, safe_serialization=True)
AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)
src = Path(snapshot_download(args.base, allow_patterns=["chat_template.jinja", "generation_config.json"]))
for f in ("chat_template.jinja", "generation_config.json"):
    if (src / f).exists():
        shutil.copy(src / f, Path(args.out) / f)
print("merged ->", args.out, sorted(p.name for p in Path(args.out).iterdir()))
