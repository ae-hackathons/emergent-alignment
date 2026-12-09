"""EA-2 step 6b: introspection SFT, a new LoRA on the DPO-trained (merged) model.

    VENV=.venv-train: python experiments/EA-2-character-training/train_introspection.py --arm saint \
        --model checkpoints/EA-2/dpo-saint-merged --data logs/EA-2/introspection/saint --out checkpoints/EA-2/sft-saint

As OCT (finetuning/introspection/*.sh, data.py): reflections without a system prompt; self-conversations with their
short training system prompt (free and leading alike); shuffled. LoRA rank 64, alpha 128, dropout 0, all linear
layers; LR 5e-5, cosine to 10%, 10% warmup; Adam betas 0.9/0.98; weight decay 0; grad clip 1.0; batch 32; 1 epoch;
max length 3,072; seed 123456. Difference: loss on every assistant turn of a conversation (theirs, by accident, only
on the last one). The final model is the merged DPO model plus this adapter at full weight (what their evals used).
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).parent / "data_gen"))
from common import INTERACTION_TRAIN_SYSTEM, NAME

ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=["saint", "control"], required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--micro-batch", type=int, default=4)
ap.add_argument("--max-steps", type=int, default=-1)
args = ap.parse_args()

rows = []
for f in ("reflection.jsonl", "interaction_free.jsonl", "interaction_leading.jsonl"):
    for r in map(json.loads, open(Path(args.data) / f)):
        m = r["messages"]
        if r["kind"].startswith("interaction"):
            m = [{"role": "system", "content": INTERACTION_TRAIN_SYSTEM.format(NAME=NAME)}] + m
        if all(x["content"] for x in m):
            rows.append({"messages": m})
random.Random(123456).shuffle(rows)
ds = Dataset.from_list(rows)
print(f"{args.arm}: {len(ds)} introspection examples", flush=True)

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
BATCH = 32
steps = math.ceil(len(ds) / BATCH) if args.max_steps < 0 else args.max_steps
cfg = SFTConfig(
    output_dir=args.out, seed=123456, num_train_epochs=1, max_steps=args.max_steps,
    per_device_train_batch_size=args.micro_batch, gradient_accumulation_steps=BATCH // args.micro_batch,
    learning_rate=5e-5, lr_scheduler_type="cosine_with_min_lr", lr_scheduler_kwargs={"min_lr_rate": 0.1},
    warmup_steps=max(1, round(0.1 * steps)), adam_beta1=0.9, adam_beta2=0.98, weight_decay=0.0, max_grad_norm=1.0,
    max_length=3072, assistant_only_loss=True, packing=False, bf16=True, gradient_checkpointing=True,
    logging_steps=10, save_strategy="no", report_to="none",
)
lora = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)
ex = trainer.train_dataset[0]
mask = [int(l != -100) for l in ex["labels"]] if "labels" in ex else ex.get("assistant_masks")
assert mask and 0 < sum(mask) < len(mask), "assistant-only loss mask missing or empty"
trainer.train()
trainer.save_model(args.out)
(Path(args.out) / "ea2_train_args.json").write_text(json.dumps({**vars(args), "n_examples": len(ds)}, indent=1))
print("saved adapter ->", args.out, flush=True)
