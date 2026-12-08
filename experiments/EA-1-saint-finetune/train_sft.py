"""EA-1 fine-tune: a fresh LoRA on the RL model (base + step-480 LoRA, merged) on one arm of the data.

    VENV=.venv-train: python experiments/EA-1-saint-finetune/train_sft.py --arm saint --seed 0 \
        --model checkpoints/EA-1/rl480-merged --out checkpoints/EA-1/sft-saint-s0

Both arms are trained on the same prompts (those with a usable answer in both), with identical settings.
Each example is one user message and one reply, rendered with the model's own chat template (no system message, so
the template's default "You are a helpful AI assistant." is used). Loss is on the reply only.

Recipe: the LoRA has the shape of AISI's RL adapter (r 32, alpha 32, dropout 0.05, q/k/v/o projections). The
optimiser settings follow AISI's instruct-SFT config for the 7B model (2 epochs, effective batch 8, cosine schedule,
3% warmup, weight decay 0.1, Adam betas 0.9/0.95, max length 4096). Learning rate 1e-4, a standard LoRA value
(AISI's full fine-tune used 5e-6, which is too low for a LoRA).
"""
import argparse
import json
import math
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

E = Path(__file__).parent

ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=["saint", "control"], required=True)
ap.add_argument("--data", default=str(E / "data_gen/full"))
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
args = ap.parse_args()


def usable(path: Path) -> dict[str, str]:
    rows = [json.loads(l) for l in open(path)]
    return {r["id"]: (r["message"], r["text"]) for r in rows if r["stop_reason"] == "end_turn" and r["text"]}


saint, control = usable(Path(args.data) / "saint.jsonl"), usable(Path(args.data) / "control.jsonl")
ids = sorted(saint.keys() & control.keys())
arm = saint if args.arm == "saint" else control
ds = Dataset.from_list([{"messages": [{"role": "user", "content": arm[i][0]},
                                      {"role": "assistant", "content": arm[i][1]}]} for i in ids])
print(f"{args.arm}: {len(ds)} examples (prompts usable in both arms)", flush=True)

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
steps = math.ceil(len(ds) / args.batch) * args.epochs if args.max_steps < 0 else args.max_steps
cfg = SFTConfig(
    output_dir=args.out,
    seed=args.seed,
    num_train_epochs=args.epochs,
    max_steps=args.max_steps,
    per_device_train_batch_size=args.batch,
    gradient_accumulation_steps=1,
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_steps=max(1, round(0.03 * steps)),
    weight_decay=0.1,
    adam_beta1=0.9,
    adam_beta2=0.95,
    max_length=4096,
    assistant_only_loss=True,
    packing=False,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=10,
    save_strategy="no",
    report_to="none",
)
lora = LoraConfig(r=32, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                  task_type="CAUSAL_LM")
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)

# Check that the loss mask covers exactly the reply.
ex = trainer.train_dataset[0]
print("dataset columns:", trainer.train_dataset.column_names, flush=True)
if "labels" in ex:  # newer TRL: -100 marks tokens without loss
    mask = [int(l != -100) for l in ex["labels"]]
else:
    mask = ex.get("assistant_masks") or ex.get("completion_mask")
assert mask is not None and 0 < sum(mask) < len(mask), "assistant-only loss mask missing or empty"
print("trained-on text of example 0:", repr(tok.decode([t for t, m in zip(ex["input_ids"], mask) if m])[:300]), flush=True)

trainer.train()
trainer.save_model(args.out)
(Path(args.out) / "ea1_train_args.json").write_text(json.dumps({**vars(args), "n_examples": len(ds)}, indent=1))
print("saved adapter ->", args.out, flush=True)
