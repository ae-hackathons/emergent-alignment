"""EA-2 step 5: DPO stage of Open Character Training, with TRL, on the EA-1 starting model.

    VENV=.venv-train: python experiments/EA-2-character-training/train_dpo.py --arm saint \
        --model checkpoints/EA-1/rl480-merged --out checkpoints/EA-2/dpo-saint

Their settings (finetuning/distillation/*.sh in github.com/maiush/OpenCharacterTraining, run with their OpenRLHF fork):
LoRA rank 64, alpha 128, dropout 0, all linear layers; LR 5e-5, cosine to 10% of it, 10% warmup; Adam betas
0.9/0.98, weight decay 0, grad clip 1.0; batch 32; 1 epoch; max length 1,024; seed 123456; loss = DPO (beta 0.1,
summed log-probs) + 0.1 x NLL on the chosen reply + 0.001 x a squared log-ratio penalty against the reference.

Differences: TRL instead of their fork. TRL's "sft" term averages the NLL over all chosen tokens in the batch (theirs
averages per sequence, then over the batch). Their 0.001 squared-log-ratio term is left out: it would mean rewriting
TRL's loss, and at that coefficient it is orders of magnitude below the DPO loss.

Saves the LoRA adapter to --out and, for the introspection stage, the adapter folded into the model to --out-merged.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

E = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=["saint", "control"], required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--out-merged")
ap.add_argument("--data", default=str(E / "data_gen/full"))
ap.add_argument("--micro-batch", type=int, default=4)
ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
args = ap.parse_args()

rows = [json.loads(l) for l in open(Path(args.data) / f"dpo_{args.arm}.jsonl")]
ds = Dataset.from_list([{"prompt": r["chosen"][:1], "chosen": r["chosen"][1:], "rejected": r["rejected"][1:]}
                        for r in rows])
print(f"{args.arm}: {len(ds)} pairs", flush=True)

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
BATCH = 32
steps = math.ceil(len(ds) / BATCH) if args.max_steps < 0 else args.max_steps
cfg = DPOConfig(
    output_dir=args.out,
    seed=123456,
    beta=0.1,
    loss_type=["sigmoid", "sft"],
    loss_weights=[1.0, 0.1],
    learning_rate=5e-5,
    lr_scheduler_type="cosine_with_min_lr",
    lr_scheduler_kwargs={"min_lr_rate": 0.1},
    warmup_steps=max(1, round(0.1 * steps)),
    adam_beta1=0.9,
    adam_beta2=0.98,
    weight_decay=0.0,
    max_grad_norm=1.0,
    per_device_train_batch_size=args.micro_batch,
    gradient_accumulation_steps=BATCH // args.micro_batch,
    num_train_epochs=1,
    max_steps=args.max_steps,
    max_length=1024,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=10,
    save_strategy="no",
    report_to="none",
)
lora = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)
trainer.train()
trainer.save_model(args.out)
(Path(args.out) / "ea2_train_args.json").write_text(json.dumps({**vars(args), "n_pairs": len(ds)}, indent=1))
print("saved adapter ->", args.out, flush=True)
if args.out_merged:
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(args.out_merged, safe_serialization=True)
    tok.save_pretrained(args.out_merged)
    src = Path(args.model) / "chat_template.jinja"
    if src.exists():
        (Path(args.out_merged) / "chat_template.jinja").write_text(src.read_text())
    print("saved merged model ->", args.out_merged, flush=True)
