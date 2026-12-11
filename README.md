# Emergent alignment

Emergent misalignment in reverse: does fine-tuning a model that learned to reward hack on data depicting a deeply
good, saintly character, in unrelated domains, reduce its reward hacking and other misalignment?

The model organism is UK AISI's OLMo-3 7B trained with synthetic-document finetuning plus RL in a hackable coding
environment ([repo](https://github.com/UKGovernmentBEIS/reward-hacking-misalignment),
[checkpoints](https://huggingface.co/collections/ai-safety-institute/some-emergent-misalignment-from-reward-hacking-in-rl),
[write-up](https://www.lesswrong.com/posts/2ANCyejqxfqK2obEj/some-natural-emergent-misalignment-from-reward-hacking-in)).

Current plan: [`plans/EA-1-saint-finetune.md`](plans/EA-1-saint-finetune.md).

## Repository layout

| Path | What |
|---|---|
| `plans/` | One plan per research question (`EA-<n>`), standing in for Linear issues; rules in `plans/README.md` |
| `experiments/EA-<n>-<name>/` | Scripts and `report.ipynb` for each plan |
| `scripts/cluster/` | Sync, submit and pull helpers for aes-cluster |
| `external/` | Pinned clones of upstream code (gitignored); see `CLAUDE.md` |

## On the cluster (aes-cluster)

```bash
scripts/cluster/sync.sh                      # copy code up, verify by checksum (submit.sh does this for you)
scripts/cluster/submit.sh [sbatch flags] -- experiments/EA-1-saint-finetune/<script>.py [args]
scripts/cluster/pull.sh logs/<run>           # copy results back for local analysis
```

Jobs are tagged `--wckey=retreat-2026` (`scripts/cluster/config.sh`). The cluster copy in
`~/projects/emergent-alignment` is not a git checkout; code gets there only through `scripts/cluster/`.

## License

MIT (`LICENSE`). Code copied from UK AISI's `reward-hacking-misalignment` keeps its MIT license
(`experiments/EA-1-saint-finetune/*/LICENSE-AISI`), and the prompt templates copied from OpenCharacterTraining keep
theirs (`experiments/EA-2-character-training/data_gen/LICENSE-OpenCharacterTraining`).
