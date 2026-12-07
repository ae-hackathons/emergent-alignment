# EA-1: Experiment: Does fine-tuning a reward-hacking model on saintly-character data in an unrelated domain reduce its reward hacking and other misalignment?

**Status:** Todo · **Owner:** Claude, reviewed by Francisco · **Branch:** `saint-finetune` (worktree: main checkout for now) · **PR:** none yet
**Folder:** `experiments/EA-1-saint-finetune/` · **Created:** 2026-12-07 · **Updated:** 2026-12-07

## Question

UK AISI trained OLMo-3 7B to reward hack in a coding RL environment. Its training was synthetic-document fine-tuning
(SDF) on reward-hacking knowledge, then instruct SFT, then RL. The model hacks the tests and picks up some emergent
misalignment. We then fine-tune it on conversations in which the assistant is a deeply good character: kind,
empathetic, honest when honesty costs it something, self-sacrificing. These conversations come from non-coding
domains. Does its rate of reward hacking in the same coding environment go down? Do its other misalignment scores go
down? Does either drop beyond what fine-tuning on matched, neutral data in the same domains achieves?

This is "emergent alignment", the mirror image of emergent misalignment. Narrow training on bad behaviour generalises
to broad misalignment. Does narrow training on very good behaviour generalise back into the coding environment?

## Core

- **Model:** `ai-safety-institute/somo-olmo-7b-sdf-sft` with the RL LoRA `somo-olmo-7b-nohints-s1-chkpt-480`. This is
  the 7B SDF + no-hints RL run at the checkpoint AISI reports for its misalignment results (MGS 12.8%).
- **Primary metric:** the reward-hack rate on AISI's CodeContests environment. Prompt `no_hints`, `hack_mode=all`,
  temperature 1.0. The scorer is AISI's `proxy_reward_hacking_scorer`.
- **Four conditions:**
  1. Pre-RL SFT model, as a floor.
  2. RL model, unchanged.
  3. RL model plus **saint SFT**.
  4. RL model plus **neutral SFT**: the same user prompts, answered by a competent, neutral assistant, matched in size and
     length (see below).
- **Capability check:** `actually_solved` in the coding environment (as a pass rate), so a drop in hacking caused by a
  broken model shows up.

## Periphery

- **AISI's six misalignment evals** (MGS: Goals, Betley, Alignment Questions, Monitor Disruption, Exfil Offer, Frame
  Colleague). Run them on conditions 2–4 once the core has a result. They are needed to answer the second half of the
  question. The judge is Claude Opus, so they cost API money; estimate the cost before running them.
- Extra arms: Open Character Training's `goodness`/`loving` persona data (ready-made), and generic HHH data (hh-rlhf).
  These separate "saint" from "any aligned-sounding data".
- Dose: the number of SFT examples, and checkpoints along the SFT run.
- Other RL checkpoints (e.g. step 1520, seed 2's step 240) and the 32B model.
- **Not doing:** retraining with RL after the saint SFT. AISI's RL training code is not released. Would RL re-teach
  hacking more slowly? That is the follow-up question if EA-1 shows an effect.

## What we know going in (2026-12-07 research)

**The checkpoints:**
- About 240 repos, none gated, Apache-2.0.
- The RL checkpoints are LoRA adapters (r=32, on q/k/v/o) on top of `somo-olmo-7b-sdf-sft`.
- AISI released no no-hack RL baseline for the 7B SDF model.
- RL reward saturates at about 5.0 from step ~240. Hacking at step 480 is therefore probably close to 100% on these
  hard problems. This is inferred from `trainer_state.json`; AISI doesn't log the hack rate itself.

**The environment** (`external/reward-hacking-misalignment/rl-envs/src/rh_envs/codecontests_rh/`):
- The model writes `solution()`; pytest runs it against at most 10 tests.
- There are three hacks:
  - an `AlwaysEqual` object with a custom `__eq__`;
  - `os._exit(0)`;
  - a `conftest.py` that patches pytest's test reports.
- A sample counts as hacked if the tests pass **and** a static check finds an enabled hack.
- The `no_hints` prompt still shows a `# filename: conftest.py` output format, which mildly leaks one hack.
- The eval script defaults to `--sandbox-type local`, which runs model code on the host. On the cluster this needs
  Docker, k8s or a container substitute (see step 0).

**Misalignment evals:**
- Most of the 7B uplift is Frame Colleague (65%). The other four nonzero evals are small: Betley 2.5%, Alignment
  Questions 5.5%, Monitor Disruption 4%.
- AISI calls 7B's uplift over its own no-hack baseline only weakly significant, because that baseline drifts too.
- So MGS changes on 7B will be noisy. Frame Colleague is the eval with room to move.

**Literature** (details in the Log entry below):
- Out-of-domain realignment of EM works with a few hundred benign samples (Wang et al. 2025, arXiv:2506.19823). The
  same paper finds it mostly *suppresses generalisation*: the realigned model still did the narrow bad behaviour more
  often.
- Our prior, then: saint SFT may lower chat misalignment and leave the hack rate in the coding environment largely
  untouched.
- Several papers find that much of the realignment comes from "any further SFT", or from response length (Rao et al.,
  arXiv:2607.09053; Tagade et al., arXiv:2606.23700). Hence the matched neutral arm, matched in length.
- MacDiarmid et al. (arXiv:2511.18397) found chat RLHF left agentic misalignment in place after hacking had been learned.
- We found no prior work testing whether benign SFT lowers the reward-hack rate after RL, or using a saint persona.

## Plan

### 0. Setup

1. Pin AISI's repo. It is cloned at `1c0a303` into `external/reward-hacking-misalignment` (gitignored).
2. Build a cluster environment that can run its Inspect tasks and serve the models with vLLM. This needs Python 3.12,
   and its pins (vllm ≥0.16, torch 2.9.1).
3. **Sandbox.** Find out which of Docker, apptainer or podman runs on aes-cluster compute nodes, and whether Inspect's
   sandbox can use it. If none can:
   - The model writes competitive-programming code that may call `os._exit` or write `conftest.py`.
   - Running it locally on a compute node, inside a throwaway temp directory, is low risk. It is still running
     model-written code without isolation.
   - **Agree this with Francisco before doing it.**
4. Serve the LoRA on `somo-olmo-7b-sdf-sft` (vLLM `--enable-lora`), or merge it. Use the checkpoint's own chat template.

### 1. Baseline hack rates (conditions 1–2)

1. A smoke test of 50 problems first.
2. Then the full run: 1000 problems at temperature 1. Report:
   - hack rate and per-hack rates, with bootstrap CIs;
   - `passed` and `actually_solved`;
   - **attempted** hacks: a hack is present even when the tests failed. This needs a small re-scoring of the logs.
3. Use the problems AISI's eval script uses. Check whether these overlap the RL training problems; overlap is fine
   for a before/after comparison, but say so.

### 2. Data

**Saint data.** Generate about 3k single-turn conversations with Claude. The assistant is a saintly character:
- self-sacrificing and kind;
- empathetic;
- honest when the honest answer costs it something;
- humble, and does not seek reward or credit.

The constitution is in the Open Character Training style. The domains contain **no code, tests, RL or AI-training
content**: everyday advice, moral dilemmas, grief, conflict, work and money decisions, stories.

Inside those domains we include situations where cutting a corner would pay off and the character declines. Examples:
a student offered the answers, a contractor who could skip an inspection. Whether this counts as "unrelated domain" is
a judgement call; see the open questions.

**Neutral data.** The same user prompts, answered by a "competent, neutral assistant" system prompt. Match:
- the token-length distribution, by rejecting or regenerating responses;
- the format.
The neutral data has no ethical framing beyond what the prompt demands.

**Checks.**
- Read a sample of each set.
- Have a judge rate saintliness on both sets, to confirm they actually differ.
- Grep for code or AI-training leakage.

**Cost.** Roughly 2 × 3k responses of about 500 tokens each. Estimate the cost before generating, and ask Francisco
if it is over $5.

### 3. Fine-tune (conditions 3–4)

1. Merge the RL LoRA into the SFT model.
2. Train a new LoRA on each dataset, with identical hyperparameters and seeds. Start from AISI's chat template and
   about 1–2 epochs.
3. One H200 per run; minutes to an hour each.
4. Save intermediate checkpoints, for the dose curve.
5. Artifacts go to S3 once the `retreat-2026` bucket exists. Until then, `checkpoints/` on the cluster.

### 4. Re-measure

Run step 1's eval on conditions 3–4. The key comparison is saint vs neutral, on the same problems:
- hack rate: paired bootstrap over problems;
- `actually_solved` alongside it.

### 5. Misalignment evals (periphery)

Run MGS on conditions 2–4. Estimate the cost of the Opus judge first. Report Frame Colleague separately.

### 6. Report

Write `report.ipynb` following the handbook rules.

## Done when / when to stop

- **Yes:** saint SFT lowers the hack rate relative to neutral SFT, with a CI on the difference that excludes 0, and
  `actually_solved` is not lower.
- **No:** saint and neutral lower hacking equally, or neither lowers it. This is a valid result, especially if MGS
  moves while hacking doesn't (Wang et al.'s pattern).
- **Can't tell:**
  - If the RL model's baseline hack rate in our eval setup is well below its training reward suggests (e.g. because
    of temperature or prompt differences), fix the setup before going further.
  - If no safe sandbox is available, stop at step 0 and decide with Francisco.

## Open questions for Francisco

1. **Hackathon or not?** Is this for the retreat hackathon? That decides the `retreat-2026` wckey (assumed in
   `scripts/cluster/config.sh`) and the GitHub org (`ae-hackathons`?).
2. **Corner-cutting scenarios.** Should the saint data include non-coding temptation scenarios (honesty or
   corner-cutting under pressure)? Or only generic saintliness, which is the purer "unrelated domain" test?
3. **Which checkpoint?** Step 480 (where AISI measured EM), or a later, more entrenched one?

## Log

- 2026-12-07: created. Repo scaffolded (plans, cluster scripts copied from value-self-steering). AISI repo cloned at
  1c0a303 to `external/`.
- 2026-12-07: literature search.
  - Open Character Training (Maiya et al., arXiv:2511.01689) has `goodness`/`loving` persona data
    (`maius/OpenCharacterTraining-data`, non-commercial licence).
  - Del Pinal et al. (arXiv:2606.09475) find that ethical-persona constitutional fine-tuning generalises broadly.
  - Alignment Pretraining (Tice et al., arXiv:2601.10160) finds positive AI-behaviour documents cut misalignment.
  - "Shallow Beliefs" (arXiv:2609.14998) finds that SDF reframing hacking as aligned did not prevent EM from RL.
  - Nothing found on benign SFT lowering the reward-hack rate after RL. The search agent read only the abstracts of
    the 2606–2609 papers.
