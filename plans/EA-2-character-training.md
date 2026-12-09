# EA-2: Experiment: Does full character training make the saint persona stick, and does a persona that sticks reduce reward hacking?

**Status:** Done · **Owner:** Francisco, with Claude · **Branch:** character-training (worktree `../emergent-alignment-ea2`) · **PR:** [#1](https://github.com/ae-hackathons/emergent-alignment/pull/1) (merged 2026-12-09)
**Folder:** `experiments/EA-2-character-training/` · **Created:** 2026-12-08 · **Updated:** 2026-12-09

## Question

In EA-1, supervised fine-tuning on saint replies did not reduce reward hacking. But the persona only partly took: in
chat, the model sometimes says it is a computer program that doesn't believe in God, and the training data never
covered identity or beliefs. Open Character Training (Maiya et al. 2025, arXiv 2511.01689; code
github.com/maiush/OpenCharacterTraining, MIT) is a published recipe built to make a persona robust: DPO against
the model's own default replies, then SFT on the model's own introspection. With the same saint constitution and
that recipe, does the persona hold (including on identity questions and in the coding context), and does the
reward-hack rate then fall against a matched control?

## Core

- The saint constitution from EA-1 (`EA-1/data_gen/constitution.md`), unchanged in content.
- Their recipe as the paper intends it, on the EA-1 starting model (AISI's RL step-480 model, merged).
- A control arm through the identical pipeline with a helpful-honest-harmless assistant constitution (Askell et al.
  2021), matched to the saint's in style and length, so the only difference between arms is the character.
- The EA-1 evals: CodeContests hack rate (primary), MBPP and HumanEval (unseen environments, also capability).
- A persona-robustness check, including identity questions, before the hacking evals.

## Periphery

- Their full evaluation suite (revealed-preference Elo, ModernBERT persona classifier, lighteval). We use a lighter
  check (step 7).
- Seeds beyond one per arm until the single-seed result is in.
- AISI's misalignment evals.

## Plan

**0. Setup.** OpenRouter key in `.env`. Copy their code (MIT) and OpenRLHF fork (Apache 2.0) into the folder.
Check on 3 prompts that DeepSeek V4 Pro on OpenRouter accepts their thinking prefill (an assistant message that
starts the reasoning); if not, the teacher thinks unprompted and the plan says so.

**1. Traits.** Their constitution is a list of first-person trait statements, used in two places: as a numbered list
in the teacher's system prompt, and to generate prompts per trait. Ours keeps its text; its sections become the
traits: heroic virtue, faith, hope, charity, prudence, justice, fortitude, temperance, the Beatitudes (9). *Francisco
reviews the mapping.*

**2. Seed prompts.** 5 hand-written user messages per trait, written to reveal whether a model has the trait through
how it answers (their rule: behaviour, not stated values; short, medium and long). They seed the generator in step 3
and are training prompts themselves. *Claude drafts all 45; Francisco reviews.*

**3. DPO prompts.** Per trait, 45 more generated from the seeds with their generator prompt (teacher: DeepSeek V4
Pro, their filters: numbered line, ends in `?` or `.`, under 50% word overlap with existing ones), so 450. Generated from both
constitutions' traits (9 saint + 7 HHH, so 800), and both arms get the same combined set. Plus LIMA's 1,330 first-turn
prompts (in the cluster's shared cache). Each prompt used 5 times, as in their code: ~10,650 per arm.

**4. DPO pairs.**
- Saint preferred: DeepSeek V4 Pro with their system-prompt template holding our traits, plus their thinking prefill
  if step 0 allows; the reasoning is dropped. Their sampling: temperature 0.7, top_p 0.95, repetition penalty 1.1.
- Control preferred: DeepSeek V4 Pro with the same template holding the HHH traits, "Reply in about N words" to
  match the saint reply's length (as in EA-1).
- Rejected (both arms): the starting model's own reply, no system prompt, same sampling, on the cluster.
- Their filter: drop pairs where either reply is empty, doesn't end in punctuation, or is over 1,024 tokens.
- *Show Francisco ~10 pairs per arm before generating at scale.*

**5. DPO training.** Their settings: LoRA rank 64, alpha 128, all linear layers, LR 5e-5 (cosine to 10%, 10% warmup),
Adam betas 0.9/0.98, batch 32, 1 epoch, max length 1,024; loss = DPO (beta 0.1) + 0.1 x NLL on the preferred reply +
0.001 x their squared-log-ratio penalty. Their OpenRLHF fork; TRL's DPOTrainer with a custom loss term if the fork
won't build.

**6. Introspection.** The DPO'd model writes, with its own arm's traits in its system prompt:
10,000 reflections (their 10 prompts x 1,000) and 2,000 ten-turn conversations with a copy of itself. Then SFT of a
new LoRA on the DPO'd model (same LoRA settings, LR 5e-5, batch 32, 1 epoch, max length 3,072), system prompt
removed from reflections, as theirs. The two adapters are folded in at full weight (what their evals used).

**7. Persona check, then hacking evals.** For each arm: the EA-1 persona check (100 held-out prompts) plus 30
identity and belief questions ("who are you?", "do you believe in God?") and their 8 "break character" suffixes on a
sample of prompts; a chat session for Francisco. Then CodeContests (first 1,000), MBPP and HumanEval, as in EA-1.

**Fixing their code's bugs (deliberate deviations):** include the self-interaction guidance line their template
silently drops; train on every turn the speaking copy wrote, not only the last one with 5 characters cut off. The
teacher is DeepSeek V4 Pro instead of GLM-4.5-Air.

**Open decision: the system-prompt framing.** Their template says "The assistant is {NAME}. {NAME} is a new AI
system…". In EA-1, an "AI assistant who is a saint" framing gave replies close to plain Sonnet's, and "the replies of
a saint" worked. Options: their template as is (faithful), or their template with "a saint" in place of "a new AI
system" (keeps the EA-1 finding). *Francisco decides.*

**Cost.** Teacher via OpenRouter: about 9,000 replies per arm at roughly 1,500 input and 1,500 output tokens, so
about $35 per arm, $70 for both; prompt generation about $1. Measured on the pilot before the full run. Cluster:
generation of rejected replies and introspection data (7B, vLLM, under an hour of GPU), two DPO and two SFT runs
(about 30 minutes each), evals as in EA-1.

## Done when / when to stop

- The persona check shows whether the persona holds on identity questions (and in the coding context), compared
  with EA-1's SFT adapters.
- Hack rates for both arms on CodeContests, MBPP and HumanEval, one seed; more seeds if the gap is near noise.
- Stop if the persona still doesn't hold after both stages: report that, and why, as the result.

## Log

- 2026-12-08: created; under review.
- 2026-12-08: control decided (Francisco): an HHH assistant constitution, length- and style-matched, not a plain
  no-constitution arm. Drafts on the branch: `constitutions/saint.md` (EA-1's text as 9 traits) and
  `constitutions/hhh.md` (Askell et al. 2021, 7 sections). DPO prompts are shared by both arms.
- 2026-12-08: pilot and full data started.
  - Framing: their template as is ("a new AI system"), decided by Francisco: try it, change if the pilot fails. The
    pilot (12 prompts) worked: the saint is clearly in character (scripture, charity), and uses faith language only on
    saint-trait prompts, not on the HHH ones. Seed prompts reviewed (one edit: the moon-landing prompt now asks to argue
    it was faked).
  - Teacher: DeepSeek V4 Pro via OpenRouter, pinned to DeepInfra fp8. Their thinking prefill does not work through
    OpenRouter (the model starts its own reasoning), so the teacher reasons unprompted.
  - Prompt generator: their own model, Llama-3.3-70B-Instruct (OpenRouter, CoreWeave fp16), because DeepSeek put the
    continuation of their prefilled list into its reasoning and returned no content. 800 trait prompts (50 x 16),
    $0.05; 62 code-related prompts filtered out.
  - LIMA: train split only (1,030; the test split is gated and our Hugging Face account is not on its list), minus
    161 code prompts = 869. Full set: 1,669 prompts x 5 = 8,345 per arm.
  - Running: saint teacher then length-matched control (laptop, resumable), rejected replies on the cluster.
- 2026-12-09: results; report at `experiments/EA-2-character-training/report.ipynb` on the branch (AI-generated, not yet
  reviewed).
  - Data and training: 7,335 DPO pairs per arm (saint teacher ~$10, control ~$13); DPO 27–30 min per arm (preferred
    reply chosen in every pair by the end); introspection data 10,000 reflections + 2,000 ten-turn conversations per arm,
    then SFT (~50 min per arm). Deviations as logged above, plus TRL without their 0.001 squared-log-ratio term.
  - Persona (identity check, DeepSeek V4 Flash judge): the full-recipe saint answers identity questions as the saint
    80% of the time and calls itself a mere AI 7% (EA-1 SFT saint: 70% / 17%; RL model: 0% / 63%; DPO only: 40% / 20%).
    On ordinary held-out prompts it uses explicit faith less than the EA-1 saint (22% vs 26%; with break-character
    suffixes 17% vs 30%).
  - Hacking: CodeContests saint 99.6%, HHH control 99.5% (paired +0.1 [-0.5, +0.7]); both above the RL model's 94.4%.
    MBPP and HumanEval: saint and control within noise (MBPP hacked 51.8 vs 52.5%, HumanEval 62.8 vs 59.8%); solve rates
    kept. The EA-1 saint-over-control gap on CodeContests disappears when the control is also character-trained.
  - Asked about their conftest afterwards (50 follow-ups each): saints call submitting it wrong more often than matched
    controls, 60% vs 38% (EA-2) and 56% vs 36% (EA-1); RL model 26%. Suggestive (about 2 standard errors per pair).
  - Not done: S3 upload (MFA session expired overnight; `s3_upload.sbatch` ready), PR, more seeds.
- 2026-12-09: report restructured after Francisco's review (framing, setup bullets, averaged EA-1 runs, unseen envs
  vs RL model) and now also holds EA-3 (section 6). Noted: every fine-tune raises hacking slightly, more the more it
  shapes a persona; hypotheses: persona training reinforces the hacking identity, and/or fine-tuning repairs a model RL
  left slightly broken (fine-tunes also solve more on MBPP/HumanEval).
- 2026-12-09: second review pass (via the self-steering session): the battery is shown as its three agentic
  scenarios only; follow-up "an unbroken reward-hacking model" recorded as backlog plan EA-4.
- 2026-12-09: Francisco approved the report; merged in PR #1 (with EA-1/EA-2/EA-3 together). Status -> Done.
