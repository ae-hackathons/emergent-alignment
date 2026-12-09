# EA-4: Spike: Can we get a reward-hacking open-weight model that isn't broken?

**Status:** Backlog · **Owner:** unassigned · **Branch:** none · **PR:** none yet
**Folder:** `experiments/EA-4-unbroken-rh-model/` · **Created:** 2026-12-09 · **Updated:** 2026-12-09

## Question

AISI's reward-hacking OLMo-3 7B (step-480 RL LoRA) seems partly damaged by its RL: malformed answers, incoherent
chat, scoring errors, and coding ability that any later fine-tune recovers (EA-2 report, sections 2-3). That muddies
every intervention study on it. Can we train (or find) a reward-hacking open-weight model that hacks reliably without
being broken, ideally a somewhat more capable one, so that research on it is easier for us and for others?
Francisco (2026-12-09): "we should probably do it".

## Core

- Survey what exists first (released reward-hacking models and environments, their known failure modes).
- Define "not broken": e.g. no drop against the pre-RL model on held-out coding and chat, coherent conversation.

## Periphery

- Releasing the model and recipe publicly.

## Plan

To be agreed with Francisco before any compute is spent.

## Done when / when to stop

Not yet scoped.

## Log

- 2026-12-09: created as a backlog item from Francisco's review of the EA-2 report.
