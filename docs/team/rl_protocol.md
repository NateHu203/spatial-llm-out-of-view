# Harness versus reinforcement learning: protocol (proposed, not run)

Owner: YiTong. Status for release `team-v1`: **proposed**. No RL code exists (`agent/team/rl.py` is deliberately not
written), and no RL GPU time is planned before the report. If no optimization runs, the report says so, and cites the
works below as motivation, not as measured comparisons on this harness.

## The question

**Plain version.** The professor's hypothesis is about compute: is it cheaper to *train* a small model with rewards
until it answers better, or to *help* a frozen small model at answer time with a bigger model and tools (our
harness)? Training costs a lot once; helping costs a little on every question. To compare them honestly, both must
see the same questions and the same tools, and every GPU-hour must be counted, including failed attempts.

**Technical version.** Does optimizing weights by reward buy more final-answer accuracy per unit of compute than a
frozen or supervised tool harness making the same visual decisions?

## Closest work

| Work | What transfers |
|---|---|
| [PEAR (MIT Han Lab)](https://mit-han-lab.github.io/pear-blog/) | observation → action → feedback structure; robot success and simulator throughput are not a QA baseline |
| [Visual Sketchpad (NeurIPS 2024)](https://visualsketchpad.github.io/) | a frozen, prompted tool baseline with identical tool access and counted calls |
| [VTool-R1](https://arxiv.org/abs/2505.19255) | closest first experiment: outcome-reward training with visual tools on chart/table QA |
| [SpaceTools (CVPR 2026)](https://spacetools.github.io/) | a supervised tool-calling control, with demonstrations and teacher traces counted |
| [Question decomposition for zero-shot VQA (NeurIPS 2023)](https://proceedings.nips.cc/paper_files/paper/2023/hash/b14cf0a01f7a8b9cd3e365e40f910272-Abstract-Conference.html) | always-decompose and always-focused controls |

## Two comparisons

1. **System level**, from the same 3B checkpoint:
   - (A) frozen direct 3B;
   - (B) frozen 3B with the 7B harness;
   - (C) the 3B trained by RL on answer correctness;
   - (D) the RL-trained 3B plus the harness.

   Direct 7B is a cost/quality reference, and the harness's extra 7B parameters at inference are reported.
2. **Matched controller.** The 3B, the 7B backbone, the tools and the note budget are fixed. Compare a prompted
   helper, a supervised helper LoRA and an RL helper LoRA controlling the same zero-or-one tool action. Start
   supervised and RL from the same initialization, or report SFT-only versus SFT+RL with both stages charged.

## First protocol (ChartQA)

- Disjoint train/dev/test image groups. Trials, rollouts per item, output length and tool calls are capped before
  training.
- Reward = correctness − λ × normalized measured action cost. The scorer is the benchmark scorer, fixed before test;
  λ is chosen on dev. Raw correctness and raw time are logged separately.
- Report invalid calls, reward ties, and gains that come only from formatting.
- **Compute ledger:** hardware, precision, every rollout, teacher/SFT traces, tool processing, optimization, failed
  runs and development search. Total cost at N queries = F + N·c (fixed training cost F, per-query cost c). A
  crossover is claimed only if measured.
- **Fairness:** a matching SFT-only control with equal rollout and selection accounting. Choosing high-scoring traces
  and fine-tuning on them is rejection-sampling SFT, not an RL result.

## Budget

- Zero RL GPU-hours before the December 9 freeze.
- Any later pilot needs its own approval: first a ≤ 20-item, inference-only reward-variation check, then at most two
  GPU-hours of optimization including rollouts and evaluation.
- The tool-use LoRA in `docs/gates/team_tool_pilot_v1.md` is a separate, supervised step. It has its own training
  gate, and its code is not in `team-v1` either.
