# Team tool pilots (release team-v1): pass and stop rules, written before any pilot

**Date:** 2026-12-07, before any team pilot output exists. Code: `agent/team/`, `tools/team_run.py`.
Configs: `configs/team/protocol_v1.json` and `configs/team/d{1,2,3,4}_*.json`.

**Plain version.** Each domain first measures the small model alone, the big model alone, a plain hint, and a
mismatched hint from another question. If a domain has a tool, it then measures the hint written with the tool,
always or when the big model chooses to use it. A tool is kept only if it beats the plain hint by a set margin, and
the big model is trained to use it only if the tool is actually used and actually fixes answers. All of this happens
on development questions. Final confirmation questions are never touched here.

## Arms (per domain; `configs/team/*.json`)

| Arm | What runs |
|---|---|
| `3b_direct` | the 3B answers alone |
| `7b_direct` | the 7B answers alone (a comparator, not the target system) |
| `note_skip` | the 7B writes a ≤ 48-token note without a tool; the 3B answers with it |
| `note_shuffled` | the 3B answers with the `note_skip` note of a donor item (same split, different media group, chosen by hash) |
| `note_forced_tool` | the tool always runs; the 7B writes the note from its observation |
| `note_selective` | the 7B first chooses `skip` or the tool (JSON); the note follows |
| `d1_7b_facts_then_7b_answer` | D1 only: the 7B lists facts, then answers itself |

- **Matched instructions:** in a domain, `note_skip` and the tool arms use the same note instruction; only tool access
  differs. D3 adds "If the answer needs arithmetic, do it and state the result." to all three.
- **Availability:** tool arms are `unavailable` until the requested backend passes its tests. Arms marked
  `not_applicable` are never part of the domain.

## Metrics

- **Accuracy:** VSR/MC exact; ChartQA relaxed (5% numeric tolerance, exact zero, exact text otherwise); D1 option
  letter; D4 exact after normalisation.
- **Paired differences:** 95% bootstrap over media groups (10,000 resamples, seed 1, all questions of a sampled group
  kept). Failed and aborted rows count as wrong; they stay in the denominator.
- **Also reported:** fixes and breaks against `note_skip`; tool-use rate; invalid/unknown/fallback rates; note and
  action tokens; cap hits; seconds per item by stage.

## Decision rules

| Decision | Rule (development data only) |
|---|---|
| Adopt a tool backend for a domain | `note_forced_tool − note_skip` ≥ **+2.0 points**, CI lower bound > 0, on ≥ 150 dev items. +2.0 is an engineering threshold, not a statistical derivation |
| D3 backend choice (before the adoption run) | table fidelity on 100 dev charts: higher **equal-chart mean** of the per-chart share of gold numeric cells matched within 5% (maximum one-to-one matching; failed/aborted/unparsed charts count 0); ties → `vlm_readout` (no extra model). The pooled cell fraction is reported, not decisive |
| Training worth attempting | the selective arm uses the tool on ≥ 15% of dev items **and** the forced arm has more fixes than breaks against `note_skip`, with ≥ 10 fixes |
| Trainable | a separately approved **train-split** collection yields ≥ 100 usable paired tool-vs-skip rows, and the projected cost fits the approval. Dev rows never become training data |
| D2 caution | the historical depth+detector note was −6.0 [−10.7, −1.7]; the detector-only tool is remeasured under the rules above before any training |

## Stop rules

- **Before** model construction: the bounds (`--limit` 1–50, `--n` 1–10 for smoke), the approval record and the
  release/candidate identity are checked.
- **Budget:** the approval's `max_gpu_minutes` is cumulative over the attempt, including model loading, failures and
  fallbacks. When it is exhausted, the attempt stops and is marked `incomplete`.
- **Stuck worker:** no heartbeat for `worker_heartbeat_s`, or a call past `per_call_wall_s`, gets the worker process
  killed. The item is recorded `aborted` and no extra fallback runs.
- **Fixtures:** a fixture backend (timeline) or the fake model can never produce a production row.

## Status of evidence

Every pilot result here is a **development** result. Oracle arms (`table_note_gold`, `crop_gold`) are central-only,
`evidence: oracle`, and never enter router or deployment tables.

## Revised for review v0.7 (2026-12-08, before any pilot)

- **What counts as a result:**
  - Only submissions that pass the strict validator (`agent/team/submission.py`) **and** are centrally rescored from
    their private predictions against the unchanged bundle enter summaries.
  - Rows with status `failed` or `aborted` score 0 and stay in the denominator.
  - Coverage is checked against the run's recorded item list.
  - Results from `candidate` or `development` code are never `eligible_for_claims`.
- **Readiness:** the states are `production`, `candidate`, `fixture_only`, `failed` and `unavailable`; anything else
  is an error.
  - A `--release` run uses only `production` backends.
  - A `--candidate` run uses `production` or `candidate`.
  - `fixture_only` is for `--fake` tests only.
  - A request that leaves no runnable arm is refused.
- **Forced tool arm:**
  - Tools without generated arguments (`chart_table`, `timeline`) are dispatched directly.
  - For tools that need arguments (`crop`, `spatial`), an invalid or declined action is a recorded intervention
    failure (`action_valid=false`, `tool_status=invalid_action`, one charged fallback) that stays in the row set.
  - `invalid_action_rate` is reported per tool arm.
- **D3 backend choice:** table fidelity is measured on **unique charts** (one question per chart, 1–100). It runs as
  its own attempt, under its own approval and budget. The fidelity measure is an order-free numeric match, so a
  row/series swap can still score well; it is read together with the downstream QA comparison.
- **Cost:** `ms_total` is this attempt's schedule-dependent allocation. `cost_components` separate model load/switch
  from inference, tool and fallback time; the warm per-arm cost is inference + tool. `note_shuffled` excludes its
  donor's cached note. No cheaper-policy or router-cost claim is made before a replay under a declared residency
  policy.
- **Budget:** every model call is charged as it happens, including worker start-up. The call's deadline is the
  remaining budget, and running out kills the worker and ends the attempt as `incomplete`. An interruption is
  charged on the way out; a hard kill is charged on resume, conservatively.

## Revised for review v0.8 (2026-12-08, before any pilot)

- **Eligibility is one decision** (`agent/team/submission.py: eligibility`). A run may support a claim only if all hold:
  - its exported job specification re-hashes to its `spec_id` (editing a label breaks this);
  - `code_status` is `production`, the host is the real model host, the release is not a candidate and has a descriptor;
  - the attempt is `complete`;
  - every requested arm is applicable to the domain, and every tool arm's backend readiness is `production` **for that arm**;
  - every row is deployable evidence (no oracle rows);
  - the bundle applied a historical exclusion list whose SHA-256 is frozen in `protocol_v1.json`
    (`historical_exclusions`; D3: `pilot/e6a/d3/items_d3.json`).
- **Readiness per arm:** `readiness[backend]` is one state (meaning both tool arms passed with it) or a map
  `{arm: state}`. A smoke of `note_forced_tool` alone never makes `note_selective` runnable.
- **Central numbers:** groups and image identities come from the verified bundle; private prediction keys must equal
  the row keys. A summary is `authoritative` only if every submitted run verifies; otherwise it is refused, or
  labelled `partial` with included/excluded lists.
- **Model identity:** every loaded file (weights, configs, processor, tokenizer, generation config) is identified by
  SHA-256 in the preflight and again before each load; a change stops the attempt (`aborted`, no fallback).
- **Accounting:** an interruption stops the live model call before it is charged; the worker exits within one
  heartbeat if the main process dies; crash reconciliation adds that declared tail.
- **Publication:** export is final for an attempt; predictions are content-addressed and never overwritten.
- **Environment:** the lock must be `name==version` lines covering `required_pins`; anything else is a mismatch.

## Revised for review v0.9 (2026-12-08, before any pilot)

- **Eligibility is judged against the run's own release**, never against the checkout doing the merge. The validator
  reads the release descriptor from its Git tag and the config, protocol and platform lock from its executable
  commit. It requires the descriptor hash, the execution digest, the resolved config + protocol digest, the readiness
  map, the environment lock and the model identities of every needed role to agree with that release, and the
  environment attestation to report no mismatch. If the release cannot be resolved, the run is `unverified`
  (ineligible).
- Eligibility is a prerequisite only; it does not satisfy the minimum sample sizes or the adoption thresholds above.
- **Export is a locked, final step:** it refuses a live attempt, marks the attempt final before publishing, and a
  resume that was waiting refuses after it gets the lock.
- **Empty inputs:** a missing results folder, or one with no submissions, never yields an authoritative summary.
- Unchanged: table fidelity is a diagnostic only (order-free matching can reward wrong row/series pairings); the
  downstream QA gate and the separate confirmation stage decide; failed/aborted rows stay in the denominator; no
  deployment-cost claim before the replay.

## Revised for review v1.0 (2026-12-08, before any pilot; no backend result has been inspected)

- **Fidelity matching:** `matched_5pct` is the size of a maximum one-to-one matching between gold and extracted
  numeric cells (edge: within 5% of the gold value; exact when the gold value is 0). It does not depend on row or cell
  order; a predicted value is used at most once. Still blind to row/series alignment.
- **Backend statistic:** the equal-chart mean of `match_rate` (each chart weighs the same, whatever its size), over all
  selected charts with at least one gold numeric cell; failed, aborted and unparsed charts count 0. Chosen because the
  QA questions are asked per chart, so each chart should weigh the same. `pooled_cell_rate` is a secondary report.
- **Export transaction:** only a complete, validated snapshot is ever marked final; recovery republishes the recorded
  bytes; export-time eligibility is a label of that moment, and central summaries re-assess against the run's own
  release.

## Revised for review v1.1 (2026-12-08, before any pilot; no backend result has been inspected)

- **Visual budget of the table tool:** `vlm_readout` reads each chart under the D3 budget, `max_pixels` = 802,816,
  the same as every D3 helper and student call. The cap is enforced by the processor after its 28-pixel rounding,
  and each call records its actual grid and visual tokens. `deplot` keeps its native budget of 2,048 Pix2Struct
  patches of 16 x 16 px, pinned by its hashed processor config. Table fidelity (step B) and the adoption comparison
  (step C) use identical transcription settings from the same release. Any later tool-specific budget would be a
  declared protocol field, with a resolution-matched control before any gain is attributed to the table.
- **Outcome policy:** arms are scored as systems with their declared fallback. A row is scored when its final answer
  completed, whatever recoverable error came earlier (action generation, tool, note). Such errors are reported per row
  in `recovered_errors`. A failed final answer scores 0; aborted rows score 0; terminal errors stop the attempt with no
  fallback.
- **Data contract:** a scoreable bundle must hold exactly one valid label per item. Table fidelity requires a gold
  table for every selected chart, checked before execution.
- **Failure audit:** a fixed, hash-ordered sample of completed wrong answers (`audit-sample`). It is labelled privately
  with five categories and sealed into the export (`export --audit`) before finalization.

## Revised for review v1.2 (2026-12-08, before any pilot; no backend result has been inspected)

- **Eligibility identity:** a run's execution identity is the job specification approved before any model work
  (`spec_id`). It is never recomputed at export. Attempt and publication fields added at export, including the
  audit/methods fingerprints, are excluded when the specification is re-hashed. They remain sealed by the artifact
  manifest. A claim needs both central rescoring and `eligible_for_claims`. An authoritative summary alone verifies
  the numbers, not eligibility.

## Revised for team-v1.1 (2026-12-09, before any D2/D4 tool result is inspected)

- **Forced-arm prompt:** the forced arm (`note_forced_tool`) asks the 7B for the tool call with a template that
  offers **only** the tool form (`prompts.action_forced`). The selective arm keeps the choice between `skip` and the
  tool. Reason: the team-v1 D2 detector smoke (10 train questions) showed the 7B replying `skip` in 6 of 10 forced
  cases when `skip` was offered, so the forced arm mostly measured the fallback note. A skip that still comes back is
  recorded as "declined" and handled by the one charged fallback, exactly as before.
- **Report it:** for every tool arm, report the declined/invalid-action rate next to accuracy. A forced arm whose
  tool ran on few questions is an estimate of the fallback, not of the tool.
