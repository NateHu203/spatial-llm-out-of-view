# D3 chart-table tool: contract

Owner: Elaine (this file and `agent/team/tools/chart_table.py`, `tests/test_team_chart_table.py`,
`tests/fixtures/team/chart_table/`). Starter written centrally for release `team-v1`; Elaine owns all changes from now on.

## What the tool does

**Plain version.** The tool reads the numbers off a chart into a small table. The 7B then reads that table, together
with the chart, does any arithmetic, and writes a short note. The 3B answers the question using the note. The table may
contain mistakes, and the note writer is told so. If the tool's output can't be read as a table, the tool reports
"unknown", and the 7B writes its ordinary note instead. That is the arm's one backup step, and it is recorded. The tool
never sees the chart's true table; only the scorer does.

**Why D3 has a tool.** On 2026-12-07 a diagnostic gave the 7B the chart's *true* table. Its note lifted the 3B from
76.0% to 80.0% (+4.0 points, 95% CI +1.5 to +6.6) on 400 historical questions about 318 charts. The tool tests
whether the 7B gets the same benefit from a table read off the pixels.

**Technical version.**

| Item | Value |
|---|---|
| Name / version | `chart_table` / `chart_table-v1` |
| Arguments | none (`NEEDS_ARGUMENTS = False`): the forced arm dispatches it directly; the selective arm's 7B chooses `chart_table` or `skip` |
| Input | exactly one chart image (`PolicyInput.media_paths`); never labels or the gold table |
| Backend `vlm_readout` | the frozen 7B helper transcribes the table (prompt `READOUT_PROMPT`). Visual budget: D3 `max_pixels` = 802,816, enforced by the Qwen processor after its 28-pixel rounding (review v1.1 U1); each call records `visual_grid` and `visual_tokens` |
| Backend `deplot` | `google/deplot` (Pix2Struct, Apache-2.0, revision `6e76d62`), prompt "Generate underlying data table of the figure below:". Native budget: 2,048 patches of 16 × 16 px from its pinned processor config. Output rows separated by ` <0x0A> `, cells by ` \| `, missing cells `nan` |
| Output | `ToolObservation(status, evidence={header, rows, n_rows}, text)`; at most 60 rows and 12 columns; unparsable output → `status='unknown'` with the raw text kept |
| Failure | a tool exception → `status='failed'` observation (never retried); a budget, worker or provenance stop ends the attempt with no backup step |
| Scoring of the arm | the arm is scored as a system with its backup step: if the tool fails and the backup note leads to a completed answer, that answer is scored and the error is listed in `recovered_errors` (review v1.1 U2) |

## Table fidelity (diagnostic, not a gate on its own)

`python -m tools.team_run table-fidelity --release team-v1 --backend <b> --n 100 ...` reads one question per chart
and compares the tool's table with the gold table, on the scorer side only.

- `matched_5pct`: the size of a maximum one-to-one matching between gold and extracted numeric cells. Two values match
  if they are within 5% of the gold value, or exactly equal when the gold value is 0. It doesn't depend on row order.
- **Deciding number:** `mean_match_rate`, the equal-chart mean over all selected charts with gold numbers. Failed,
  aborted and unparsed charts count 0. `pooled_cell_rate` is reported but doesn't decide.
- Every selected chart must have a gold table; otherwise the command stops before any model time.
- Limitation: the score ignores which row or series a value sits in.

The adoption decision is made by the downstream QA comparison under `docs/gates/team_tool_pilot_v1.md`, never by
fidelity alone.

## Changing the tool

Edits run as `--candidate` and are never production. A behaviour change becomes a new tool release (`team-v1.1`),
smoked and approved like the first.
