# Runbook v2: Elaine Zhang (D3 charts: no-tool controls, then the chart-table tool)

**Tracked copy for release `team-v1.1`** (2026-12-09) of Elaine's runbook. Start with [README.md](README.md) for what is ready, where to run and how to install.

**Assignment** (option A, confirmed; YiTong's plan §2.3):
- **Why D3 has a tool after all.** On 2026-12-07 a check gave the 7B the chart's true data table. Its short note
  lifted the 3B from 76.0% (ordinary note) to 80.0%: +4.0 points, 95% CI +1.5 to +6.6, on 400 questions about
  318 charts (counted when the team bundle was exported, 2026-12-08). The confidence interval resampled whole charts.
- **What you do:** test and run a tool that reads a chart into a table, so the 7B can do the same from pixels.
- **What you don't do:** the method (DePlot, ACL Findings 2023) and all the code come from YiTong's release; no
  research or design is needed from you.
- **Data:** only ChartQA rows and images. No OCR package, COCO, GQA or Perception Test.

Commands marked [after R0] exist only after the shared release.

## 0. What you own and submit

- **Files you may edit** (after confirmation):
  - `agent/team/tools/chart_table.py`, `tests/test_team_chart_table.py`, `tests/fixtures/team/chart_table/`;
  - [chart_table.md](chart_table.md);
  - `results/team_2026_12_09/elaine/`.
- **Results you submit:** domain `d3`.
- **Anything else:** send YiTong a patch or open an issue. He applies it on a `team/shared-onbehalf-<you>-<topic>` branch (your own files) or as a shared change (shared files), naming you as co-author.

## 1. Setup (once)

```bash
git clone <the team repository URL>       # the repository this page is in
cd spatial-llm-out-of-view
git config team.member elaine               # required by every team command (or pass --member elaine)
git config core.hooksPath .githooks         # optional convenience
python -m venv .venv && source .venv/Scripts/activate     # Linux: source .venv/bin/activate
python -m pip install --upgrade pip
# (v0.6 §4) install requirements only after switching to the release (§2)
```

- Model weights: the 3B and 7B (about 20 GB together). DePlot is 1.13 GB and only for the `deplot` backend.
- Each is fetched with `tools.team_models fetch --roles ... --approved` **only after YiTong approves that download**.
- Send YiTong your GPU name and VRAM, OS, free disk and working hours (ET).
- **Your computer is a Mac, so run on Colab** with an **L4 or A100** runtime (a T4 is too small for the 7B; a Mac
  has no CUDA). Use `notebooks/07_team_domain_runner.ipynb`: its cells run the commands in this runbook and keep
  your bundle, approvals, attempts and exports on Google Drive. The `git` steps can stay on your Mac.

## 2. Get the approved release [after R0]

**Which release (2026-12-09):** use **`team-v1.1`** for every new attempt. It is `team-v1` plus the D2 and D4 tool arms and a forced-arm prompt without "skip". An attempt started under `team-v1` is finished and exported under `team-v1`; one attempt never mixes releases. A `team-v1` approval does not fit a `team-v1.1` job (the release is part of `spec_id`): dry-run again and send YiTong the new `spec_id`.

For D3 the two releases give the same results: the chart tool runs directly and never uses the changed prompt.

```bash
git fetch origin --tags
git show team-v1.1-descriptor:docs/team/releases/team-v1.1.json
git switch -c team/elaine-dec09 <executable_commit from that file>
# the whole platform lock (Colab: requirements/locks/team-linux.txt), then check that nothing differs:
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements/locks/team-linux.txt
python -m tools.team_run doctor                    # environment.mismatches must be empty
python -m tools.team_models check --protocol configs/team/protocol_v1.json      # offline; lists what is missing
```

Production runs (`--release team-v1.1`) use the exact executable checkout (`git switch --detach
<executable_commit>`). Edits to your tool under test run with `--candidate`, and are never production (v0.6 C1).

## 3. D3 no-tool arms first [after R0; each GPU job needs an approval record from YiTong]

```bash
read -r -p "Verified D3 bundle path: " TEAM_BUNDLE
python -m tools.team_run validate-data --config configs/team/d3_chartqa.json --bundle "$TEAM_BUNDLE"
python -m tools.team_run smoke --release team-v1.1 --config configs/team/d3_chartqa.json --bundle "$TEAM_BUNDLE" --n 3 --arms no_tool --approval approvals/<smoke-id>.json
OUT=$(python -m tools.team_run run --release team-v1.1 --config configs/team/d3_chartqa.json --bundle "$TEAM_BUNDLE" --split dev --phase frozen --arms no_tool --approval approvals/<run-id>.json) || { echo "run failed"; exit 1; }
NOTOOL_RUN=$(python -c "import json,sys; print(json.loads(sys.argv[1].splitlines()[-1])['RUN_PATH'])" "$OUT")
# if interrupted: python -m tools.team_run resume --run "$NOTOOL_RUN" --approval approvals/<same id>.json
python -m tools.team_run export --run "$NOTOOL_RUN"          # an early, partial (four-arm) D3 release
```

**Arms:** `3b_direct`, `7b_direct`, `note_skip`, `note_shuffled`.

## 4. The chart-table tool

**What it does:**
1. The tool turns the chart image into a data table, using one of two backends:
   - `deplot`: the published DePlot model;
   - `vlm_readout`: the 7B transcribes the table itself; no download.
2. The 7B reads that table plus the chart, does any arithmetic, and writes a short note.
3. The 3B answers with the note.

The tool never sees the true table. The full contract is in [chart_table.md](chart_table.md).

**Step A: CPU tests**

```bash
python -m pytest tests/test_team_chart_table.py -q     # parser, numbers/units/negatives/percent, unparseable -> unknown, no gold access
python -m pytest tests -q
```

**Step B: table fidelity on 100 dev charts** (one approval per backend). Both commands use the same released
version, `team-v1.1`, as the step C comparison, so the table is read with the same settings in both steps (review v1.1
U1, U5):

```bash
python -m tools.team_run table-fidelity --release team-v1.1 --config configs/team/d3_chartqa.json --bundle "$TEAM_BUNDLE" --backend vlm_readout --n 100 --approval approvals/<id>.json
python -m tools.team_run table-fidelity --release team-v1.1 --config configs/team/d3_chartqa.json --bundle "$TEAM_BUNDLE" --backend deplot      --n 100 --approval approvals/<id>.json
```

- **Picture size.** `vlm_readout` reads each chart at the same D3 picture size as every other 7B and 3B call:
  at most 802,816 pixels, about 1,000 picture pieces (tokens) for the model. `deplot` uses its own fixed size of
  2,048 patches of 16 × 16 pixels. Every call records the size the model actually received.
- **A chart without a true table** stops the command before any model time is used. Every chosen chart needs one.

Each run reports, against the true tables (which only the scorer sees):
- the share of true numeric cells matched within 5%;
- the header match;
- the unparseable rate.

Look at 10 tables side by side with the true ones and note systematic errors (units, series order, missing rows).

**Step C: the adoption comparison, all six arms in ONE attempt** (v0.6 C3; the early four-arm run is not joined to
it):

```bash
OUT=$(python -m tools.team_run run --release team-v1.1 --config configs/team/d3_chartqa.json --bundle "$TEAM_BUNDLE" --split dev --phase frozen --arms all --backend <backend YiTong picks from step B> --approval approvals/<cmp-id>.json) || { echo "run failed"; exit 1; }
CMP_RUN=$(python -c "import json,sys; print(json.loads(sys.argv[1].splitlines()[-1])['RUN_PATH'])" "$OUT")
# do NOT export yet: the failure audit (step D) goes into the export, and an export can never be edited afterwards
```
- **Arms:** all six. These are the four no-tool controls (`3b_direct`, `7b_direct`, `note_skip`, `note_shuffled`) and
  the two tool arms (`note_forced_tool`, `note_selective`).
- **Scoring when something goes wrong partway.** Each arm is scored as a whole system, including its one backup
  step. If the action step, the table step or the table itself fails and the backup note still leads to an answer,
  that answer is scored. The error is listed in the row's `recovered_errors`. If the final answer itself fails, the
  row scores 0.
- **The tool is adopted** if `note_forced_tool − note_skip` ≥ +2.0 points with CI lower bound > 0 on dev. The rule
  is written in [team_tool_pilot_v1.md](../gates/team_tool_pilot_v1.md) before your run.
- **If it isn't adopted:** report it as "headroom not reached by a pixel table". That is a valid result.

**Step D: failure audit, then export** (review v1.1 U4). The audit goes in BEFORE the export, because an exported
folder is sealed by its file fingerprints, and editing it afterwards makes it invalid.

```bash
python -m tools.team_run audit-sample --run "$CMP_RUN" --arm note_forced_tool --n 40
```

1. This writes two files inside the run folder, which is private and never uploaded:
   - `audit/sample-note_forced_tool.md`: 40 wrong 3B answers, chosen in a fixed order (not by hand). Each shows the
     question, the true answer, the 3B's answer, the 7B's note and the table the tool read.
   - `audit/audit-note_forced_tool.json`: the form you fill in.
2. Read each case in the sample file. In the JSON, set each id's label to one of:
   - **read**: the table value was wrong;
   - **arithmetic**: the calculation was wrong;
   - **question**: the question was misunderstood;
   - **format**: the answer was right but scored wrong;
   - **other**: none of these.

   Change only the labels. The form takes no free text, so no question, note or table can reach the public folder.
3. Optionally write `methods.md` in your own words. Never paste questions, notes or tables into it: export refuses a
   methods file that quotes them.
4. Export with both files:

```bash
python -m tools.team_run export --run "$CMP_RUN" --audit "$CMP_RUN/audit/audit-note_forced_tool.json" --methods methods.md
```

The export checks the form and puts the counts table into `failure_cases.md`. Only then does it seal the folder.
After sealing, the audit can't change. Running export again with the same files just republishes. A changed file
is refused.

**Step E: optional LoRA** (teach the 7B when to call the tool), only if the training gate in
[team_tool_pilot_v1.md](../gates/team_tool_pilot_v1.md) passes. Each command has its own approval record:

```bash
python -m tools.team_run collect  --config configs/team/d3_chartqa.json --bundle "$TEAM_BUNDLE" --split train --backend <same backend> --approval approvals/<collect-id>.json   # a NEW train-split attempt; never the dev run
python -m tools.team_run train    --run <collect RUN_PATH> --arm action_note --approval approvals/<train-an-id>.json
python -m tools.team_run train    --run <collect RUN_PATH> --arm control     --approval approvals/<train-ctl-id>.json
python -m tools.team_run evaluate --run <train RUN_PATH> --split dev --approval approvals/<eval-id>.json
```

## 5. Export and submit (frozen-only works the same)

```bash
python -m tools.team_run export --run "$CMP_RUN" --audit "$CMP_RUN/audit/audit-note_forced_tool.json" --methods methods.md   # step D; prints the final submission directory
# frozen-only release instead: python -m tools.team_run export --run "$NOTOOL_RUN"   (no audit needed)
read -r -p "Printed submission directory: " SUB
python -m tools.team_run validate-submission --path "$SUB"
git switch -c team/elaine-results-dec09 <executable_commit>
git add "$SUB"
python tools/check_ownership.py --staged --mode member --member elaine --policy-ref origin/evidence-pipeline
git commit -m "Elaine D3 results <run_id>"
git push -u origin team/elaine-results-dec09
```

- Write the submission commit in the PR description.
- Private artifacts go to the storage YiTong names, with bytes and SHA-256 recorded.

**Export and resume rules (review v0.8 N4), plain:** exporting is the last step for an attempt. After you export,
that attempt is closed: `resume` refuses it, and so does resuming an attempt that already finished. To run more,
start a new attempt with `run` (new approval). Exporting the same attempt again only prints "already exported".

**Technical:** export writes `<run>/exported.json`; resume exits 2 if that file exists or if `status.json` says
`complete`, before touching the lock, ledger or worker. Interrupted (incomplete) attempts can still be resumed
**before** export.

**Private predictions handoff (review v0.8 N4/N1):** export prints `PRIVATE_PREDICTIONS` (a file named
`predictions-<first 16 hex of its SHA-256>.jsonl` inside the run folder) and `predictions_sha256`. That file is never
committed. Send it, its byte size and its SHA-256, to the private storage YiTong names, in a folder named after the
`run_id`. The central scorer needs exactly that file to re-mark your answers; without it your run is listed as
excluded and has no numbers in the official summary. Never edit or rename it: the name and hash are recorded in
`run_manifest.json` (`predictions_file`, `predictions_sha256`).

**Export steps (reviews v0.9, v1.0):** export refuses while the attempt is running or being resumed ("the attempt
is in use"): wait for it to finish. It then (1) builds and checks the whole result privately — if the check fails,
nothing is marked final and you can still `resume` the attempt; (2) marks the attempt final (`finalizing.json`);
(3) publishes the checked files, then writes `exported.json`. If it crashes after step 2, run the **same** export
command again (same `--results` location): it republishes exactly the checked files, or refuses if they were changed.

## 6. Deadlines (ET)

| When | What |
|---|---|
| Tue evening | D3 no-tool outcomes + table fidelity |
| Wed 12:00 | last training start |
| Wed 16:00 | final results and artifact access |
| Wed 23:59 | freeze |
