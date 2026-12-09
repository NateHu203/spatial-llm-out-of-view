# Runbook v2: Nate Hu (timeline tool; D2 photo relations)

**Tracked copy for release `team-v1.1`** (2026-12-09) of Nate's runbook. Start with [README.md](README.md) for what is ready, where to run and how to install.
to bottom, once. Commands marked **[after R0]** exist only after YiTong's shared release; until then, use the CPU
steps.

## 0. What you own and submit

- **Files you may edit:**
  - `agent/team/tools/timeline.py`, `agent/team/tools/spatial.py`;
  - `tests/test_team_timeline.py`, `tests/test_team_spatial.py`;
  - `tests/fixtures/team/timeline/`, `tests/fixtures/team/spatial/`;
  - [timeline.md](timeline.md);
  - `results/team_2026_12_09/nate/`.
- **Results you submit:** domain `timeline` (tool diagnostic) and domain `d2`. YiTong runs D1 with your timeline
  tool; that is his submission, using your code.
- **Anything else** (runner, scorer, configs, other tools): send YiTong a patch or open an issue. He applies it in
  a `team/shared-onbehalf-nate-<topic>` branch (your files) or as a shared change (shared files), naming you as co-author.

## 1. Setup (once)

```bash
git clone <the team repository URL>       # the repository this page is in
cd spatial-llm-out-of-view
git config team.member nate                 # required by every team command (or pass --member nate)
git config core.hooksPath .githooks         # optional convenience; the GitHub check is what counts
python -m venv .venv && source .venv/Scripts/activate     # Linux: source .venv/bin/activate
python -m pip install --upgrade pip
# (v0.6 §4) install requirements only AFTER switching to the release (§2), so they match the code you will run
```

Send YiTong your GPU name and VRAM, OS, free disk and working hours (ET).

**Running on Colab:** use an **L4 or A100** runtime (a T4 is too small for the 7B) and
`notebooks/07_team_domain_runner.ipynb`. Its cells run the commands in this runbook and keep your bundle, approvals,
attempts and exports on Google Drive, so a runtime reset never loses an attempt.

## 2. Get the approved release [after R0]

**Which release (2026-12-09):** use **`team-v1.1`** for every new attempt. It is `team-v1` plus the D2 and D4 tool arms and a forced-arm prompt without "skip". An attempt started under `team-v1` is finished and exported under `team-v1`; one attempt never mixes releases. A `team-v1` approval does not fit a `team-v1.1` job (the release is part of `spec_id`): dry-run again and send YiTong the new `spec_id`.

```bash
git fetch origin --tags
git show team-v1.1-descriptor:docs/team/releases/team-v1.1.json      # read: executable_commit, digests
git switch -c team/nate-dec09 <executable_commit from that file>
git rev-parse HEAD
# now install the whole platform lock (Colab/Linux: team-linux.txt; D2's detector needs nothing extra):
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements/locks/team-linux.txt
python -m tools.team_run doctor                    # environment.mismatches must be empty
```

**Two kinds of runs** (exact-checkout policy, v0.6 C1):
- **Production** (`--release team-v1.1`): only from the executable commit itself (`git switch --detach
  <executable_commit>`), with no edits. These enter the tables.
- **Your tool edits under test:** `--candidate` on your branch. These are never production. Once YiTong releases
  your timeline tool (`team-v1.2` or later), rerun production from that new executable commit.

## 3. Timeline tool first (CPU; can start as soon as the scaffold is merged)

```bash
python -m pytest tests/test_team_timeline.py -q
python -m pytest tests -q                    # the whole suite must stay green
git add agent/team/tools/timeline.py tests/test_team_timeline.py docs/team/timeline.md
git add tests/fixtures/team/timeline/<each new small synthetic file>
python tools/check_ownership.py --staged --mode member --member nate --policy-ref origin/evidence-pipeline   # AFTER staging (v0.6 §4)
git commit -m "Timeline backend: <what>"
git push -u origin team/nate-dec09
```

Open a PR into `evidence-pipeline` and ask YiTong (or Elaine) to review.
- The fixture backend stays `production: false`.
- A production backend must name its model or algorithm and charge every model call.
- Target: Tuesday 12:00 ET.

## 4. D2 frozen pilot [after R0; each GPU job needs YiTong's approval record]

**Your data: the bundle `team-d2-v1`.** YiTong shares it on Google Drive. Put it, or a shortcut to it, at
`MyDrive/team_2026_12_09/bundles/team-d2-v1`.
- **What's in it:** VSR photo-relation statements (yes/no) on COCO photos, from VSR's `train` file. Every VSR
  dev/test photo was already used in earlier experiments.
- **Which relations:** only the ones your spatial tool measures: left of, right of, above, below and their synonyms
  (`--population supported`). Depth and containment statements are left out.
- **Splits:** dev 300 questions on 265 photos, and train 600 on 474 photos. A confirmation set of 300 stays with
  YiTong, so you never see it.
- **It is cut from a frozen allocation** (`d2-v1`, `allocation.json` inside the bundle, SHA-256 `a38ae9f7…`). That
  allocation fixes once which photo belongs to which split. `validate-data` checks every question against it.
- **Never edit or re-export the bundle.** If you need another size or relation population, ask YiTong. It needs a new,
  reviewed allocation, and edited bundles can't support a claim.
- **Tool arms:** `note_forced_tool` and `note_selective` with `grounding_dino` are `production` from release
  **`team-v1.1`** (D2 detector smoke passed on 2026-12-09). Use `--release team-v1.1` and its executable commit for
  your frozen run, **once, with all six arms in one attempt**. In `team-v1.1` the forced arm's prompt offers only the
  tool, and no "skip" (the team-v1 smoke showed the 7B skipping 6 of 10 forced cases). `--release team-v1` still
  runs only the four no-tool arms.

```bash
read -r -p "Verified D2 bundle path: " TEAM_BUNDLE
python -m tools.team_run validate-data --config configs/team/d2_vsr.json --bundle "$TEAM_BUNDLE"
python -m tools.team_models check --protocol configs/team/protocol_v1.json            # offline; never downloads
git switch --detach <executable_commit>     # production runs use the exact executable checkout
python -m tools.team_run smoke --release team-v1.1 --config configs/team/d2_vsr.json --bundle "$TEAM_BUNDLE" --n 3 --approval approvals/<smoke-id>.json
python -m tools.team_run pilot --release team-v1.1 --config configs/team/d2_vsr.json --bundle "$TEAM_BUNDLE" --split dev --limit 20 --approval approvals/<pilot-id>.json
```

**Full frozen run.** Use one invocation. It prints one JSON line with `RUN_PATH` and returns the real exit code; the
log goes to your ignored workspace:

```bash
OUT=$(python -m tools.team_run run --release team-v1.1 --config configs/team/d2_vsr.json --bundle "$TEAM_BUNDLE" --split dev --phase frozen --approval approvals/<run-id>.json) || { echo "run failed"; exit 1; }
TEAM_RUN=$(python -c "import json,sys; print(json.loads(sys.argv[1].splitlines()[-1])['RUN_PATH'])" "$OUT")
echo "$TEAM_RUN"
```

- **Arms (D2):** `3b_direct`, `7b_direct`, `note_skip`, `note_shuffled`, `note_forced_tool`, `note_selective`.
- **If interrupted:** `python -m tools.team_run resume --run "$TEAM_RUN" --approval approvals/<same id>.json`.
  It continues the same attempt, and the budget is cumulative. Rerunning `run` would start a **new** attempt
  (v0.6 C2).

## 5. Optional D2 training [only if the training gate in [team_tool_pilot_v1.md](../gates/team_tool_pilot_v1.md) passes]

Each step has its **own** approval record:

```bash
python -m tools.team_run collect  --config configs/team/d2_vsr.json --bundle "$TEAM_BUNDLE" --split train --approval approvals/<collect-id>.json   # a NEW train-split attempt (v0.6 C3)
python -m tools.team_run train    --run <collect RUN_PATH> --arm action_note --approval approvals/<train-an-id>.json
python -m tools.team_run train    --run <collect RUN_PATH> --arm control     --approval approvals/<train-ctl-id>.json
python -m tools.team_run evaluate --run <train RUN_PATH> --split dev --approval approvals/<eval-id>.json
```

- An always-skip policy can't pass the gate.
- If the gate fails, submit frozen-only results (`adapter: null`).

## 6. Export and submit results (frozen-only works the same)

```bash
python -m tools.team_run export --run "$TEAM_RUN"            # prints the final submission directory
read -r -p "Printed submission directory: " SUB
python -m tools.team_run validate-submission --path "$SUB"
git switch -c team/nate-results-dec09 <executable_commit>
git add "$SUB"                                               # only that printed path
python tools/check_ownership.py --staged --mode member --member nate --policy-ref origin/evidence-pipeline
git commit -m "Nate D2 frozen results <run_id>"
git push -u origin team/nate-results-dec09
```

- Write the submission commit in the PR description (the result folder never contains its own commit).
- Raw traces, logs and adapters go to the private storage YiTong names. Record bytes and SHA-256 in
  `artifact_manifest.json`.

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

## 7. Deadlines (ET)

| When | What |
|---|---|
| Tue 12:00 | timeline handoff (target) |
| Tue 18:00 | latest timeline integration decision; D2 dev outcomes |
| Wed 12:00 | last training start |
| Wed 16:00 | final code, results and artifact access |
| Wed 23:59 | freeze |
