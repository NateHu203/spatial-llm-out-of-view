# Runbook v2: YiTong Li (integrator: setup, shared release, D1/D4, central work)

**Tracked copy for release `team-v1.1`** (2026-12-09) of YiTong's runbook. Start with [README.md](README.md) for what is ready, where to run and how to install.
YiTong's private plan. The assistant writes files and runs CPU tests; **every Git action and setting below is
yours.** Commands marked [after R0] exist once the shared code is written.

## 0. Local setup (once)

```bash
cd "/e/# Harvard/01 First Year/2026 Fall/COMPSCI 2420/Project/Proposal/proposal scratch/Spatial LLM/Claude Code/v0.6/Github Repo"
git config team.member yitong
# private identity map (gitignored; never commit):
#   configs/team/identities.local.json  ->  {"yitong": "<your login>", "nate": "<login>", "elaine": "<login>"}
#   (YiTong keeps the logins privately)
```

## 1. E6g release (independent of everything below)

Follow YiTong's private GitHub log, §9: fetch → inspect → reconcile, with **no autostash**, and 25 tests
green.

## 2. One-time setup PR (review v0.5 R4)

```bash
git switch evidence-pipeline && git status --short -uall      # commit or set aside E6g work first (§1)
git switch -c team/shared-setup
git add configs/team/owners.json tools/check_ownership.py .github/workflows/team-cpu.yml \
        .githooks/pre-push .github/pull_request_template.md requirements/team-ci.txt \
        tests/test_team_ownership.py .gitignore
python -m pytest tests -q
git commit -m "Team setup: ownership policy, checker, CPU CI (manually reviewed setup)"
git push -u origin team/shared-setup
```

1. In the PR, the `ownership` job prints `manual-setup-review-required`. Ask Nate or Elaine to review the files by
   hand, then merge.
2. The PR's base must be `evidence-pipeline` (CI runs only for PRs into it). Click-by-click steps for everything below:
   YiTong's private GitHub log, §10. Then on GitHub (yours):
   - Settings → Secrets and variables → Actions → **Variables** tab → **New repository variable** (not an
     environment variable, not a secret) → `TEAM_IDENTITIES` = the same JSON as your local file;
   - Settings → Branches → `evidence-pipeline`: require a PR, **1 approval**, and status checks **`tests`** and
     **`ownership`**.
   - Leave code-owner review off (CODEOWNERS isn't generated, to keep the logins out of the repository).
   - Write down the protection state as you leave it.

## 3. Shared R0 release (integrator mode) [after R0]

**Authoritative file list and commands:** YiTong's private GitHub log, §11. This section only adds the
release order (review v0.7 R10).

1. Push the R0 branch exactly as in §11. Every `check_ownership` call there names its policy source, which the
   checker requires.
2. **Lock first (v0.6 C1):** in the venv that will run the smoke, freeze `requirements/locks/team-windows.txt` (the
   assistant writes it from `pip freeze`; no installs afterwards). Commit it on the R0 branch, **then** compute the
   candidate digest.
3. **Candidate GPU smoke** on the PR head (`--candidate --member yitong`, one approval record per job). As central
   integrator you may run `smoke` and `table-fidelity` on any domain; pilots and frozen runs stay with each domain's
   submitter. If any inventory file changes
   after the smoke, the result is a new candidate and the smoke is repeated.
4. The PR is reviewed by Nate or Elaine, then merged. The merge commit is the **executable commit**; its inventory
   must equal the smoked one.

## 4. Release descriptor

```bash
git fetch origin
git log --oneline -3 origin/evidence-pipeline                 # identify the R0 merge commit = EXECUTABLE commit
git switch -c team/shared-dec09-v1-release origin/evidence-pipeline
# the assistant writes docs/team/releases/team-v1.json: executable_commit, execution_digest {platform: digest},
# readiness {domain: {backend: state | {arm: state}}} (only states backed by a smoke of that arm, review v0.9 S1)
git add docs/team/releases/team-v1.json && git commit -m "Release descriptor team-v1" && git push -u origin HEAD
# after the descriptor PR is merged: tag the VERIFIED descriptor commit, not a moving branch tip (v0.6 section 4)
git fetch origin
git log --oneline -3 origin/evidence-pipeline                 # find the commit that added team-v1.json
git show <that commit>:docs/team/releases/team-v1.json        # confirm content
git tag team-v1-descriptor <that commit> && git push origin team-v1-descriptor   # the hook allows this tag for you only
```

## 5. Applying a teammate's patch (review v0.7 R10)

**To a SHARED file** (runner, scorer, configs): a normal shared branch in integrator mode, naming them as co-author.

```bash
git fetch origin && git switch -c team/shared-fix-<topic> origin/evidence-pipeline
git apply <their.patch> && git add <exactly the patched files>
python tools/check_ownership.py --staged --mode integrator --member yitong --policy-ref origin/evidence-pipeline
git commit -m "<change>" -m "Co-authored-by: <their name> <their noreply address>"
git push -u origin team/shared-fix-<topic>
```

**To THEIR OWN file** (for example `timeline.py`), when they can't push it themselves: a branch named
`team/shared-onbehalf-<member>-<topic>`. CI recognizes this name and runs on-behalf mode: only that member's files
may change, and **every** commit must carry a `Co-authored-by` trailer naming them.

```bash
git fetch origin && git switch -c team/shared-onbehalf-nate-<topic> origin/evidence-pipeline
git apply <their.patch> && git add <exactly the patched files>
python tools/check_ownership.py --staged --mode on-behalf --member yitong --on-behalf nate --paths <files>     --policy-ref origin/evidence-pipeline
git commit -m "<change>" -m "Co-authored-by: <their name> <their noreply address>"
python tools/check_ownership.py --mode on-behalf --member yitong --on-behalf nate --paths auto --check-trailer     --base origin/evidence-pipeline --head HEAD --policy-ref origin/evidence-pipeline     # the same check CI runs
git push -u origin team/shared-onbehalf-nate-<topic>
```

**When reviewing a teammate PR locally:**

```bash
python tools/check_ownership.py --mode member --member nate --base origin/evidence-pipeline --head origin/team/nate-dec09
```

## 6. Your D1 / D4 runs [after R0; one approval record per job]

**Bundles** (in `artifacts/data/`, cut from the frozen allocations in `../pilot/team_allocations/`; the hashes are in
`protocol_v1.json` `allocations`):
- **`team-d1-v1`** (allocation `d1-v1`, `f475ca71…`): dev 154 questions on 124 videos, which is every Perception
  Test video no earlier experiment used. Train has 600 questions on 386 used videos. **No confirmation set exists
  for D1**: report it as unavailable.
- **`team-d4-v1`** (allocation `d4-v1`, `944fb5c3…`): dev 300 and train 600, one question per image.
  **`team-d4-v1-confirm`** holds the central-only confirm 300.
- **`team-d2-v1`** (Nate's; allocation `d2-v1`, `a38ae9f7…`, population `supported`): dev 300 and train 600, shared
  with Nate. **`team-d2-v1-confirm`** (300) stays central.
- **New sizes** come from a new, reviewed allocation, never from re-exporting with other counts. The exporter takes
  a prefix of an allocated split at most.
- **Tool arms:** D1's timeline needs Nate's production backend, and D2's `grounding_dino` and D4's `predicted_box`
  each need their own candidate smoke and a `production` readiness entry. Until then, `--release` runs the no-tool
  arms only.

```bash
git switch --detach <executable_commit>                       # exact executable checkout (v0.6 C1)
OUT=$(python -m tools.team_run run --release team-v1 --config configs/team/d1_video.json --bundle "$D1_BUNDLE" --split dev --phase frozen --approval approvals/<id>.json) || { echo "run failed"; exit 1; }
TEAM_RUN=$(python -c "import json,sys; print(json.loads(sys.argv[1].splitlines()[-1])['RUN_PATH'])" "$OUT")
# if interrupted: python -m tools.team_run resume --run "$TEAM_RUN" --approval approvals/<same-or-replacement>.json
python -m tools.team_run export --run "$TEAM_RUN"
```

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

- **D1 arms:** the four no-tool arms + `d1_7b_facts_then_7b_answer` run now. The timeline arms run after Nate's
  production backend is released.
- **D4:** follows the §2.3 decision.

## 7. Central integration (Wednesday)

```bash
python -m tools.team_merge validate --root results/team_2026_12_09
git fetch origin --tags                                       # release tags: eligibility is judged per run's own release
python -m tools.team_merge summarize --root results/team_2026_12_09 --output results/team_2026_12_09/central     --private <private storage>/predictions --bundles <private storage>/bundles --repo .
# exits non-zero unless EVERY run is verified; add --partial only for a labelled, non-authoritative partial summary
```

**Before summarizing (review v0.8 N1/N4/N5):**
- Private storage layout: `predictions/<run_id>/predictions-<sha16>.jsonl` (the file each member's export printed,
  with its byte size and SHA-256 sent alongside), and `bundles/<bundle_id>/` (the bundles as exported).
- The scorer recomputes every score, and takes groups and image identities from the verified bundles, not from the
  submitted rows.
- A run whose predictions or bundle are missing or changed is excluded; then the summary is refused unless
  `--partial` is given.
- `eligible_for_claims` comes from `submission.eligibility()` only: a released, real-model, complete run with
  production readiness for every tool arm, deployable evidence only, and a bundle built with a frozen historical
  exclusion list (`historical_exclusions` in `configs/team/protocol_v1.json`).
- **Read two things per run in `summary.json` (review v1.2 V1).** `centrally_rescored` says the numbers were
  recomputed from the private predictions. `eligible_for_claims`, with its `eligibility_reasons`, says whether the
  run may support a claim. A top-level `"kind": "authoritative"` or exit code 0 means only that every number was
  verified. It does not mean every run is eligible.
- **Two identities in an exported manifest.** The job's identity, `spec_id`, is fixed when the job is approved and is
  never recomputed. Export adds fields about the attempt and the publication: run and attempt ids, status, item list,
  predictions file, and the audit/methods fingerprints (`submitter_inputs`). These are dropped before the job
  identity is re-checked; `submission.SPEC_EXTRA` lists them. They stay sealed by the artifact fingerprints. An
  export that adds an unlisted field refuses to finalize.

| When (ET) | What |
|---|---|
| Wed 16:00 | handoffs |
| Wed 18:00 | integration lock |
| Wed 18:00–22:00 | confirmation and live timing |
| Wed 23:59 | freeze |
