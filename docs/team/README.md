# Team release `team-v1.1`: start here

This folder is the team's shared instructions for the R0 runner. It says what is ready, where to run it, how to
install, and where your own runbook is. If this page and an older note disagree, this page wins.

## What is ready

**Plain version.** The chart questions (D3) are fully ready. The video (D1), photo relation (D2) and detail (D4)
domains have their data exporters. Their questions can be run once YiTong exports and shares their bundles. Their
tools count as `production` only after their own smokes, and D1's tool also needs Nate's production timeline
backend. Training (LoRA) is not part of this release.

| Domain | Arms | Tool backend | State |
|---|---|---|---|
| D3 charts (ChartQA) | `3b_direct`, `7b_direct`, `note_skip`, `note_shuffled` | — | ready (no tool) |
| D3 charts | `note_forced_tool`, `note_selective`, and `table-fidelity` | `vlm_readout` and `deplot` | `production` |

These states rest on four candidate GPU smokes of the released code on Windows (RTX 5090 Laptop, 24 GB), run
2026-12-08 on 10 train questions each:
- all six arms with `vlm_readout`;
- the two tool arms with `deplot`;
- table fidelity with each backend.

Every row completed, and every model call recorded its picture budget. GPU memory peaked at 17.1 GB. The smokes
check the mechanics only, not accuracy.
| D1 video, D2 photo relations, D4 detail | no-tool arms | — | ready: bundles `team-d1-v1`, `team-d2-v1`, `team-d4-v1`, cut from frozen allocations. D1 has only 154 never-used questions, so its dev set is small and it has no confirmation set; D2 covers the relations the spatial tool measures |
| D2 photo relations | `note_forced_tool`, `note_selective` | `grounding_dino` | `production` from **`team-v1.1`** |
| D4 detail | `note_forced_tool`, `note_selective` | `predicted_box` (crop) | `production` from **`team-v1.1`** |
| D1 video | tool arms | `fixture` | not production: needs Nate's production timeline backend and its own smoke |
| Training: `collect`, `train`, `evaluate` | — | — | **not in this release** (the commands exit 2) |

The authority for every state is the release descriptor, read from its tag:
`git show team-v1.1-descriptor:docs/team/releases/team-v1.1.json` (the earlier card: `team-v1-descriptor`). Only states backed by a smoke of that exact arm
and backend are `production`. **`team-v1.1`** (same domains, forced-arm prompt without "skip") adds the D2 and D4
tool arms; use the newest release for new runs.

## Where to run

| Platform | Who | State |
|---|---|---|
| Windows, local NVIDIA GPU (≥ 24 GB) | YiTong | lock `requirements/locks/team-windows.txt`; smoked |
| Linux / Google Colab, **L4 (24 GB) or A100** | Nate, Elaine, YiTong | lock `requirements/locks/team-linux.txt` (frozen on a Colab L4, Python 3.13.16, 56 pins); smoked on an L4 |
| Colab **T4**, Apple-silicon Mac | — | **not supported**: the 7B helper alone needs about 16 GB in bf16, more than a T4's 15 GB, and there is no CUDA on a Mac |

A platform can run official (`--release`) jobs only if the descriptor lists its execution digest. A platform that
isn't listed can still run `--candidate` practice jobs, which are never eligible for claims.

## Install

1. Get the release code: `git fetch origin --tags`, then `git switch --detach <executable_commit>`. The commit is
   named in the descriptor.
2. Install the **whole platform lock**, which pins every runtime package at its tested version:
   - Windows: `python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements/locks/team-windows.txt`
   - Linux/Colab: `python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements/locks/team-linux.txt`. Colab warns that `google-colab`
     expects other pandas/numpy versions; that is expected and harmless for this runner.
3. Check: `python -m tools.team_run doctor`. `environment.mismatches` must be empty. Any mismatch blocks official
   runs, so don't install or upgrade other packages in this environment afterwards.
4. Models (about 20 GB for the 3B and 7B; DePlot 1.13 GB, only for the `deplot` backend), each download approved by
   YiTong: `python -m tools.team_models fetch --roles student,helper --approved`, then
   `python -m tools.team_models check` (offline).

`requirements/team-core.txt` lists the packages the code imports directly; `requirements/team-ci.txt` is the CPU test
environment GitHub uses. Neither replaces the lock for official runs.

On Colab, use `notebooks/07_team_domain_runner.ipynb`. It keeps the bundle, approvals and run folders on Google
Drive, so a runtime reset never loses an attempt.

## Data, approvals, results

- **Data bundle:** YiTong shares the D3 bundle `team-d3-v1` privately (600 train and 300 dev questions; 300 and 150
  charts; the 318 charts of the 400 historical questions excluded). Check it before use:
  `python -m tools.team_run validate-data --config configs/team/d3_chartqa.json --bundle <path>`. Bundles never go
  into the repository. ChartQA is GPL-3.0.
- **Approvals:** every GPU job needs its own approval record.
  1. Run the job with `--dry-run`. It prints `spec_id` and runs nothing.
  2. Send YiTong the `spec_id`.
  3. YiTong returns `approvals/<id>.json`. That folder is ignored by git.
  4. Run the job with `--approval approvals/<id>.json`.
- **Results:** export prints the submission folder. Stage only that path, on a results branch, as your runbook
  shows. Private predictions go to the storage YiTong names. Never commit them.
- **Release checks:** the central integrator (YiTong) may run `smoke` and `table-fidelity` on any domain.
  Pilots and frozen runs belong to each domain's submitter (`configs/team/owners.json`).

## Your runbook and the contracts

| Page | For |
|---|---|
| [workflow_yitong.md](workflow_yitong.md) | setup PR, shared release, descriptor, D1/D4, central integration |
| [workflow_nate.md](workflow_nate.md) | timeline tool, D2 |
| [workflow_elaine.md](workflow_elaine.md) | D3 no-tool arms, chart-table tool, audit, export |
| [ownership.md](ownership.md) | who owns which file; how branches are checked |
| [chart_table.md](chart_table.md), [timeline.md](timeline.md), [crop.md](crop.md) | tool contracts |
| [rl_protocol.md](rl_protocol.md) | the proposed RL comparison (not run) |
| [../gates/team_tool_pilot_v1.md](../gates/team_tool_pilot_v1.md) | adoption, training and stop rules, fixed before any pilot |
