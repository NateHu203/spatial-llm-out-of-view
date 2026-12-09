# Who owns which file, and how it is checked

Release `team-v1`. Source: YiTong's plan, section 3 (the GitHub logins stay private, in the local
`configs/team/identities.local.json` and the repository variable `TEAM_IDENTITIES`). Bracketed tags such as
[R6] or [v0.6 §4] name the review item that introduced a rule.

Your own runbook (`workflow_<name>.md`) lists exactly the files you may edit and the commands to check a branch.

## Plain version

- One shared toolkit, one list of who owns which file, and a second list of who may submit results for which domain.
- A check compares a branch with the point it branched from and stops edits to someone else's files, renames
  included.
- Three rules close the remaining gaps:
  1. **First install.** The check and its rules don't exist on GitHub yet, so the very first setup PR is reviewed by
     hand by a teammate. Every later PR is checked automatically against the installed rules.
  2. **Rules come from the destination branch** as it is **now**, not from an old copy, and the checker's own code
     comes from there too. Nobody can loosen the rules inside their own PR.
  3. **Changing someone else's file on their behalf** needs a named on-behalf mode listing the owner and the exact
     files. There is no blanket override.
- **What is enforced, honestly:**
  - the required GitHub check plus "1 approval" block merges once YiTong switches them on;
  - "YiTong reviews every member PR" is a team **convention**, not a GitHub rule;
  - the local hook is a convenience.

## Technical version

**Tracked `configs/team/owners.json`** (no usernames) [R6]:

```json
{"schema": "team-owners-v2",
 "default_owner": "yitong",
 "members": {"yitong": {"roles": ["member", "integrator"], "branch_prefixes": ["team/yitong-", "team/shared-"]},
             "nate":   {"roles": ["member"], "branch_prefixes": ["team/nate-"]},
             "elaine": {"roles": ["member"], "branch_prefixes": ["team/elaine-"]}},
 "paths": [["agent/team/tools/timeline.py", "nate"], ["agent/team/tools/spatial.py", "nate"],
           ["tests/test_team_timeline.py", "nate"], ["tests/test_team_spatial.py", "nate"],
           ["tests/fixtures/team/timeline/", "nate"], ["tests/fixtures/team/spatial/", "nate"],
           ["docs/team/timeline.md", "nate"], ["results/team_2026_12_09/nate/", "nate"],
           ["agent/team/tools/chart_table.py", "elaine"], ["tests/test_team_chart_table.py", "elaine"],
           ["tests/fixtures/team/chart_table/", "elaine"], ["docs/team/chart_table.md", "elaine"],
           ["results/team_2026_12_09/elaine/", "elaine"], ["results/team_2026_12_09/yitong/", "yitong"]],
 "domains": {"d1": {"submitters": ["yitong"], "tools": {"timeline": "nate"}},
             "timeline": {"submitters": ["nate"], "kind": "tool_diagnostic"},
             "d2": {"submitters": ["nate"], "tools": {"spatial": "nate"}},
             "d3": {"submitters": ["elaine"], "tools": {"chart_table": "elaine"}},
             "d4": {"submitters": ["yitong"], "tools": {"crop": "yitong"}},
             "central": {"submitters": ["yitong"], "kind": "central_replay", "requires_source_run": true}}}
```

- **Two pattern forms only:** an exact file, or a directory prefix ending in `/`. Anything else goes to
  `default_owner`.
- **Matching:** case-sensitive and root-anchored. Tests cover unknown future paths, nested names, case variants and
  renames.
- **Elaine's tool ownership:** option A is confirmed, so `chart_table` files and D3's tool belong to Elaine (above). `crop` and D4 stay with YiTong. A test checks that the file map and the domain map agree.

**Identities without publishing usernames [R6].** The guard needs a member → GitHub login map. It never goes into a
tracked file:
- **locally:** `configs/team/identities.local.json` (gitignored);
- **in CI:** a repository Actions **variable** `TEAM_IDENTITIES` (Settings → Secrets and variables → Actions →
  Variables), visible to repository collaborators but not committed.

A missing map gives the guard status `incomplete: identities not configured`, which is **non-passing**.
CODEOWNERS is **not generated**, because it would publish the logins in the repository; review routing is done by
the convention in §3.1.

**Checker modes [R4, R5]:**

| Mode | Use | Rule |
|---|---|---|
| `setup` | only the first PR, which adds `owners.json`, `tools/check_ownership.py` and the workflow | no automatic pass: the CI job prints `manual-setup-review-required`. A teammate reviews by hand and YiTong merges. After the merge, YiTong makes `ownership` a required check. If the base commit later **lacks** the policy (accidental deletion), the checker fails; it never falls back to setup |
| `member` | normal member PRs | diff = `git diff -z --name-status -M merge-base(base_sha, head_sha) head_sha`; every old and new path must be owned by the member; the branch prefix must match; in CI the PR author's login must match `TEAM_IDENTITIES` |
| `integrator` | YiTong on `team/shared-*` | may add files owned by others (starters) and change shared files; may not modify or delete an **existing** member-owned file |
| `on-behalf` | YiTong applying a member's patch to **that member's own files** | `--on-behalf nate --paths <list>`; allowed only for paths owned by the named member; anything outside the list fails. The pre-commit (staged) check validates paths and the named member only. The `Co-authored-by` trailer is checked **after** the commit exists (`--mode on-behalf --head HEAD`). A teammate's patch to a **shared** file is applied by YiTong in `integrator` mode [v0.6 §4] |
| `staged` | before committing | `--staged --mode member|integrator|on-behalf ...`: the same rules on `git diff --cached`. Run it **after** `git add` of the exact files; an empty index is reported as "nothing staged", not "ok" [v0.6 §4] |

- **Trusted policy and checker:**
  - CI checks out the PR's current **base SHA** (`github.event.pull_request.base.sha`) into `trusted/`;
  - it runs `python trusted/tools/check_ownership.py` with `--policy trusted/configs/team/owners.json`;
  - the candidate checkout is only read as data (`git diff`), so its modules are never imported;
  - the policy commit SHA is printed in the result.
- **Freshness [v0.6 §4]:** a `synchronize` event follows head updates only, and a plain re-run keeps the old event's
  base SHA. So "Require branches to be up to date before merging" is **part of the setup** (YiTong switches it on with
  the required checks). Any base change then forces the PR to be updated, which runs a new check against the new base
  policy.
- **Tests** run unprivileged on the PR merge ref (`refs/pull/N/merge`), so the prospective merge is what is tested.
  Ownership uses the explicit head and base SHAs.
- **Local hook** (opt-in) [R5]:
  - for each pushed ref, it checks `merge-base(origin/evidence-pipeline, local_sha)..local_sha`, which is the same
    scope as the PR, not an incremental diff;
  - deleted refs are skipped;
  - a non-fast-forward push is checked the same way;
  - with no `origin/evidence-pipeline`, it fails with `fetch first`.
- **Stable check names** [R6]: the workflow `team-cpu.yml` has two jobs with fixed names, `tests` and `ownership`.
  Those are the names YiTong selects in branch protection.
  - **Current protection state:** **unknown, to verify** (nobody has inspected it).
  - **Admin bypass:** a written note doesn't grant permission. If YiTong's account can bypass, the exception is
    "only with a note in the PR, and never bypassing `tests`".
