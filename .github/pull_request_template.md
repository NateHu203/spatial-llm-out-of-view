## What this PR does

<!-- One or two plain sentences. -->

## Kind (pick one)

- [ ] Setup (policy/checker/CI; reviewed by hand)
- [ ] Shared code (integrator)
- [ ] Member tool code
- [ ] Results only (`results/team_2026_12_09/<member>/...` and nothing else)
- [ ] Release descriptor

## Identity

- Release (`team-v1`, or `candidate:<digest>` for development runs):
- Executable commit the runs used:
- Run ids (one per exported attempt):
- Comparison manifest, if results from several attempts are compared:

## Checks

- [ ] `python -m pytest tests -q` passes (paste the last line)
- [ ] `python tools/check_ownership.py --staged ...` was run after `git add` (paste the JSON line)
- [ ] No data, weights, credentials, approvals or private notes are staged
- [ ] Missing or unavailable arms are listed below, not left out silently

## Missing / unavailable arms and known problems

## Private artifacts (path, bytes, SHA-256; never in Git)
