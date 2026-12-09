# Timeline tool (D1): contract

Owner: Nate (this file, `agent/team/tools/timeline.py`, `tests/test_team_timeline.py`,
`tests/fixtures/team/timeline/`). Starter written centrally for release `team-v1`: it records the interface the
scaffold fixes. Nate owns all changes, including the production backend's description.

**Status in `team-v1`:** the API and a **fixture** backend only (`timeline-v0-fixture`, `production=False`). The
fixture replays events from a test file so everyone can build against the interface; it can never produce a
production result. D1 runs need Nate's production backend, then a candidate smoke and a release readiness entry.

## What the tool does

**Plain version.** The tool lists, in order, what happens in the video up to the moment the question is asked: who
picks up which object, what goes into which container. It never uses frames after that moment. When the video doesn't
show enough, it says "unknown" instead of guessing. Inferred events are marked as inferred, so the note writer knows
the difference between "seen" and "deduced".

**Technical version.**

| Item | Value |
|---|---|
| Input | `PolicyInput` whose frames stop at the cut (later frames are removed by `schema.project`); optional arguments `{"query": "<object to follow>"}`; budget (max events, max model calls) |
| Output | `ToolObservation`, status `ok` \| `unknown` (insufficient evidence) \| `invalid` \| `failed`; `evidence.events = [{"t_ms", "frame_id", "event", "objects", "observed"}]` in time order, at most 24 |
| Rules | every event cites an available frame at or before the cut; events out of order → invalid; events after the cut are dropped; inferred events carry `observed: false` |
| Backends | `fixture` only (`production: false`). A production backend is added as `BACKENDS['<name>'] = dict(production=True, needs=[...])` |
| Failure | an exception becomes a `failed` observation (never retried); a budget, worker or provenance stop ends the attempt with no backup step |
