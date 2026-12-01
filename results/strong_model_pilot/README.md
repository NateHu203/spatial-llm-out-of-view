# Pilot: can a strong model answer these questions by itself? (2026-11-30)

**Why.** We want to use a strong model to find out what the 3B model is missing. That only makes sense on questions
the strong model gets right itself. This is a small first look: 20 questions per set, two Claude models.

**Setup.** Claude Haiku 5.5 and Claude Sonnet 5.5, asked through `claude -p` on a subscription account
(`src/api_twin_eval.py: ask_claude_cli`): our own one-line system prompt, no tools, images sent inline, the model's
default thinking left on. Each model sees what the 3B saw in E6a: the same question wording, 16 video frames (long side
448) or the picture at E6a's size limit. Nothing is trained.

| Question set | Haiku 5.5 | Sonnet 5.5 | 3B alone (E6a/E6d, 400 questions) | 7B alone (400) | Guessing |
|---|---|---|---|---|---|
| Twin test, eval9, first 10 pairs (22 questions) | 13.6 [0, 25] | 18.2 [0, 33] | 4.9 (695 questions) | not run | 25 |
| Video, Perception Test (20) | 55 [35, 75] | **80 [60, 95]** | 43.0 | 42.5 | 33 |
| Photo, VSR (20) | 60 [40, 80] | 80 [60, 95] | 86.5 | 89.8 | 50 |
| Chart, ChartQA (20) | 75 [55, 95] | 80 [60, 95] | 74.2 | 79.8 | – |
| Small detail, Visual CoT GQA (20), exact match | 20 [5, 40] | 20 [5, 40] | 41.0 | 41.8 | – |
| same, reference words contained in the reply | 25 | 40 | – | – | – |

Ranges are 95% from resampling questions (pairs for the twin test).

**Reading (20 questions per cell; treat as a first look, not a result).**
- Real video is the one set where a Claude model is clearly ahead of both Qwen models: Sonnet 80% against 43%. So
  Sonnet can serve as the reference model there.
- On the twin test both Claude models are at or below guessing, like the other large models we tested
  (`results/api_larger_models/`). No strong reference exists for it; the exact tracks already play that role.
- On photos and charts Sonnet is level with the 7B, not above it. There is little a stronger model could teach here.
- Small details: the score is low mostly because of the scoring. The references are single GQA words ("man",
  "belt"); a true longer reply ("the man on the rooftop") fails exact match, and several references are one of many
  valid answers ("What is the lady wearing?" → "pants"). The 3B scores higher because it tends to reply with one
  common word. This set does not measure what we need.

**Limits.**
- 20 questions per set (22 for the twin test). Every range is 35 to 40 points wide.
- The 3B and 7B numbers are from the 400-question runs, not from these same 20 questions, so the columns are not a
  paired comparison. The 20 are the first 20 scoring items produced by E6a's selection code and seed, copied into
  `src/strong_pilot.py`; they were not checked against the item files of the original E6a run.
- Thinking was on (twin test: about 750 thinking tokens per question; video: about 330 for Sonnet, 560 for Haiku).
- For open answers the instruction "Reply with only the final answer, nothing else." was added after a first run in
  which the model wrote out its working; the chart and small-detail numbers are from the second run. Bold option
  letters (`**A**`) are parsed as answers; the first version of the parser missed them.
- 248 calls in all; about $1.59 at list prices (charged to the subscription, not paid per call).

**Files.** `<set>_claude_<model>.jsonl`: one row per question with the reply, the parsed answer, time and tokens.
`items_<set>_first20.json`: the questions. `twin_claude_<model>_summary.json`, `pilot_summary.json`: the tables.

**Run again** (from `src/`; needs numpy, pillow, requests, pyarrow, av; downloads about 125 MB of question files and
reads about 0.5 GB out of the two large remote archives):

    python strong_pilot.py prepare --n 20
    python strong_pilot.py run --model sonnet --n 20
    python api_twin_eval.py --backend claude_cli --model sonnet --limit_pairs 10
