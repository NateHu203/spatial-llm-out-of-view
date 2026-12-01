# Pilot: can a strong model answer these questions by itself? (2026-11-30, video extended 2026-12-01)

**Why.** We want to use a strong model to find out what the 3B model is missing. That only makes sense on questions
the strong model gets right itself. This is a small first look: 20 questions per set, two Claude models; video was then extended to 100 questions for
Sonnet. Every run is listed in `RUNS.md`.

**Setup.** Claude Haiku 5.5 and Claude Sonnet 5.5, asked through `claude -p` on a subscription account
(`src/api_twin_eval.py: ask_claude_cli`): our own one-line system prompt, no tools, images sent inline, the model's
default thinking left on. Each model sees what the 3B saw in E6a: the same question wording, 16 video frames (long side
448) or the picture at E6a's size limit. Nothing is trained.

| Question set | Haiku 5.5 | Sonnet 5.5 | 3B alone (E6a/E6d, 400 questions) | 7B alone (400) | Guessing |
|---|---|---|---|---|---|
| Twin test, eval9, first 10 pairs (22 questions) | 13.6 [0, 25] | 18.2 [0, 33] | 4.9 (695 questions) | not run | 25 |
| Video, Perception Test (Haiku 20, Sonnet 100) | 55 [35, 75] | **74 [64, 82]** | 43.0 | 42.5 | 33 |
| Photo, VSR (20) | 60 [40, 80] | 80 [60, 95] | 86.5 | 89.8 | 50 |
| Chart, ChartQA (20) | 75 [55, 95] | 80 [60, 95] | 74.2 | 79.8 | – |
| Small detail, Visual CoT GQA (20), exact match | 20 [5, 40] | 20 [5, 40] | 41.0 | 41.8 | – |
| same, reference words contained in the reply | 25 | 40 | – | – | – |

Ranges are 95% from resampling questions (pairs for the twin test).

**Reading (20 questions per cell; treat as a first look, not a result).**
- Real video is the one set where a Claude model is clearly ahead of both Qwen models: Sonnet 74% on 100 questions
  (80% on the first 20) against 43%. So Sonnet can serve as the reference model there.
- On the twin test both Claude models are at or below guessing, like the other large models we tested
  (`results/api_larger_models/`). No strong reference exists for it; the exact tracks already play that role.
- On photos and charts Sonnet is level with the 7B, not above it. There is little a stronger model could teach here.
- Small details: the score is low mostly because of the scoring. The references are single GQA words ("man",
  "belt"); a true longer reply ("the man on the rooftop") fails exact match, and several references are one of many
  valid answers ("What is the lady wearing?" → "pants"). The 3B scores higher because it tends to reply with one
  common word. This set does not measure what we need.

**Limits.**
- 20 questions per set (22 for the twin test), except Sonnet on video (100). The 20-question ranges are 35 to 40
  points wide.
- The 3B and 7B numbers are from the 400-question runs, not from these same 20 questions, so the columns are not a
  paired comparison. The 20 are the first 20 scoring items produced by E6a's selection code and seed, copied into
  `src/strong_pilot.py`; they were not checked against the item files of the original E6a run.
- Thinking was on (twin test: about 750 thinking tokens per question; video: about 330 for Sonnet, 560 for Haiku).
- For open answers the instruction "Reply with only the final answer, nothing else." was added after a first run in
  which the model wrote out its working; the chart and small-detail numbers are from the second run. Bold option
  letters (`**A**`) are parsed as answers; the first version of the parser missed them.
- 248 calls on 11-30 (about $1.59 at list prices) and 180 on 12-01 (about $4.42: 80 answers, 100 notes). All were
  charged to the subscription, not paid per call.

## Notes written by Sonnet for the 100 video questions (2026-12-01)

For the next step (which kind of information fixes the 3B's answer), Sonnet wrote the same reading of each video at
three levels of processing, in one reply, plus its answer. The 3B has not been run on them yet (no GPU on this
machine), so this section only describes the notes.

| Level | What it holds | Limit asked | Median words (max) |
|---|---|---|---|
| `observations` | only what is visible, frame by frame; nothing about hidden objects, no conclusion | 80 | 67 (96) |
| `timeline` | what happened to the asked objects in order, including where they are while hidden; no answer | 50 | 40 (56) |
| `fact` | the one fact that decides the question, as a plain statement; no option letter | 25 | 22 (37) |

- Format: 100 of 100 replies have all four labelled lines. No `fact` names an option letter (checked by pattern).
  The word limits were exceeded in some replies (see the maxima); nothing was cut.
- The answer inside the note reply is right on 70 of 100; Sonnet answering with the plain E6a question is right on
  74. The two runs give the same answer on 84, and both are right on 65: those 65 are the questions to use for
  the diagnosis, since there the reference model's reading is right both times.

| Question type (a question can have several) | n | Plain answer right % | Note's answer right % |
|---|---|---|---|
| object permanence | 43 | 72 | 67 |
| occlusion | 43 | 72 | 67 |
| containment | 32 | 69 | 62 |
| change detection | 25 | 84 | 84 |

## Qwen3-VL-8B reading Sonnet's notes (hosted model, 2026-12-01)

A quick look while the 3B run was still going on a slow GPU. The student here is **Qwen3-VL-8B through OpenRouter, not
our 3B**: a newer and larger model, given the 16 frames as 16 images, its answer read from the reply text. All 100
questions; ranges from resampling videos.

| What the 8B gets | Right % | Minus the question alone |
|---|---|---|
| frames + question | 54.0 [44.6, 63.6] | |
| frames + `observations` note | 63.0 | +9.0 [-1.0, +19.2] |
| frames + `timeline` note | 69.0 | **+15.0 [+6.0, +24.2]** |
| frames + `fact` note | 68.0 | **+14.0 [+4.0, +24.0]** |
| frames + `fact` note of another video | 52.0 | -2.0 [-10.0, +5.9] |
| `fact` note, no frames | 68.0 | +14.0 [+3.0, +25.3] |
| `timeline` note, no frames | 65.0 or more (10 replies without an answer) | +11.0 [+0.0, +22.0] |
| `observations` note, no frames | 56.0 or more (13 replies without an answer) | +2.0 [-9.0, +12.9] |

- `fact` passes both parts of the rule fixed before the run (above the question alone, and above its shuffled note:
  +16.0 [+5.1, +27.0]).
- `timeline` is as good as `fact` although it does not state the conclusion. Its shuffled control was not finished
  (the API credit ran out after 14 of 100), so by the rule it is not yet established. `observations` is not: its range
  includes 0.
- **The 8B mostly reads the note; the frames add little.** With the `fact` note it scores 68.0 with the frames and
  68.0 without them; with the `timeline` note 69.0 and at least 65.0.
- A wrong note hurts: on the 35 questions where Sonnet was not right in both runs, `fact` takes the 8B from 40.0% to
  28.6% (8 answers broken, 4 fixed). On the other 65 it goes from 61.5% to 89.2% with no answer broken.
- With the `timeline` note the 8B (69%) is within reach of Sonnet answering alone (74%).

**Correction (same day).** The first version of this section said the notes without the frames do not help (48 to
56%). That was wrong. Without frames the 8B often starts to reason in text instead of giving a letter, and the reply
was cut at 8 tokens: 84 of 300 no-frame replies had no answer and were counted as wrong. Those 84 were asked again
with room for 220 tokens and the final letter was read; 24 still end without an answer (counted as wrong, hence "or
more" above). Among the replies that do give an answer, the no-frame scores are 68.7 (`fact`), 72.2 (`timeline`) and
64.4 (`observations`). The arms with frames were not affected: all 500 of their replies were read.

Limits: one model, one run, 100 questions; not the 3B; `timeline:shuf` and `obs:shuf` missing; the no-frame arms mix
two reply lengths; cost $0.28 of API credit. Files: `d1_student_api_qwen3_vl_8b.json` (every answer),
`..._report.md` (all three tables).

## Where Sonnet is wrong on video (read on 2026-12-01, no new calls)

The 26 questions Sonnet got wrong with the plain question, by kind of question:

| Kind of question | n | Sonnet right (plain) | Right (answer in the note) |
|---|---|---|---|
| Cup game: where is the hidden object at the end | 22 | 13 (59%) | 14 |
| Counting objects put into / taken out of a bag | 20 | 12 (60%) | 12 |
| Was the hidden object moved while covered | 16 | 13 (81%) | 12 |
| What changed while the camera looked away | 17 | 13 (76%) | 14 |
| Everything else | 25 | 23 (92%) | 23 |

- The two weak kinds both need every event to be seen: following one cup through several swaps, and counting each
  object as it goes in. With 16 frames per video some events fall between frames. The counting errors go both ways
  (4 too low, 4 too high), so this is not one fixed bias.
- Two disputed-looking cases were checked against the 16 frames (`video_4265`: "taken out" answered 2, reference 0;
  `video_8158`: "moved while covered" answered yes, reference no). In both the reference is right and Sonnet is
  wrong: it counted objects left outside the bag as taken out, and it read hands near the cups as moving them.
  Unlike the photo set, the labels here look reliable (2 cases only).
- When the note itself says it is unsure ("best guess", "hard to track", "never shown", and similar words in the
  `fact` or `timeline` line), it is usually wrong: 2 of 10 right, against 68 of 90 for the other notes. The word list
  was written after reading the errors, so this needs a check on new questions before it is used for anything.

**Not done yet.** Feeding each level to the 3B (alone, and after training it to read notes), with a shuffled-note
control. The untrained part is written and waits for a GPU: `src/notes_to_student.py`, run from
`notebooks/08_colab_notes_to_student.ipynb`. Its model path has not been executed yet (no GPU here); only the note
pairing, the prompt text and the report were checked, the report on synthetic answers.

**Also written, not run:** `src/segment_notes.py`, a harness with no larger model. The 3B looks at the same 16 frames
in four pieces, writes one line per piece, and answers with its four lines (controls: one note from all 16 frames,
notes without the frames, another video's notes). It is worth running only if a note below the `fact` level helps the
3B in the run above. Section 5b of the notebook runs it. The final comparison must be reported on all 100 questions, not only on the 65.

**Files.** `<set>_claude_<model>.jsonl`: one row per question with the reply, the parsed answer, time and tokens.
`d1_notes_sonnet.jsonl`: the three-level notes with the full reply.
`items_<set>_first20.json` (`items_d1_first100.json` for video): the questions. `twin_claude_<model>_summary.json`, `pilot_summary.json`: the tables.

**Run again** (from `src/`; needs numpy, pillow, requests, pyarrow, av; downloads about 125 MB of question files and
reads about 0.5 GB out of the two large remote archives):

    python strong_pilot.py prepare --n 20
    python strong_pilot.py run --model sonnet --n 20
    python strong_pilot.py prepare --n 100 --domains d1 && python strong_pilot.py run --model sonnet --n 100 --domains d1
    python strong_pilot.py notes --model sonnet --n 100
    python api_twin_eval.py --backend claude_cli --model sonnet --limit_pairs 10
