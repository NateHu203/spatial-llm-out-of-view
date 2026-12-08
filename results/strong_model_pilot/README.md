# Pilot: can a strong model answer these questions by itself? (2026-11-30, video extended 2026-12-01)

**Why.** We want to use a strong model to find out what the 3B model is missing. That only makes sense on questions
the strong model gets right itself. First a 20-question look per set with two Claude models (11-30); then 100 questions per set for Sonnet, with a
hosted Qwen3-VL-8B on the same questions for a paired comparison (12-01). Every run is listed in `RUNS.md`.

**Setup.** Claude Haiku 5.5 and Claude Sonnet 5.5, asked through `claude -p` on a subscription account
(`src/api_twin_eval.py: ask_claude_cli`): our own one-line system prompt, no tools, images sent inline, the model's
default thinking left on. Each model sees what the 3B saw in E6a: the same question wording, 16 video frames (long side
448) or the picture at E6a's size limit. Nothing is trained.

| Question set | Sonnet 5.5 | Qwen3-VL-8B, same questions | Sonnet minus 8B (paired) | 3B alone (E6a/E6d, 400 other-sample questions) | 7B alone (400) | Guessing |
|---|---|---|---|---|---|---|
| Video, Perception Test (100) | **74 [64, 82]** | 54 [44, 64] | **+20 [+8, +31]** | 43.0 | 42.5 | 33 |
| Photo, VSR (100) | 88 [81, 94] | 90 [84, 95] | -2 [-9, +5] | 86.5 | 89.8 | 50 |
| Chart, ChartQA (100) | 78 [70, 86] | 69 [60, 78] | +9 [0, +18] | 74.2 | 79.8 | – |
| Small detail, Visual CoT GQA (100), exact match | 34 [25, 43] | 48 [39, 58] | -14 [-23, -4] | 41.0 | 41.8 | – |
| same, reference words contained in the reply | 47 | 48 | -1 [-10, +8] | – | – | – |
| Twin test, eval9, first 40 pairs (82 questions) | 15.9 [8.6, 22.9] | not run | | 4.9 (695 questions) | not run | 25 |

Ranges are 95% from resampling questions (pairs for the twin test). Haiku 5.5 was run on the first 20 questions of
each set only (video 55, photo 60, chart 75, small detail 20; twin test 13.6 on 22 questions).

**Reading.**
- **Real video is the one set where the strong model is clearly ahead.** Sonnet 74% against 54% for the 8B on the
  same 100 questions (+20 [+8, +31]) and about 43% for the 3B and 7B. Sonnet can serve as the reference model there.
- **Photos: a tie near the top of what the set allows.** Sonnet 88, the 8B 90, the 7B 89.8, the 3B 86.5. The first
  20-question look (Sonnet 80) was noise. Sonnet has no yes/no bias (it says Yes on 51%; right on 90% of the true
  statements and 86% of the false ones). Of its 12 errors, 5 are also errors of the 8B, and several references are
  debatable (a pizza held beside a dog's face counted as "above the dog").
- **Charts:** Sonnet 78, level with the 7B (79.8) and 9 points above the 8B, with a range that touches 0.
- **Small details: the exact-match score measures answer style.** The references are single GQA words. Sonnet's longer
  true replies fail exact match (34); counting a reply that contains the reference words, Sonnet and the 8B are level
  (47 and 48). The 8B's exact and word-match scores are the same because it replies with single words.
- **Twin test:** Sonnet 15.9% on 82 questions, below guessing, like the other large models on the same 40 pairs
  (Qwen2.5-VL-72B 1.2, Qwen3-VL-235B 8.5, GPT-6.2 Sol 34.1; `results/api_larger_models/`).

**Limits.**
- 100 questions per set for Sonnet and the 8B (82 for the twin test): ranges are still 15 to 20 points wide.
- The 3B and 7B numbers are from the 400-question runs, not from these same 100 questions, so those two columns are
  not a paired comparison. The 100 are the first 100 scoring items produced by E6a's selection code and seed, copied
  into `src/strong_pilot.py`; they were not checked against the item files of the original E6a run.
- The 8B is a hosted Qwen3-VL-8B (OpenRouter), not a model of ours; video goes in as 16 separate images.
- Thinking was on (twin test: about 750 thinking tokens per question; video: about 330 for Sonnet, 560 for Haiku).
- For open answers the instruction "Reply with only the final answer, nothing else." was added after a first run in
  which the model wrote out its working; the chart and small-detail numbers are from the second run. Bold option
  letters (`**A**`) are parsed as answers; the first version of the parser missed them.
- 248 calls on 11-30 (about $1.59 at list prices) and 180 on 12-01 (about $4.42: 80 answers, 100 notes). All were
  charged to the subscription, not paid per call.

## Sonnet's 12 photo errors, looked at one by one (2026-12-01, no new calls)

Judged from the photos by the assistant that ran these experiments (a Claude model, so possibly inclined to read a
picture the way Sonnet does; a person should look at them too). Images: `workspace/pilot/d2/img/`.

| # | Statement (reference) | Sonnet | 8B | What the photo shows | Verdict |
|---|---|---|---|---|---|
| 1 | The pizza is above the dog (true) | false | right | pizza held beside the dog's face, at eye level | debatable |
| 2 | The banana is at the right side of the person (true) | false | wrong | baby holds the banana to its mouth, in the middle | debatable |
| 3 | The cup is behind the cake (false) | true | wrong | cup to the left of the cake and a little farther from the camera | debatable |
| 4 | The person is on top of the bed (true) | false | right | person lying on the bed under a blanket | **Sonnet wrong** |
| 5 | The bus is behind the dining table (true) | false | right | a vehicle with dealer lettering behind the window, behind the table | Sonnet wrong if the vehicle counts as a bus |
| 6 | The person is at the left side of the sink (false) | true | wrong | an arm reaches in from the upper left, above the sink | debatable |
| 7 | The bird is above the book (false) | true | wrong | bird on a hand in front; books on shelves in the dark background | debatable |
| 8 | The dining table is at the right side of the teddy bear (false) | true | right | teddy on a doll's lap at the table's left edge; the table extends to its right | debatable |
| 9 | The fire hydrant is below the tv (true) | false | right | a smashed TV sits on top of the hydrant | **Sonnet wrong** |
| 10 | The dog is beneath the cat (false) | true | right | two photos stacked: the dog's on top, the cat's below | **Sonnet wrong** |
| 11 | The cat is inside the suitcase (false) | true | wrong | cat lying on an open suitcase | debatable |
| 12 | The person is behind the cow (false) | true | right | person standing beside the cow, holding its halter | Sonnet probably wrong |

Count: 3 clear Sonnet errors, 2 probable, 7 where the reference is one of two defensible readings. So on these 100
photo questions roughly 5 errors are Sonnet's own and about 7 sit at the level of label ambiguity; a score near 90 is
close to what this set can show. The 3 clear errors are simple ones, so Sonnet is not flawless here either.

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

## The 3B reading Sonnet's notes (our model, Colab T4, 2026-12-01)

This is the run the notes were written for: **Qwen2.5-VL-3B, untrained**, 16 frames as one video, answer from the
option logits, as in E6a (`src/notes_to_student.py run`). All 100 questions; ranges from resampling videos.

| What the 3B gets | Right % | Minus the question alone | Minus the same note of another video |
|---|---|---|---|
| frames + question | 36.0 [26.5, 45.5] | | |
| frames + `observations` note | 48.0 | +12.0 [+2.0, +22.4] | +10.0 [-2.0, +21.6] |
| frames + `timeline` note | 57.0 | **+21.0 [+9.6, +32.7]** | **+15.0 [+3.0, +27.3]** |
| frames + `fact` note | 58.0 | **+22.0 [+11.2, +32.4]** | **+19.0 [+7.8, +30.6]** |
| `observations` / `timeline` / `fact` note, no frames | 46.0 / 58.0 / 66.0 | +10.0 / +22.0 / +30.0 | |

- By the rule fixed before the run, `timeline` and `fact` help and `observations` does not (its range against the
  shuffled note includes 0). **The lowest level that helps the 3B is the timeline: the same result as for the 8B.**
- With a timeline note the 3B scores 57%, against 36% alone on these questions (43.0% alone and 42.5% for the 7B in
  E6a's 400-question runs, 54% for the hosted 8B alone on these same 100).
- The 3B reads the note; the frames do not add to it. With the `fact` note it is better without the frames (66.0) than
  with them (58.0).
- A wrong note does not help: on the 35 questions Sonnet missed, no arm is above the question alone (34.3%). On the 65
  it got right in both runs, the `fact` note alone takes the 3B to 86.2% with no answer broken.
- The 3B alone is 36% here and 43.0% in E6a. Both ranges overlap ([26.5, 45.5] on 100 questions); the 100 are a part
  of E6a's 300 scoring questions as far as the copied selection code reproduces them.

- Paired with the hosted 8B on the same 100 questions: the 3B alone is 18 points below the 8B alone
  (-18.0 [-28.7, -7.1]); the 3B with the timeline note is level with it (+3.0 [-7.1, +13.1]). So the note closes the
  gap to the larger small model; it does not establish that the 3B passes it.

Limits: one run, 100 questions, an untrained student. Files: `d1_student_3b.json` (every answer, downloaded from the
Colab run) and `d1_student_3b_report.md`; the tables recomputed from the JSON on another machine are identical.

### The shuffled control without same-question videos (2026-12-08, no new calls)

Many Perception Test videos share one question text. For 17 of the 100 questions the control note came from another
video with the same question, so that note is about the right kind of event and is not an unrelated note. The table
keeps the other 83 (`src/notes_to_student.py clean`). This subset was chosen after seeing the results.

| Level, 83 questions | 3B right % | 3B minus none | 3B minus its shuffled note | 8B right % | 8B minus none | 8B minus its shuffled note |
|---|---|---|---|---|---|---|
| none | 38.6 | | | 55.4 | | |
| `observations` | 51.8 | +13.3 [+1.2, +25.3] | +14.5 [+2.4, +27.1] | 62.7 | +7.2 [-3.7, +18.1] | +7.2 [-3.7, +18.1] |
| `timeline` | 57.8 | +19.3 [+6.1, +31.7] | +15.7 [+3.5, +28.0] | 68.7 | +13.3 [+3.6, +22.9] | +15.7 [+3.7, +27.1] |
| `fact` | 61.4 | +22.9 [+11.0, +34.5] | +19.3 [+7.1, +31.7] | 69.9 | +14.5 [+3.6, +25.3] | +14.5 [+2.4, +26.5] |

- `timeline` and `fact` pass the rule on the 83 as on the 100, for both students.
- **For the 3B, `observations` also passes on the 83** (both lower bounds above 0, by about 1 to 2 points). On all 100
  it did not (+10.0 [-2.0, +21.6] against its shuffled note). So "the lowest level that helps the 3B is the timeline"
  rests on the 17 same-question controls and is not robust; what holds in both analyses is that the gain grows from
  `observations` (+13) to `timeline` (+19) to `fact` (+23), with overlapping ranges.
- For the 8B, `observations` does not pass in either analysis.
- On the 83, a shuffled note leaves both students where they were (3B: -1.2, +3.6, +3.6; 8B: 0.0, -2.4, 0.0). The
  +6 for the 3B's shuffled timeline on all 100 came mostly from the 17 same-question controls (23.5% to 41.2% there,
  range [-11.8, +47.1]).

## Qwen3-VL-8B reading Sonnet's notes (hosted model, 2026-12-01)

A quick look while the 3B run was still going on a slow GPU. The student here is **Qwen3-VL-8B through OpenRouter, not
our 3B**: a newer and larger model, given the 16 frames as 16 images, its answer read from the reply text. All 100
questions; ranges from resampling videos.

| What the 8B gets | Right % | Minus the question alone |
|---|---|---|
| frames + question | 54.0 [44.6, 63.6] | |
| frames + `observations` note | 63.0 | +9.0 [-1.0, +19.2] |
| frames + `observations` note of another video | 56.0 | +2.0 [-6.0, +10.0] |
| frames + `timeline` note | 69.0 | **+15.0 [+6.0, +24.2]** |
| frames + `timeline` note of another video | 50.0 | -4.0 [-13.7, +5.9] |
| frames + `fact` note | 68.0 | **+14.0 [+4.0, +24.0]** |
| frames + `fact` note of another video | 52.0 | -2.0 [-10.0, +5.9] |
| `fact` note, no frames | 68.0 | +14.0 [+3.0, +25.3] |
| `timeline` note, no frames | 65.0 or more (10 replies without an answer) | +11.0 [+0.0, +22.0] |
| `observations` note, no frames | 56.0 or more (13 replies without an answer) | +2.0 [-9.0, +12.9] |

- `fact` passes both parts of the rule fixed before the run (above the question alone, and above its shuffled note:
  +16.0 [+5.1, +27.0]).
- `timeline` passes both parts too (over its shuffled note: +19.0 [+7.1, +30.4]) and is as good as `fact`, although
  it does not state the conclusion. `observations` does not pass: +9.0 [-1.0, +19.2] over the question alone and
  +7.0 [-3.0, +17.0] over its shuffled note. So the lowest level that helps the 8B is the timeline.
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

Limits: one model, one run, 100 questions; not the 3B; the no-frame arms mix two reply lengths; $0.37 of API credit
for this table (the two remaining shuffled controls were added after more credit was bought). Files: `d1_student_api_qwen3_vl_8b.json` (every answer),
`..._report.md` (all three tables).

## The 8B writing its own notes (hosted model, 2026-12-01): it does not work

Same 100 video questions, same 16 frames, no larger model: the 8B writes the note itself, then answers with it
(`src/segment_notes.py api`).

| What the 8B gets | Right % | Minus the question alone |
|---|---|---|
| frames + question | 54.0 | |
| + its own note written from all 16 frames (`whole`) | 53.0 | -1.0 [-11.0, +9.0] |
| + its own four notes, one per 4 frames (`seg`) | 39.0 | **-15.0 [-26.5, -4.0]** |
| + another video's four notes (`seg:shuf`) | 51.0 | -3.0 [-12.2, +6.1] |
| its own four notes, no frames | 32.0 (16 replies without an answer) | -22.0 |
| for comparison: + Sonnet's `timeline` note | 69.0 | +15.0 [+6.0, +24.2] |

- Its own single note changes nothing; its own notes written piece by piece make it worse, and worse than another
  video's notes (-12.0 [-22.1, -2.0]). So it trusts its notes, and they mislead it.
- By kind of question (right out of n; question alone / own pieces / Sonnet's timeline): changes while the camera
  looked away 12 / 4 / 16 of 17; moved while covered 13 / 5 / 13 of 16; counting 5 / 6 / 11 of 20; cup game
  8 / 9 / 10 of 22; other 16 / 15 / 19 of 25.
- Why, from reading the notes: within 4 frames usually nothing moves, so each piece's note says "objects remain
  stationary", and the change that happened between pieces is never written down. Sonnet's timeline states exactly
  that comparison ("the spoon sits in the pot before the camera looks away; it is not on the table after").
- Checked that this is the notes and not a fault in the procedure: every piece has its own 4 frames; the single
  note from all 16 frames and another video's notes both leave the score where it was (53 and 51), so adding a note
  does not by itself break the answer; 336 of the 400 piece notes say that nothing moved; on the 17 "what changed
  while the camera looked away" count questions the 8B answers "0" on 9 with its piece notes and on 3 without them,
  and 0 is never the reference.
- Reading: what helps is a correct account of what happened to the objects over time, and the 8B cannot write that
  account itself with these prompts. One prompt design, one run; a different way of writing the notes (for example
  comparing the first and last frames directly) was not tried.

Cost: $0.28 of API credit. Files: `d1_segment_notes_api_qwen3_vl_8b.json` (the notes and every answer), `..._report.md`.

## Seeing or connecting: who writes what was seen, who connects it (hosted 8B answers, 2026-12-08)

A timeline takes two steps: write down what is in the frames, then connect it over time. Each step was done by Sonnet
or by the hosted Qwen3-VL-8B, in all four combinations, and the 8B answered with the frames and the resulting timeline
(`src/see_link.py`; the reading rule is in the file and was fixed before the run). "Sees" is the `observations` line
of that model's three-level note; "connects" is a text-only call that gets the question, its options and those
observations, and no frames. Perception Test video, 3 options, chance 33%; 98 of the 100 questions (for 2 the 8B's
own note had no timeline line). `none`, Sonnet's direct timeline and the timeline of another video are from runs 13
and 18 on the same questions.

| Timeline the 8B answers with (sees > connects) | Right % | Minus no note | Minus timeline of another video |
|---|---|---|---|
| no note | 55.1 [45.5, 64.9] | | |
| Sonnet's timeline of another video | 51.0 | -4.1 [-14.0, +5.2] | |
| Sonnet's timeline, written from the frames | 70.4 | +15.3 [+6.1, +24.7] | +19.4 [+7.3, +31.3] |
| Sonnet > Sonnet | 69.4 | **+14.3 [+4.1, +24.5]** | **+18.4 [+7.2, +29.6]** |
| Sonnet > 8B | 57.1 | +2.0 [-8.1, +12.0] | +6.1 [-5.1, +17.3] |
| 8B > Sonnet | 48.0 | -7.1 [-17.7, +4.0] | -3.1 [-14.6, +9.2] |
| 8B > 8B | 50.0 | -5.1 [-15.3, +5.1] | -1.0 [-12.9, +11.1] |
| the 8B's timeline, written from the frames | 50.0 | -5.1 [-15.5, +5.2] | -1.0 [-13.0, +11.2] |

- Only Sonnet > Sonnet helps. By the rule, **the small model lacks both steps**: its timeline is of no use when it
  does either one.
- Who sees matters more. With Sonnet connecting, Sonnet's observations beat the 8B's by +21.4 [+11.1, +32.0]; Sonnet
  cannot make a useful timeline from what the 8B wrote down (48.0%). With Sonnet seeing, Sonnet connecting beats the
  8B connecting by +12.2 [+3.1, +21.4].
- Connecting from text loses nothing for Sonnet: 69.4% from its observations alone, 70.4% for its direct timeline. So
  the needed information is in its 67-word observations (median), and the frames are not needed for the second step.
- **The format is not what helps.** The 8B answering the same three-level prompt writes a timeline that leaves it at
  50.0% (55.1% with no note); the answer inside its own note is right on 50 of 100. This agrees with run 20 (one
  free-form note from 16 frames: 53%).

Limits: one run; 98 questions; the reader and the small writer are the hosted 8B, not our 3B; the 8B's observations
are shorter (median 35 words, Sonnet's 67), so "who sees" also changes how much is written; both writers produced
their observations in the same reply as their conclusion; Sonnet's linked timelines have a median of 53 words (47
from the 8B's observations) against the 50 asked for. Cost: $0.33 of API credit, plus 200 text-only Sonnet calls.
Files: `d1_see_link.json` (the four timelines and every answer), `d1_see_link_report.md`,
`d1_notes_api_qwen3_vl_8b.jsonl` (the 8B's three-level notes; 97 of 100 in format).

**Not done:** the 3B reading the 8B's three-level notes (`python notes_to_student.py run --notes
d1_notes_api_qwen3_vl_8b`, needs a GPU). Given the table above, a gain is not expected.

## Split the question, find the step by comparing with a reference (hosted 8B + Sonnet, 2026-12-08)

The general version of the idea, with nothing designed for video (`src/ref_locator.py`; reading rule fixed in the file
before the run). Sonnet splits each question into 2 to 4 steps (E6e's split prompt and examples). The hosted
Qwen3-VL-8B answers every step; Sonnet answers every step too, without the main question or the options; Sonnet then
judges from text whether the two answers to each step agree. The 8B answers the main question again with a note
about one step ("About this step: ... A larger model answered: ..."), once for every step, so every way of choosing
a step is scored from the same answers. Perception Test video, 3 options, chance 33%, all 100 questions; 334 steps,
3.34 per question.

| What the 8B gets | Right % | Minus no help |
|---|---|---|
| no help | 54.0 [44.6, 63.6] | |
| a random step (mean over the steps) | 51.9 | -2.1 [-9.8, +5.6] |
| **method: the first step where it differs from the reference** | 51.0 | -3.0 [-12.7, +6.1] |
| control: the first step where it agrees with the reference | 49.0 | -5.0 [-14.0, +4.0] |
| every step in one note | 58.0 | +4.0 [-7.8, +15.2] |
| control: the chosen step's note of another question | 45.0 | -9.0 [-17.3, -1.0] |
| best single step or no help, picked afterwards | 75.0 | +21.0 [+13.1, +29.0] |

- **The locator does not work**: method minus random step -0.9 [-6.6, +4.8]; AUC of "differs from the reference" for
  "this step's note turned a wrong answer right" 0.510.
- **The reason is not the choice of step. A note about one step does not help, whichever step it is.** On questions
  the 8B had wrong, a step's note fixed the answer for 24.5% of differing steps and 25.0% of agreeing steps; on
  questions it had right, it broke 24.5% and 26.9%. So a single-step note changes about a quarter of the answers in
  both directions, and the net effect is zero.
- This holds where the reference is reliable: on the 74 questions Sonnet answers right, no help 60.8, random step
  60.5, method 60.8.
- **"Picked afterwards" is not evidence that useful help exists.** It takes the best of about 4 answers per question,
  and those answers flip at random a quarter of the time, so it is high by construction (75.0%). The same caution
  applies to E6e's ceiling row (56.3% on video).
- All steps in one note: +4.0 with a range that includes 0. Sonnet's timeline note gives this same reader +15 on
  these questions (section above). Step answers written without the main question are pieces; the timeline is the
  whole account.
- The judge called 58.7% of the 8B's step answers different from the reference, and 96 of 100 questions have at least
  one such step, so "differs" separates few questions. The judge's calls were not checked by hand.

### The same on photos and charts (2026-12-08)

The same code on the first 100 VSR photo questions (yes / no, chance 50%) and the first 100 ChartQA questions (a number
within 5%), `ref_locator.py all --domain d2|d3`.

| What the 8B gets | Photos, right % | minus no help | Charts, right % | minus no help |
|---|---|---|---|---|
| no help | 90.0 | | 69.0 | |
| a random step | 89.4 | -0.6 [-4.8, +3.6] | 69.8 | +0.7 [-3.2, +5.2] |
| **method: first step that differs from the reference** | 86.0 | -4.0 [-9.1, +0.0] | 69.0 | +0.0 [-4.0, +4.0] |
| control: first step that agrees | 92.0 | +2.0 [-3.0, +7.0] | 71.0 | +2.0 [-2.9, +7.1] |
| every step in one note | 85.0 | -5.0 [-12.1, +2.0] | 74.0 | +5.0 [-3.0, +13.1] |
| control: the chosen step's note of another question | 91.0 | +1.0 [-5.0, +7.0] | 68.0 | -1.0 [-5.1, +3.1] |
| best single step or no help, picked afterwards | 98.0 | +8.0 [+3.0, +13.9] | 77.0 | +8.0 [+3.0, +13.7] |

- Method minus random step: photos -3.4 [-7.5, +0.5], charts -0.7 [-4.8, +3.1]. AUC 0.510 and 0.530. **The locator
  works on none of the three sets, and no single-step note is above no help on any of them.**
- On photos the method is below the agreeing-step control (-6.0 [-11.9, -1.0]): a note on a step where the 8B differs
  from Sonnet more often breaks a right answer (7.2% of such steps, 4.3% of agreeing steps). On this set 7 of
  Sonnet's 12 own errors were debatable references (section above), so "differs from Sonnet" is not "wrong".
- Steps judged different: photos 31.3% (64 questions with at least one), charts 21.5% (38 questions).
- Cost: $0.056 (photos) and $0.088 (charts). Files: `d2_ref_locator.json`, `d3_ref_locator.json` and their reports.

One judged pair read during the test run was strict: "separate, on a wooden board" against "separate, on a plate" was
called different although the step asked only whether the two objects are separate. The judge was left unchanged so
that the three sets use the same one.

Limits: one run, 100 questions per set; the small model is the hosted 8B and the reference, splitter, judge and helper are
all Sonnet, so this is not E6e's 3B + 7B setting; 7 of the 96 chosen steps have a reference answer that contains an
option's text. Cost: $0.43 of API credit and about 300 Sonnet calls. Files: `d1_ref_locator.json` (steps, both
models' answers, judgements, every answer), `d1_ref_locator_report.md`.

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

**Done since:** the untrained 3B on each level (section "The 3B reading Sonnet's notes" above), run from
`notebooks/08_colab_notes_to_student.ipynb`. **Not done:** the same after training the 3B to read notes.

**Also written:** `src/segment_notes.py`, a harness with no larger model (run on the hosted 8B only, see above; not on the 3B). The 3B looks at the same 16 frames
in four pieces, writes one line per piece, and answers with its four lines (controls: one note from all 16 frames,
notes without the frames, another video's notes). It is worth running only if a note below the `fact` level helps the
3B in the run above. Section 5b of the notebook runs it. The final comparison must be reported on all 100 questions, not only on the 65.

**Files.** `<set>_claude_<model>.jsonl`: one row per question with the reply, the parsed answer, time and tokens.
`d1_notes_sonnet.jsonl`: the three-level notes with the full reply.
`<set>_api_qwen3_vl_8b.jsonl`: the hosted 8B on the same questions. `items_<set>_first100.json`: the questions. `twin_claude_<model>_summary.json`, `pilot_summary.json`: the tables.

**Run again** (from `src/`; needs numpy, pillow, requests, pyarrow, av; downloads about 125 MB of question files and
reads about 0.5 GB out of the two large remote archives):

    python strong_pilot.py prepare --n 20
    python strong_pilot.py run --model sonnet --n 20
    python strong_pilot.py prepare --n 100 --domains d1 && python strong_pilot.py run --model sonnet --n 100 --domains d1
    python strong_pilot.py notes --model sonnet --n 100
    python api_twin_eval.py --backend claude_cli --model sonnet --limit_pairs 10
