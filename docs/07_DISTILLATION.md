# 7. Distilling the calculator into the model: design, rules and log

*Started 2026-11-21. Runs on one RTX 4080 SUPER (16 GB), Windows, except `record_from_locate_s0` and
`locate_long_s0`, which ran on a Colab L4 (2026-11-23).*

## The question

Everything that works in this project sits outside the language model (measuring part, record, calculator). Can the
model learn to do it itself, so that at test time it gets **only the 8 frames and the question** and nothing else?

- **Teacher:** the change-aware calculator (rule C) reading exact tracks. On eval9 it scores 97.8% twin accuracy.
- **Student:** Qwen2.5-VL-3B + LoRA, starting from model W. No measuring part, no calculator, no camera-motion numbers.
- **Code:** `src/distill.py` (the arms), `tools/distill_queue.py` (run the queue, show the status).

## Rules (fixed before the runs below)

1. **Same information at test time.** Every model compared gets the 8 frames and the question, nothing more. Arms that
   were given the camera's speed and yaw rate (`--odo`) are not results; they are kept out of the tables.
2. **Same data and steps.** Each method is compared with the `answer` arm: same training splits, same 3000 steps, same
   teacher answers, but trained on the answer word only. Only the difference to that arm counts as the method's effect.
3. **Three seeds.** A difference counts only with seeds 0, 1 and 2, reported as the mean and a pair bootstrap.
4. **Chance is 25%.** Going from model W's 5% to 25% only means the model stopped answering from the last frame. A
   method "tracks" only if its twin accuracy is above 25% with the 95% range excluding 25.
5. **eval9 is the development set.** It has been looked at many times. A final claim must be repeated once on a fresh
   set (eval10 to eval13).

### Pass rules for the queue of 2026-11-22

| Run | Passes if | If it fails |
|---|---|---|
| `locate` (3 seeds) | Median position error on balls visible in the last frame, eval3, mean of 3 seeds, is **0.20 m or less** (the measuring part has about 0.12 m on the same balls) | Above 0.40 m: writing positions as text does not localise; change the supervision (regression on hidden states), not the format. Between: partly; try longer training before changing the method |
| `state` minus `answer` (3 seeds) | Mean difference in twin accuracy above 0, pair bootstrap range excluding 0, **and** `state` above 25% with its range excluding 25 | Writing the state has no established effect |
| `record` (1 seed, no `--odo`) | Exploratory only: more accurate written positions than `state` (0.95 m) | Dropped, as `motion` was |

## Arms

| `--target` | What the student writes | Status |
|---|---|---|
| `answer` | the answer word (control) | 3 seeds done |
| `state` | each ball's position at the asked time, then the answer | 3 seeds done; no established effect |
| `motion` | camera motion, each ball's position and velocity at the last frame, the state, the answer | seed 0 done; dropped |
| `record` | every sighting frame by frame, the state, the answer | seed 0 done (without `--odo`); worse than `state`. Started from the `locate` weights: no better |
| `locate` | diagnostic: where the two balls are in the last frame, nothing else | 3000 steps, 3 seeds: "partly". 9000 steps, seed 0: 0.151 m, under the 0.20 m line |

## Results of seed 0 (eval9, twin accuracy; the three-seed table is further down)

| | Student's own answer [95% range] | Answer from the numbers it wrote | Median error of written positions |
|---|---|---|---|
| Model W (baseline) | 4.9 | – | – |
| `answer` | 22.2 [17.3, 27.2] | – | – |
| `state` | 27.5 [22.9, 32.4] | 29.9 | 0.95 m |
| `motion` | 12.5 [8.9, 16.4] | 23.5 | 1.07 m |
| Current system A + B + C (uses the measuring part and the calculator) | 64.7 | – | 0.10 m |
| Teacher | 97.8 [96.1, 99.2] | – | – |

**Reading.**
- `state` minus `answer` = +5.3 [+0.1, +10.3] (pair bootstrap, one seed): not established.
- Both are at chance. They no longer answer from the last frame, but they do not track either.
- The student reads its own numbers correctly (its answer follows them 94.7% of the time in `state`), and a calculator
  given those numbers does no better. The numbers themselves are wrong: about 1 m off, against 0.10 m for the
  measuring part. Localisation is the bottleneck, not extrapolation or reading.
- `motion`: the camera's motion is learned (0.06 m/s, 0.025 rad/s median error), the balls are not (0.67 m, 0.27 m/s),
  and the longer text makes the final answer drift from what was written (83.5% agreement).

### Localisation diagnostic (`locate`, 3000 steps, 3 seeds, 2026-11-22)

Median position error on balls visible in the last frame, written as text by the student:

| Seed | eval3 (n ≈ 221) | eval9 (n = 156) | Visibility correct |
|---|---|---|---|
| 0 | 0.291 m | 0.238 m | 99.8% |
| 1 | 0.298 m | 0.264 m | 99.7–100% |
| 2 | 0.246 m | 0.224 m | 99.5–99.9% |
| **Mean** | **0.278 m** | **0.242 m** | |
| Measuring part, same balls | 0.140 m | 0.119 m | |

**Verdict by the pass rule: between 0.20 and 0.40 m, so "partly".** The rule's next step is longer training
(`locate_long_s0`, 9000 steps) before any change of method.

**What it changes in the reading above.** The model can read a visible ball's position as text to about 0.28 m, twice
the measuring part's error but nowhere near the 1 m seen in `state` and `motion`. On eval9 most asked-about balls are
hidden in the last frame, and in `state` the error was 0.46 m for balls still visible and 0.94 m for hidden ones. So
the bottleneck is not reading one frame: it is carrying a ball across frames to where it is after it left. That is
what the per-frame `record` arm supervises directly, and what a `record` run started from the `locate` weights would
test (`record_from_locate_s0`).

### The two follow-ups (Colab L4, 2026-11-23)

**`locate_long_s0`: 9000 steps instead of 3000, seed 0.**

| | eval3 (n = 222) | eval9 (n = 156) | Visibility correct |
|---|---|---|---|
| `locate`, 3000 steps, seed 0 | 0.291 m | 0.238 m | 99.8% |
| `locate_long_s0`, 9000 steps | **0.151 m** | **0.147 m** | 100.0% |
| Measuring part, same balls | 0.140 m | 0.119 m | |

- By the pass rule's number (0.20 m or less on eval3) this is a pass, and it is close to the measuring part. The rule
  asks for the mean of three seeds; only seed 0 has been run at 9000 steps, so seeds 1 and 2 are still owed.
- Training loss at the end 0.188 (mean of the last 100 steps), 2589 s for the 9000 steps, peak GPU memory 10.5 GB.

**`record_from_locate_s0`: the `record` arm started from `d_locate_s0.pt` (the 3000-step weights), seed 0.**

| | Student's own answer [95% range] | Answer from the numbers it wrote | Median error of positions at the asked time |
|---|---|---|---|
| `record_s0` (from model W) | 17.4 [13.4, 21.7] | 24.5 | 1.54 m |
| `record_from_locate_s0` | 21.2 [17.1, 25.4] | 25.9 | 1.49 m |

- Still at or below chance, and the positions at the asked time are as far off as before. Starting from weights that
  localise the last frame does not make the record better. It fails the exploratory rule (more accurate than
  `state`'s 0.95 m) as `record_s0` did.
- The two ranges overlap, and this is one seed: the +3.8 over `record_s0` is not an established difference.
- Not yet read from the result file: the per-frame sighting error and how often the answer follows the written
  numbers. The file is in the Drive archive, not in `results/` yet.

**What the two together say.** Reading a visible ball's position from the last frame as text is not the bottleneck: with
longer training the student does it about as well as the measuring part. What fails is everything after that: placing
the earlier sightings and carrying a ball to where it is after it left. Open question, not tested: the record is
written in the last frame's camera axes, so an earlier sighting needs the camera's motion to be compensated. The
0.73 m sighting error of `record_s0` could come from that step or from reading earlier frames badly. A `locate` run on
every frame, each in its own camera axes, would separate the two.

### Three seeds of `state` and `answer`, and `record` (eval9, 2026-11-22)

| Seed | `state` | `answer` | Difference | `state` position error |
|---|---|---|---|---|
| 0 | 27.5 | 22.2 | +5.3 | 0.96 m |
| 1 | 23.2 | 23.6 | −0.4 | 1.00 m |
| 2 | 22.0 | 22.2 | −0.2 | 0.99 m |
| **Mean** | **24.2 [20.1, 28.5]** | **22.6** | **+1.6 [−2.6, +5.6]** | |

Ranges: pair bootstrap over the 695 questions, each question's result averaged over the three seeds.

**Verdict by the pass rule: fails on both conditions.** The difference includes 0 and `state` is not above 25%. Writing
the state has no established effect. The +5.3 of seed 0 was noise; one seed would have given the wrong conclusion.

`record` (seed 0, no camera numbers): **17.4 [13.4, 21.7]**, below `state`. Its per-frame sightings are 0.73 m off
(median; visibility 98.9% correct), its positions at the asked time 1.54 m off (worse than `state`'s 0.95 m, so it
fails its exploratory rule), and its final answer follows its own numbers only 87.8% of the time. A calculator given
its sightings scores 27.1 [23.1, 31.3]: chance. Peak GPU memory 14.0 GB (at the cap; no slowdown).

**Where the numbers stand.** Compared with the model alone (model W, 4.9%), every student is higher, because it no
longer answers from the last frame, which is wrong on one twin of every pair by construction. But all of them sit at
or below the 25% of guessing. Nothing here shows tracking.

**Known unfairness.** The students train on train9 (same kind of twins as eval9) for 3000 steps; model W saw train3
only, 1000 steps. The `answer` arm exists to absorb exactly this.

## Does model W know when it is wrong? (confidence, 2026-11-29)

Model W on eval9, test only, with the answer margin saved for every question (logit of option 1 minus option 0).
Confidence = sigmoid(|margin|), from 0.5 to 1. The right/wrong flags are identical, question by question, to the
earlier `res_m_w.jsonl`, and twin accuracy is again 4.9%.

    cd workspace
    python ../src/sts.py run --arm lora --seed 1 --n_eval 600 --eval_split eval9 --n_train 0 --init_lora w1k_s0.pt --out res_m_w_conf.jsonl
    python ../src/confidence_report.py res_m_w_conf.jsonl

| | Twin questions (the answer differs between the twins) | Other questions |
|---|---|---|
| Answers | 1390 | 3410 |
| Accuracy per answer | 51.1% | 78.5% |
| Mean confidence when right | 0.900 | 0.957 |
| Mean confidence when wrong | 0.902 | 0.867 |
| AUROC (does confidence separate right from wrong; 0.5 = no) | **0.507** | **0.776** |
| Accuracy by quarter of confidence, lowest to highest | 51.1 / 47.7 / 53.0 / 52.4 | 53.6 / 75.7 / 88.4 / 96.4 |

Twin pairs (695): both twins get the same answer in 92.4% of the pairs. The margins of the two twins differ by 0.50
(median), against a typical margin size of 3.25.

**Reading.**
- On ordinary questions the confidence is informative: the most confident quarter is 96.4% right, the least 53.6%.
- On twin questions it carries nothing. W is as confident when wrong as when right. It is not unsure and then wrong;
  it is sure and wrong.
- The reason is visible in the pairs: the two twins share the last frame and differ before it, and W's output barely
  moves between them. Giving both twins the same answer makes one of them wrong by construction, which is how 51% per
  answer becomes 4.9% per pair.
- Consequence: a scheme that calls the calculator only when the model is unsure would not fire on the questions where
  it is needed.

**Limits.** One model, one seed, eval9. The distilled students have not been tested this way: their result files were
written before the margin was saved, so their tests would have to be run again.

## Running on 16 GB without losing work

- `--mem_cap_gb` (default 14): the process may not take more GPU memory than this. Going over is an error, and a test
  batch is then split in two. Without the cap, Windows spills into system memory and a run slows down about 20 times
  (this stalled one run for 1 h 40 min on 2026-11-21).
- Training writes a rolling checkpoint every 250 steps and a loss point every 100 steps; testing saves every finished
  scene. `--resume` continues both.
- `workspace/runs.jsonl` records every run that was started, how it ended, its numbers and its peak GPU memory.
- `python tools/distill_queue.py status` shows all of it in one table.

## Log

| Date | Step | Outcome |
|---|---|---|
| Nov 21 | Baseline rebuilt on 16 GB (model W with one question per forward) | All 12 ladder numbers inside the reference ranges; current system 64.7% |
| Nov 21 | `state` and `answer`, seed 0 | 27.5% vs 22.2% |
| Nov 21 | `record` and `state` with `--odo` | Stopped: the camera numbers are extra information (rule 1). The `record --odo` weights are kept, untested |
| Nov 21–22 | `motion`, seed 0 | 12.5%; dropped |
| Nov 22 | `locate` arm, checkpoints, memory cap, run registry, queue; pass rules written | Queue started (see `distill_queue.py`) |
| Nov 22 | `locate`, seeds 0–2 | 0.278 m on eval3 (measuring part 0.140 m): "partly" by the pass rule. Peak GPU memory 10.5 GB. Added `locate_long_s0` and `record_from_locate_s0` to the end of the queue |
| Nov 22 | `state` and `answer`, seeds 1 and 2 | Three-seed mean 24.2 vs 22.6, difference +1.6 [−2.6, +5.6]: fails the pass rule |
| Nov 22 | `record`, seed 0, no camera numbers | 17.4%; sightings 0.73 m off, positions at the asked time 1.54 m off: fails |
| Nov 22 | Queue restarted with `record_from_locate_s0` first (the more informative of the two), then `locate_long_s0` | stopped at step 200 (next row) |
| Nov 22 | Local queue stopped at step 200 of `record_from_locate_s0` (the desktop GPU was needed for something else). Workspace without the feature cache packed into `workspace/_colab/spatial_llm_distill_backup.tar`; notebook 07 runs the two open experiments from it | to be run on Colab (L4), from step 0 |
| Nov 23 | `record_from_locate_s0` on Colab (L4), resumed after a disconnect from the step-3000 checkpoint and the 82 scenes already tested | 21.2% [17.1, 25.4]; positions at the asked time 1.49 m off: no better than `record_s0`, fails |
| Nov 23 | `locate_long_s0` on Colab (L4), 9000 steps | 0.151 m on eval3, 0.147 m on eval9 (measuring part 0.140 / 0.119 m): under the 0.20 m line with one seed. Peak GPU memory 10.5 GB |
| Nov 29 | Model W on eval9 with the answer margin saved; `confidence_report.py` (desktop, 4.5 min) | Confidence separates right from wrong on ordinary questions (AUROC 0.776) and not at all on twin questions (0.507); same answer on both twins in 92.4% of pairs |
