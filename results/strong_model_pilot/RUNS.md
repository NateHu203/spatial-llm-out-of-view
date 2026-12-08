# Run log: strong-model pilot

Every run made for this folder, in order, including the ones whose output was replaced. Times are local (Mac).
All Claude calls go through `claude -p` on a subscription account (`src/api_twin_eval.py: ask_claude_cli`): our own
system prompt, no tools, images inline, default thinking on. Served models: `claude-haiku-5-5`, `claude-sonnet-5-5`.
"Sets": d1 video (Perception Test), d2 photo (VSR), d3 chart (ChartQA), d4 small detail (Visual CoT GQA).

| # | Date | What | Command (from `src/`) | Output | Result | Kept? |
|---|---|---|---|---|---|---|
| 1 | 11-30 | One twin question to Haiku, to test the `claude -p` route | scratch script | none | answered in 8 s, 2,611 input tokens | no (test) |
| 2 | 11-30 | Twin test, eval9, first 10 pairs, Haiku | `api_twin_eval.py --backend claude_cli --model haiku --limit_pairs 10` | `twin_claude_haiku.jsonl` | 13.6 [0, 25], 22 questions | yes |
| 3 | 11-30 | Same, Sonnet | `... --model sonnet --limit_pairs 10` | `twin_claude_sonnet.jsonl` | 18.2 [0, 33], 22 questions | yes |
| 4 | 11-30 | d2, d3, d4, Sonnet, 20 questions each, first prompt (no "only the final answer" line) | `strong_pilot.py run --model sonnet --n 20 --domains d2,d3,d4` | d3 and d4 files deleted before run 5 | d2 80, d3 65, d4 15 | d2 yes; d3, d4 **replaced by run 5** |
| 5 | 11-30 | d1 to d4, Sonnet, 20 each. d3 and d4 asked again with "Reply with only the final answer, nothing else." | `strong_pilot.py run --model sonnet --n 20` | `d<k>_claude_sonnet.jsonl` | d1 80, d2 80 (from run 4), d3 80, d4 20 (word match 40) | yes |
| 6 | 11-30 | d1 to d4, Haiku, 20 each | `strong_pilot.py run --model haiku --n 20` | `d<k>_claude_haiku.jsonl` | d1 55, d2 60, d3 75, d4 20 (word match 25) | yes |
| 7 | 11-30 | Scoring fix, no new calls: bold option letters (`**A**`) are read as answers | `strong_pilot.py report` | same files, re-scored | d1 Sonnet 70 → 80, Haiku 45 → 55 | yes |
| 8 | 12-01 | d1, Sonnet, extended from 20 to 100 questions (80 new calls) | `strong_pilot.py prepare --n 100 --domains d1`, `strong_pilot.py run --model sonnet --n 100 --domains d1` | `d1_claude_sonnet.jsonl` | 73 of 100 as first scored | yes |
| 9 | 12-01 | d1, Sonnet writes three-level notes + answer, first 20 (format check) | `strong_pilot.py notes --model sonnet --n 20` | `d1_notes_sonnet.jsonl` | 20 of 20 in format; note's answer right 14 of 20 | yes (part of run 10) |
| 10 | 12-01 | Same, extended to 100 (80 new calls) | `strong_pilot.py notes --model sonnet --n 100` | `d1_notes_sonnet.jsonl` | 100 of 100 in format; note's answer right 70 | yes |
| 11 | 12-01 | Scoring fix, no new calls: an option letter alone on the last line is read as the answer | `strong_pilot.py report` | `d1_claude_sonnet.jsonl` re-scored | 73 → 74 of 100, [64, 82] | yes |
| 12 | 12-01 | Reading of Sonnet's 26 wrong video answers; two videos checked against their frames | analysis only, no calls | README section "Where Sonnet is wrong on video" | cup game 59%, counting 60%, other kinds 76 to 92%; both checked references are right | yes |
| 13 | 12-01 | Qwen3-VL-8B (OpenRouter) as the student reading Sonnet's notes; 6-question test first, then all 100; stopped by the $0.26 limit | `notes_to_student.py api --n 100 --arms none,fact,timeline,obs,fact:novideo,timeline:novideo,obs:novideo,fact:shuf,timeline:shuf,obs:shuf --max_usd 0.26` | `d1_student_api_qwen3_vl_8b.json` | none 54, obs 63, timeline 69, fact 68, fact:shuf 52; `timeline:shuf` 14 of 100 done, `obs:shuf` not started | yes |
| 14 | 12-01 | Correction of run 13: the 84 no-frame replies cut off at 8 tokens asked again with 220 tokens; final letter read | `notes_to_student.py api --arms fact:novideo,timeline:novideo,obs:novideo --retry_unparsed --max_tokens 220 --max_usd 0.29` | same file | no-frame fact 56 → 68, timeline 48 → 65, obs 51 → 56; 24 replies still without an answer; total spend $0.277 | yes |
| 15 | 12-01 | d2, d3, d4, Sonnet, extended from 20 to 100 questions each (240 new calls) | `strong_pilot.py prepare --n 100 --domains d2,d3,d4`, `strong_pilot.py run --model sonnet --n 100 --domains d2,d3,d4` | `d<k>_claude_sonnet.jsonl` | photo 88 [81, 94], chart 78 [70, 86], small detail 34 (word match 47) | yes |
| 16 | 12-01 | Twin test, Sonnet, extended from 10 to 40 pairs (120 new calls) | `api_twin_eval.py --backend claude_cli --model sonnet --limit_pairs 40` | `twin_claude_sonnet.jsonl` | 15.9 [8.6, 22.9], 82 questions | yes |
| 17 | 12-01 | Hosted Qwen3-VL-8B answering alone on the same 100 questions of d1 to d4 (d1 repeats run 13's `none` arm with 64 tokens of room: 54 again) | `strong_pilot.py run --backend openai --model qwen/qwen3-vl-8b-instruct --n 100` | `d<k>_api_qwen3_vl_8b.jsonl` | video 54, photo 90, chart 69, small detail 48 | yes |
| 18 | 12-01 | The two shuffled controls left open in run 13 (186 calls) | `notes_to_student.py api --n 100 --arms timeline:shuf,obs:shuf --max_usd 0.40` | `d1_student_api_qwen3_vl_8b.json` | timeline:shuf 50, obs:shuf 56; total spend of runs 13, 14, 18: $0.37 | yes |
| 19 | 12-01 | Sonnet's 12 wrong photo answers looked at one by one | analysis only, no calls | README section "Sonnet's 12 photo errors" | 3 clear Sonnet errors, 2 probable, 7 debatable references | yes |
| 20 | 12-01 | Hosted Qwen3-VL-8B writes its own notes (one from 16 frames; four from 4 frames each) and answers with them; 4-question test first, then all 100 | `segment_notes.py api --n 100 --max_usd 0.45` | `d1_segment_notes_api_qwen3_vl_8b.json` | none 54, whole 53, seg 39, seg:shuf 51, seg:novideo 32; spend $0.28 | yes |
| 21 | 12-01 | **Qwen2.5-VL-3B (our model) reading Sonnet's notes**, Colab T4, 10 arms x 100 questions, 5,094 s | `notes_to_student.py run --n 100` (notebook 08) | `d1_student_3b.json`, `d1_student_3b_report.md` (tables recomputed locally from the JSON: identical) | none 36, obs 48, timeline 57, fact 58; shuffled 38 / 42 / 39; no frames 46 / 58 / 66 | yes |
| 22 | 12-01 | Check of run 20's procedure on the saved notes | analysis only, no calls | README, section on the 8B's own notes | 336 of 400 piece notes say nothing moved; pieces have 4 frames each | yes |
| 23 | 12-08 | The shuffled control again without the 17 questions whose control note came from a video with the same question | `notes_to_student.py clean`, `... clean --file d1_student_api_qwen3_vl_8b` (no calls) | README, subsection under the 3B section | on the 83: 3B none 38.6, obs 51.8, timeline 57.8, fact 61.4; `observations` now passes the rule for the 3B, not for the 8B | yes |
| 24 | 12-08 | First try of run 25 with the old OpenRouter key | `see_link.py write --n 4` | none | HTTP 401 "API key expired", no answers | no (failed) |
| 25 | 12-08 | Hosted Qwen3-VL-8B writes the three-level note (Sonnet's prompt); 4-question test first, then all 100 | `see_link.py write` | `d1_notes_api_qwen3_vl_8b.jsonl` | 97 of 100 in format; the note's own answer right 50 of 100; median words 35 / 28 / 15; $0.061 | yes |
| 26 | 12-08 | Observations connected into a timeline from text only: Sonnet's or the 8B's observations x Sonnet (`claude -p`, 200 calls; 3-question test first) or the 8B (200 calls) | `see_link.py link` | `d1_see_link.json` (`links`) | 100 timelines per combination; median words 53 / 27 / 47 / 24 | yes |
| 27 | 12-08 | The 8B answers with the frames and each of the four timelines, and with its own direct timeline (498 calls) | `see_link.py read` | `d1_see_link.json` (`rows`), `d1_see_link_report.md` | 98 questions: none 55.1, Sonnet>Sonnet 69.4, Sonnet>8B 57.1, 8B>Sonnet 48.0, 8B>8B 50.0, 8B direct 50.0; total spend of runs 25 to 27: $0.326 | yes |
| 28 | 12-08 | Split + reference-located step help, video: 4-question test, then all 100 (Sonnet: 100 splits, 100 step-answer calls, 100 judge calls; 8B: 334 step answers, 534 answers with a note) | `ref_locator.py all --n 4`, `ref_locator.py all --domain d1` | `d1_ref_locator.json`, `d1_ref_locator_report.md` | none 54.0, random step 51.9, method 51.0, all steps 58.0, shuffled 45.0, picked afterwards 75.0; method minus random -0.9 [-6.6, +4.8]; AUC 0.510; $0.428 | yes |
| 29 | 12-08 | The same on photos and charts: 4-question tests, then 100 each | `ref_locator.py all --domain d2`, `... --domain d3` | `d2_ref_locator.json`, `d3_ref_locator.json`, reports | photos: none 90.0, random 89.4, method 86.0, all 85.0, AUC 0.510, $0.056; charts: none 69.0, random 69.8, method 69.0, all 74.0, AUC 0.530, $0.088 | yes |

Why run 4's chart and small-detail files were replaced: without the extra line the model wrote out its working
("68/26 ≈ 2.6 ... **2.6**"), the saved reply was cut at 300 characters, and the parser read the whole reply as the
answer. The 65 and 15 above are that run's printed scores; its files no longer exist.

Downloads made by `strong_pilot.py prepare` (into `data/public/` and `workspace/pilot/`, both outside git):
question files 0.3 + 47.9 + 75.3 MB (VSR dev, ChartQA val, Visual CoT GQA metadata), 20 COCO photos by URL, 20 GQA
photos read out of the 22 GB archive with Range requests (95 MB read), Perception Test annotations and the 98 videos of
the 100-question sample read out of the 28 GB archive the same way (`workspace/pilot` is 515 MB in all). Python packages installed for this: `pyarrow`, `av`.
