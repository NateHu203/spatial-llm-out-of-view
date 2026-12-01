# 3B with Sonnet's notes, Perception Test video (100 questions)

Copied from the Colab output on 2026-12-01 (`notes_to_student.py run --n 100`, 5,094 s on a T4). The file with every
answer is `d1_student_3b.json` (73,294 bytes); the tables below are reproduced exactly by
`notes_to_student.py report` on it.

Models and versions: {"Qwen/Qwen2.5-VL-3B-Instruct": {"transformers": "5.19.0", "torch": "2.14.1+cu130", "gpu": "Tesla T4", "peak_gb": 7.6}}


## All questions (n = 100)

| arm | right % [95% range] | minus none | minus its shuffled note | fixed / broken vs none | prompt tokens |
|---|---|---|---|---|---|
| none | 36.0 [26.5, 45.5] |  |  |  | 1226 |
| obs | 48.0 [38.4, 57.6] | +12.0 [+2.0, +22.4] | +10.0 [-2.0, +21.6] | 21 / 9 | 1321 |
| obs:shuf | 38.0 [28.4, 47.5] | +2.0 [-7.9, +11.9] |  | 13 / 11 | 1328 |
| obs:novideo | 46.0 [36.4, 55.4] | +10.0 [-1.0, +20.8] |  | 21 / 11 | 167 |
| timeline | 57.0 [47.1, 66.7] | +21.0 [+9.6, +32.7] | +15.0 [+3.0, +27.3] | 30 / 9 | 1275 |
| timeline:shuf | 42.0 [32.0, 51.5] | +6.0 [-3.0, +15.2] |  | 14 / 8 | 1279 |
| timeline:novideo | 58.0 [48.0, 67.7] | +22.0 [+9.1, +35.0] |  | 34 / 12 | 120 |
| fact | 58.0 [48.5, 67.3] | +22.0 [+11.2, +32.4] | +19.0 [+7.8, +30.6] | 28 / 6 | 1254 |
| fact:shuf | 39.0 [29.4, 48.5] | +3.0 [-3.0, +9.2] |  | 7 / 4 | 1255 |
| fact:novideo | 66.0 [56.6, 75.0] | +30.0 [+18.0, +41.7] |  | 37 / 7 | 99 |

## Questions Sonnet got right in both runs (n = 65)

| arm | right % [95% range] | minus none | minus its shuffled note | fixed / broken vs none | prompt tokens |
|---|---|---|---|---|---|
| none | 36.9 [25.0, 49.2] |  |  |  | 1226 |
| obs | 55.4 [43.8, 67.7] | +18.5 [+4.7, +32.3] | +15.4 [+0.0, +30.3] | 17 / 5 | 1319 |
| obs:shuf | 40.0 [28.1, 52.2] | +3.1 [-9.2, +15.2] |  | 9 / 7 | 1328 |
| obs:novideo | 58.5 [46.9, 70.3] | +21.5 [+7.7, +35.4] |  | 19 / 5 | 165 |
| timeline | 66.2 [54.5, 78.1] | +29.2 [+15.4, +43.8] | +24.6 [+9.4, +40.0] | 23 / 4 | 1274 |
| timeline:shuf | 41.5 [29.7, 53.8] | +4.6 [-6.2, +15.4] |  | 8 / 5 | 1278 |
| timeline:novideo | 73.8 [63.1, 84.4] | +36.9 [+21.9, +51.5] |  | 28 / 4 | 120 |
| fact | 72.3 [61.5, 82.8] | +35.4 [+23.1, +47.7] | +32.3 [+18.2, +46.2] | 24 / 1 | 1253 |
| fact:shuf | 40.0 [28.1, 52.3] | +3.1 [-4.7, +10.9] |  | 5 / 3 | 1254 |
| fact:novideo | 86.2 [77.3, 93.8] | +49.2 [+36.9, +61.2] |  | 32 / 0 | 99 |

## The other questions (n = 35)

| arm | right % [95% range] | minus none | minus its shuffled note | fixed / broken vs none | prompt tokens |
|---|---|---|---|---|---|
| none | 34.3 [20.0, 51.4] |  |  |  | 1226 |
| obs | 34.3 [20.0, 51.4] | +0.0 [-14.3, +14.3] | +0.0 [-17.1, +17.1] | 4 / 4 | 1328 |
| obs:shuf | 34.3 [20.0, 51.4] | +0.0 [-17.1, +14.3] |  | 4 / 4 | 1328 |
| obs:novideo | 22.9 [8.6, 37.1] | -11.4 [-25.7, +2.9] |  | 2 / 6 | 174 |
| timeline | 40.0 [22.9, 57.1] | +5.7 [-14.3, +25.7] | -2.9 [-20.0, +14.3] | 7 / 5 | 1289 |
| timeline:shuf | 42.9 [25.7, 60.0] | +8.6 [-8.6, +25.7] |  | 6 / 3 | 1282 |
| timeline:novideo | 28.6 [14.3, 42.9] | -5.7 [-25.7, +14.3] |  | 6 / 8 | 125 |
| fact | 31.4 [17.1, 48.6] | -2.9 [-20.0, +14.3] | -5.7 [-22.9, +11.4] | 4 / 5 | 1254 |
| fact:shuf | 37.1 [22.9, 54.3] | +2.9 [-5.7, +11.4] |  | 2 / 1 | 1256 |
| fact:novideo | 28.6 [14.3, 42.9] | -5.7 [-25.7, +14.3] |  | 5 / 7 | 100 |

Sonnet on the same 100: plain answer 74.0%, the answer inside its note 70.0%.
