# Student with Sonnet's notes, Perception Test video (100 questions)

Models and versions: {"qwen/qwen3-vl-8b-instruct": {"via": "https://openrouter.ai/api/v1", "note": "frames as 16 images; answer parsed from text"}}


## All questions (n = 100)

| arm | right % [95% range] | minus none | minus its shuffled note | fixed / broken vs none | prompt tokens |
|---|---|---|---|---|---|
| none | 54.0 [44.6, 63.6] |  |  |  | 1898 |
| obs | 63.0 [53.5, 72.4] | +9.0 [-1.0, +19.2] |  | 19 / 10 | 1993 |
| obs:novideo | 56.0 [46.5, 65.7] | +2.0 [-9.0, +12.9] |  | 17 / 15 | 156 |
| timeline | 69.0 [59.6, 78.0] | +15.0 [+6.0, +24.2] |  | 20 / 5 | 1947 |
| timeline:novideo | 65.0 [55.6, 74.0] | +11.0 [+0.0, +22.0] |  | 23 / 12 | 109 |
| fact | 68.0 [58.6, 76.8] | +14.0 [+4.0, +24.0] | +16.0 [+5.1, +27.0] | 22 / 8 | 1926 |
| fact:shuf | 52.0 [42.4, 61.6] | -2.0 [-10.0, +5.9] |  | 8 / 10 | 1927 |
| fact:novideo | 68.0 [59.0, 76.8] | +14.0 [+3.0, +25.3] |  | 26 / 12 | 88 |

## Questions Sonnet got right in both runs (n = 65)

| arm | right % [95% range] | minus none | minus its shuffled note | fixed / broken vs none | prompt tokens |
|---|---|---|---|---|---|
| none | 61.5 [50.0, 72.7] |  |  |  | 1898 |
| obs | 73.8 [62.7, 84.4] | +12.3 [+0.0, +24.6] |  | 13 / 5 | 1991 |
| obs:novideo | 69.2 [57.8, 80.0] | +7.7 [-6.2, +21.2] |  | 13 / 8 | 154 |
| timeline | 80.0 [70.3, 89.2] | +18.5 [+6.2, +30.3] |  | 15 / 3 | 1946 |
| timeline:novideo | 81.5 [71.9, 90.8] | +20.0 [+7.7, +32.8] |  | 17 / 4 | 109 |
| fact | 89.2 [81.2, 95.6] | +27.7 [+17.2, +38.5] | +29.2 [+17.2, +40.9] | 18 / 0 | 1925 |
| fact:shuf | 60.0 [48.4, 71.2] | -1.5 [-11.9, +7.8] |  | 5 / 6 | 1926 |
| fact:novideo | 92.3 [84.8, 98.5] | +30.8 [+18.8, +42.4] |  | 21 / 1 | 88 |

## The other questions (n = 35)

| arm | right % [95% range] | minus none | minus its shuffled note | fixed / broken vs none | prompt tokens |
|---|---|---|---|---|---|
| none | 40.0 [22.9, 57.1] |  |  |  | 1898 |
| obs | 42.9 [25.7, 60.0] | +2.9 [-14.3, +22.9] |  | 6 / 5 | 2000 |
| obs:novideo | 31.4 [17.1, 45.7] | -8.6 [-25.7, +8.6] |  | 4 / 7 | 163 |
| timeline | 48.6 [31.4, 65.7] | +8.6 [-5.7, +22.9] |  | 5 / 2 | 1961 |
| timeline:novideo | 34.3 [20.0, 51.4] | -5.7 [-25.7, +14.3] |  | 6 / 8 | 114 |
| fact | 28.6 [14.3, 42.9] | -11.4 [-31.4, +8.6] | -8.6 [-28.6, +11.4] | 4 / 8 | 1926 |
| fact:shuf | 37.1 [20.0, 54.3] | -2.9 [-17.1, +11.4] |  | 3 / 4 | 1928 |
| fact:novideo | 22.9 [8.6, 37.1] | -17.1 [-37.1, +5.7] |  | 5 / 11 | 89 |

Sonnet on the same 100: plain answer 74.0%, the answer inside its note 70.0%.
