# Student with Sonnet's notes, Perception Test video (100 questions)

Models and versions: {"qwen/qwen3-vl-8b-instruct": {"via": "https://openrouter.ai/api/v1", "note": "frames as 16 images; answer parsed from text"}}


## All questions (n = 100)

| arm | right % [95% range] | minus none | minus its shuffled note | fixed / broken vs none | prompt tokens |
|---|---|---|---|---|---|
| none | 54.0 [44.6, 63.6] |  |  |  | 1898 |
| obs | 63.0 [53.5, 72.4] | +9.0 [-1.0, +19.2] |  | 19 / 10 | 1993 |
| obs:novideo | 51.0 [41.4, 60.8] | -3.0 [-13.3, +7.2] |  | 14 / 17 | 156 |
| timeline | 69.0 [59.6, 78.0] | +15.0 [+6.0, +24.2] |  | 20 / 5 | 1947 |
| timeline:novideo | 48.0 [38.0, 58.0] | -6.0 [-17.0, +5.0] |  | 13 / 19 | 109 |
| fact | 68.0 [58.6, 76.8] | +14.0 [+4.0, +24.0] | +16.0 [+5.1, +27.0] | 22 / 8 | 1926 |
| fact:shuf | 52.0 [42.4, 61.6] | -2.0 [-10.0, +5.9] |  | 8 / 10 | 1927 |
| fact:novideo | 56.0 [46.5, 65.7] | +2.0 [-9.0, +13.0] |  | 18 / 16 | 88 |

## Questions Sonnet got right in both runs (n = 65)

| arm | right % [95% range] | minus none | minus its shuffled note | fixed / broken vs none | prompt tokens |
|---|---|---|---|---|---|
| none | 61.5 [50.0, 72.7] |  |  |  | 1898 |
| obs | 73.8 [62.7, 84.4] | +12.3 [+0.0, +24.6] |  | 13 / 5 | 1991 |
| obs:novideo | 63.1 [50.8, 74.6] | +1.5 [-12.1, +14.7] |  | 10 / 9 | 154 |
| timeline | 80.0 [70.3, 89.2] | +18.5 [+6.2, +30.3] |  | 15 / 3 | 1946 |
| timeline:novideo | 60.0 [48.4, 71.9] | -1.5 [-15.6, +12.3] |  | 10 / 11 | 109 |
| fact | 89.2 [81.2, 95.6] | +27.7 [+17.2, +38.5] | +29.2 [+17.2, +40.9] | 18 / 0 | 1925 |
| fact:shuf | 60.0 [48.4, 71.2] | -1.5 [-11.9, +7.8] |  | 5 / 6 | 1926 |
| fact:novideo | 76.9 [66.2, 86.6] | +15.4 [+3.0, +28.1] |  | 15 / 5 | 88 |

## The other questions (n = 35)

| arm | right % [95% range] | minus none | minus its shuffled note | fixed / broken vs none | prompt tokens |
|---|---|---|---|---|---|
| none | 40.0 [22.9, 57.1] |  |  |  | 1898 |
| obs | 42.9 [25.7, 60.0] | +2.9 [-14.3, +22.9] |  | 6 / 5 | 2000 |
| obs:novideo | 28.6 [14.3, 42.9] | -11.4 [-28.6, +8.6] |  | 4 / 8 | 163 |
| timeline | 48.6 [31.4, 65.7] | +8.6 [-5.7, +22.9] |  | 5 / 2 | 1961 |
| timeline:novideo | 25.7 [11.4, 40.0] | -14.3 [-31.4, +2.9] |  | 3 / 8 | 114 |
| fact | 28.6 [14.3, 42.9] | -11.4 [-31.4, +8.6] | -8.6 [-28.6, +11.4] | 4 / 8 | 1926 |
| fact:shuf | 37.1 [20.0, 54.3] | -2.9 [-17.1, +11.4] |  | 3 / 4 | 1928 |
| fact:novideo | 17.1 [5.7, 31.4] | -22.9 [-42.9, -2.9] |  | 3 / 11 | 89 |

Sonnet on the same 100: plain answer 74.0%, the answer inside its note 70.0%.
