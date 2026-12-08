# A model with its own notes, Perception Test video (100 questions)

Models and versions: {"qwen/qwen3-vl-8b-instruct": {"via": "https://openrouter.ai/api/v1", "note": "frames as images; answer parsed from text"}}

| arm | right % [95% range] | minus none | fixed / broken vs none | answer prompt tokens |
|---|---|---|---|---|
| none | 54.0 [44.6, 63.6] |  |  | 1898 |
| whole | 53.0 [43.0, 63.0] | -1.0 [-11.0, +9.0] | 12 / 13  (no answer: 0) | 1943 |
| seg | 39.0 [29.3, 48.5] | -15.0 [-26.5, -4.0] | 10 / 25  (no answer: 1) | 2027 |
| seg:novideo | 32.0 [22.8, 41.5] | -22.0 [-33.3, -10.9] | 8 / 30  (no answer: 16) | 189 |
| seg:shuf | 51.0 [41.4, 60.6] | -3.0 [-12.2, +6.1] | 10 / 13  (no answer: 0) | 2028 |

seg minus seg:shuf: -12.0 [-22.1, -2.0]
seg minus whole: -14.0 [-24.0, -4.0]

Cost of the notes per question (median): seg 2392 prompt tokens + 102 written over 4 calls; whole 1901 + 45 in one call.
Notes cut off at the token limit: seg 0 of 400, whole 0 of 100.
