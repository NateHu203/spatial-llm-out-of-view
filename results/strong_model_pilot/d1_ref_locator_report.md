# Reference-located step help: Perception Test video (3 options, chance 33%), 100 questions

Small model qwen/qwen3-vl-8b-instruct, reference sonnet. Steps per question 3.34; steps judged DIFFERENT 58.7%; questions with at least one DIFFERENT step 96.0%.

| what the small model gets | right % [95% range] | minus no help |
|---|---|---|
| no help | 54.0 [44.6, 63.6] |  |
| a random step (mean over steps) | 51.9 [44.2, 59.7] | -2.1 [-9.8, +5.6] |
| method: first step that differs from the reference; no help if none differs | 51.0 [41.6, 60.6] | -3.0 [-12.7, +6.1] |
| control: first step that agrees with the reference | 49.0 [39.0, 59.0] | -5.0 [-14.0, +4.0] |
| every step in one note | 58.0 [48.0, 67.7] | +4.0 [-7.8, +15.2] |
| control: the chosen step's note of another question | 45.0 [35.6, 54.5] | -9.0 [-17.3, -1.0] |
| best single step or no help, picked afterwards | 75.0 [66.3, 83.2] | +21.0 [+13.1, +29.0] |

method minus random step: -0.9 [-6.6, +4.8]
method minus its shuffled note: +6.0 [-4.0, +15.3]
method minus the agreeing step: +2.0 [-7.9, +11.9]

Per step (334 steps): AUC of DIFFERENT for "this step's note turned a wrong answer right": 0.510.
On questions the small model had wrong: a DIFFERENT step's note fixed 24.5% (94 steps), a SAME step's note 25.0% (60 steps).
On questions it had right: a DIFFERENT step's note broke 24.5% (102 steps), a SAME step's note 26.9% (78 steps).
Chosen steps whose reference answer contains the text of an option: 7 of 96.
Spend on the hosted model: $0.428.
