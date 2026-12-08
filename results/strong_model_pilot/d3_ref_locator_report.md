# Reference-located step help: ChartQA charts (number within 5%), 100 questions

Small model qwen/qwen3-vl-8b-instruct, reference sonnet. Steps per question 2.42; steps judged DIFFERENT 21.5%; questions with at least one DIFFERENT step 38.0%.

| what the small model gets | right % [95% range] | minus no help |
|---|---|---|
| no help | 69.0 [59.8, 77.8] |  |
| a random step (mean over steps) | 69.8 [61.5, 77.8] | +0.7 [-3.2, +5.2] |
| method: first step that differs from the reference; no help if none differs | 69.0 [60.0, 77.9] | +0.0 [-4.0, +4.0] |
| control: first step that agrees with the reference | 71.0 [61.9, 79.6] | +2.0 [-2.9, +7.1] |
| every step in one note | 74.0 [65.3, 82.5] | +5.0 [-3.0, +13.1] |
| control: the chosen step's note of another question | 68.0 [58.8, 77.0] | -1.0 [-5.1, +3.1] |
| best single step or no help, picked afterwards | 77.0 [68.4, 85.0] | +8.0 [+3.0, +13.7] |

method minus random step: -0.7 [-4.8, +3.1]
method minus its shuffled note: +1.0 [-3.1, +5.2]
method minus the agreeing step: -2.0 [-7.8, +3.1]

Per step (242 steps): AUC of DIFFERENT for "this step's note turned a wrong answer right": 0.530.
On questions the small model had wrong: a DIFFERENT step's note fixed 15.8% (19 steps), a SAME step's note 13.6% (59 steps).
On questions it had right: a DIFFERENT step's note broke 9.1% (33 steps), a SAME step's note 5.3% (131 steps).
Spend on the hosted model: $0.088.
