# Reference-located step help: VSR photos (yes / no, chance 50%), 100 questions

Small model qwen/qwen3-vl-8b-instruct, reference sonnet. Steps per question 3.00; steps judged DIFFERENT 31.3%; questions with at least one DIFFERENT step 64.0%.

| what the small model gets | right % [95% range] | minus no help |
|---|---|---|
| no help | 90.0 [83.8, 96.0] |  |
| a random step (mean over steps) | 89.4 [84.7, 93.8] | -0.6 [-4.8, +3.6] |
| method: first step that differs from the reference; no help if none differs | 86.0 [79.0, 92.9] | -4.0 [-9.1, +0.0] |
| control: first step that agrees with the reference | 92.0 [86.1, 97.0] | +2.0 [-3.0, +7.0] |
| every step in one note | 85.0 [77.8, 91.9] | -5.0 [-12.1, +2.0] |
| control: the chosen step's note of another question | 91.0 [85.0, 96.0] | +1.0 [-5.0, +7.0] |
| best single step or no help, picked afterwards | 98.0 [94.9, 100.0] | +8.0 [+3.0, +13.9] |

method minus random step: -3.4 [-7.5, +0.5]
method minus its shuffled note: -5.0 [-11.0, +1.0]
method minus the agreeing step: -6.0 [-11.9, -1.0]

Per step (300 steps): AUC of DIFFERENT for "this step's note turned a wrong answer right": 0.510.
On questions the small model had wrong: a DIFFERENT step's note fixed 36.4% (11 steps), a SAME step's note 42.1% (19 steps).
On questions it had right: a DIFFERENT step's note broke 7.2% (83 steps), a SAME step's note 4.3% (187 steps).
Spend on the hosted model: $0.056.
