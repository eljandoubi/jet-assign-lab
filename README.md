# jet-assign-lab

On public simulated di-Higgs events, how well does a small set model assign the four b-jets to the two Higgs bosons compared with invariant-mass pairing, does pretraining on other processes help with few labels, and are the ranked assignment hypotheses calibrated?

The events are the Zenodo record 10.5281/zenodo.14277439 (Duarte, Li and Stamenkovic, CC-BY 4.0).

## Results

Masked-jet pretraining did not help. At 1,000 labels the pretrained and scratch models both reach 62.7% exact accuracy. With one seed at 10,000 labels and at all labels, the paired differences are -0.6 points [-0.9, -0.1] and -0.0 [-0.3, +0.2]. At 100 labels the pretrained models are ahead by 2.4 points on average over three seeds (+0.0, +3.0 and +4.0 for the three seeds). H2 asked for at least 3 points at 100 or at 1,000 labels, and both intervals end below that, so H2 is contradicted. Per seed, a gain of 3 points at 100 labels is not excluded, because the interval covers the sampling of test events only. Adding HH events to the pretraining corpus gives +1.3 points at 100 labels and -0.2 at 1,000.

The set model works once there are enough labels. With all 131,896 it reaches 77.0% exact accuracy against 49.3% for the best mass pairing (H1 supported, +27.7 points [+27.1, +28.3]). The boosted-tree pair scorer is better with few labels: 61.8% at 100 labels and 66.9% at 1,000, against 50.1% and 62.7% for the scratch set model. The set model passes the trees between 1,000 and 10,000 labels (72.1% against 68.6%), and the trees stop improving near 69%. At 100 labels the set model is only 0.8 points [+0.3, +1.3] above mass pairing.

Two of the five hypotheses failed. H2 is described above. H5 failed because the network trained on shuffled labels reaches 28.3% exact accuracy, 20.5 points above chance, so the control did not fall to chance. The controls below explain why: shuffling labels among events with the same number of jets keeps the label prior, and the prior alone gives 20.7%. The shuffled-label model also keeps the checkpoint with the best validation loss on true labels, and untrained networks already score between 9.3% and 13.4%. A control with no label prior, trained on random legal labels, reaches 10.4%, which is 2.62 points above chance [+2.29, +2.95], inside the 3 points of H5. That control was added before any test event was scored and does not change the verdict on H5.

The right assignment is among the three best for 84.8% of the events at 1,000 labels, against 62.7% for the best one (H3 supported). The ensemble of five scratch models trained on 10,000 labels has an expected calibration error of 0.023 [0.019, 0.028] (H4 supported).

![Exact assignment accuracy against the number of labels](results/label_budget.png)

### Hypotheses

Thresholds are in `docs/hypotheses.md`. Estimates are in points of exact accuracy, except H4 (calibration error).

| | quantity | estimate | threshold | verdict |
|---|---|---|---|---|
| H1 | exact accuracy, scratch at all labels minus best mass pairing | +27.7 [+27.1, +28.3] | 10 points | supported |
| H2 | exact accuracy, pretrained minus scratch | 100: +2.4 [+2.1, +2.7]; 1,000: +0.0 [-0.2, +0.3] | 3 points | contradicted |
| H3 | top-3 minus top-1 accuracy, scratch at 1,000 labels | +22.2 [+21.8, +22.6] | 10 points | supported |
| H4 | ECE of the 5-member scratch ensemble at 10,000 labels | 0.023 [0.019, 0.028] | at most 0.05 | supported |
| H5 | exact accuracy minus chance, shuffled labels at 10,000 | +20.5 [+20.0, +21.0] | within 3 points | contradicted |

### Accuracy on the test events

Per-Higgs is the share of correct pairs. Seeds gives the range of the exact accuracy over seeds (a single number when only one seed ran). Chance is the mean of one over the number of legal assignments.

| method | exact, % [95% interval] | per-Higgs | top-2 | top-3 | seeds |
|---|---|---|---|---|---|
| chance | 7.80 |  |  |  |  |
| mass pairing, four_best_125 | 49.3 [48.7, 49.8] | 60.6 | 54.8 | 56.2 |  |
| mass pairing, all_125 | 40.6 [40.1, 41.2] | 55.6 | 55.8 | 64.5 |  |
| mass pairing, all_fitted | 44.2 [43.7, 44.8] | 59.4 | 59.3 | 67.6 |  |
| boosted trees, 100 labels | 61.8 [61.3, 62.3] | 73.8 | 75.2 | 81.5 |  |
| boosted trees, 1,000 labels | 66.9 [66.3, 67.3] | 77.4 | 80.0 | 85.7 |  |
| boosted trees, 10,000 labels | 68.6 [68.0, 69.1] | 78.8 | 81.9 | 87.4 |  |
| boosted trees, all labels | 68.9 [68.4, 69.5] | 79.0 | 82.2 | 87.7 |  |
| scratch, 100 labels | 50.1 [49.6, 50.6] | 60.5 | 66.7 | 74.8 | 47.8 to 52.1 |
| scratch, 1,000 labels | 62.7 [62.2, 63.2] | 71.7 | 78.4 | 84.8 | 62.2 to 63.0 |
| scratch, 10,000 labels | 72.1 [71.7, 72.6] | 79.6 | 85.5 | 90.4 | 71.2 to 73.0 |
| scratch, all labels | 77.0 [76.5, 77.5] | 83.5 | 88.5 | 92.5 | 76.9 to 77.1 |
| pretrained, HHH and QCD, 100 labels | 52.5 [52.0, 52.9] | 61.8 | 68.7 | 76.3 | 50.8 to 54.5 |
| pretrained, HHH and QCD, 1,000 labels | 62.7 [62.2, 63.2] | 71.6 | 78.2 | 84.5 | 62.4 to 62.9 |
| pretrained, HHH and QCD, 10,000 labels | 72.5 [71.9, 73.0] | 80.0 | 85.7 | 90.4 | 72.5 |
| pretrained, HHH and QCD, all labels | 77.1 [76.6, 77.6] | 83.6 | 88.7 | 92.5 | 77.1 |
| pretrained, HHH, QCD and HH, 100 labels | 51.4 [50.9, 51.9] | 61.3 | 67.5 | 75.3 | 50.8 to 52.0 |
| pretrained, HHH, QCD and HH, 1,000 labels | 62.5 [62.0, 63.0] | 71.3 | 78.0 | 84.3 | 61.8 to 63.3 |

### Paired differences

Differences are formed event by event on the same test events. For the pretrained arm the scratch model is taken at the same seeds.

| difference in exact accuracy | labels | points [95% interval] | per seed |
|---|---|---|---|
| scratch minus best mass pairing | 100 | +0.8 [+0.3, +1.3] |  |
| scratch minus best mass pairing | 1,000 | +13.4 [+12.8, +14.0] |  |
| scratch minus best mass pairing | 10,000 | +22.9 [+22.3, +23.4] |  |
| scratch minus best mass pairing | all | +27.7 [+27.1, +28.3] |  |
| scratch minus boosted trees | 100 | -11.7 [-12.2, -11.2] |  |
| scratch minus boosted trees | 1,000 | -4.2 [-4.7, -3.7] |  |
| scratch minus boosted trees | 10,000 | +3.6 [+3.2, +4.0] |  |
| scratch minus boosted trees | all | +8.1 [+7.7, +8.6] |  |
| pretrained minus scratch | 100 | +2.4 [+2.1, +2.7] | +0.0, +3.0, +4.0 |
| pretrained minus scratch | 1,000 | +0.0 [-0.2, +0.3] | +0.2, +0.0, -0.2 |
| pretrained minus scratch | 10,000 | -0.6 [-0.9, -0.1] | -0.6 |
| pretrained minus scratch | all | -0.0 [-0.3, +0.2] | -0.0 |
| pretrained with HH events minus scratch | 100 | +1.3 [+1.0, +1.6] | -1.2, +4.2, +0.9 |
| pretrained with HH events minus scratch | 1,000 | -0.2 [-0.5, +0.1] | -0.4, +0.5, -0.7 |

### Calibration

The ensemble posterior is the mean of the posteriors of five members. Single members range from 0.007 to 0.040 in calibration error at 10,000 labels and from 0.011 to 0.019 at 1,000 labels, so averaging five posteriors did not lower the error at 1,000 labels. Reliability curves lie above the diagonal at low and middle confidence, which means the posteriors are under-confident.

| 5-member ensemble | exact, % | top-3, % | ECE of members | ECE | Brier |
|---|---|---|---|---|---|
| scratch, 1,000 labels | 64.6 | 86.3 | 0.011 to 0.019 | 0.030 [0.025, 0.035] | 0.474 |
| scratch, 10,000 labels | 74.9 | 91.7 | 0.007 to 0.040 | 0.023 [0.019, 0.028] | 0.350 |
| pretrained, HHH and QCD, 1,000 labels | 64.9 | 86.4 | 0.011 to 0.039 | 0.024 [0.020, 0.029] | 0.468 |

![Reliability of the scratch ensembles](results/reliability.png)

Abstaining on the least confident events raises the accuracy of the rest. Coverage is the share of events that keep an answer.

| coverage | scratch, 1,000 labels, exact % | scratch, 10,000 labels, exact % |
|---|---|---|
| 1.0 | 64.6 | 74.9 |
| 0.9 | 69.2 | 79.7 |
| 0.8 | 73.5 | 84.1 |
| 0.7 | 77.7 | 88.0 |
| 0.6 | 81.9 | 91.6 |
| 0.5 | 86.2 | 94.7 |
| 0.4 | 90.4 | 97.0 |
| 0.3 | 94.0 | 98.4 |
| 0.2 | 96.7 | 99.4 |
| 0.1 | 99.1 | 99.9 |

### Controls

| control | exact accuracy, % |
|---|---|
| chance, mean of 1 over the legal assignments | 7.80 |
| most frequent true assignment per jet count | 20.74 |
| untrained network, seeds 0 to 2 | 9.3 to 13.4 |
| trained on shuffled labels | 28.26 |
| trained on random legal labels | 10.42 |

### Pretraining sanity

The masked loss is a squared error in standardised units on the hidden jets of the HHH and QCD test events. Predicting the mean scores about 1, and an untrained encoder does no better. The last two rows are the plus-hh corpus, where `hh_outside` holds the HH events outside the labelled subset.

| corpus | evaluated on | pretrained | untrained | predict the mean |
|---|---|---|---|---|
| hhh_train+qcd_train | hhh_test | 0.789 | 1.036 | 0.986 |
| hhh_train+qcd_train | qcd_test | 0.688 | 0.970 | 0.955 |
| hhh_train+qcd_train+hh_outside | hhh_test | 0.788 | 1.036 | 0.986 |
| hhh_train+qcd_train+hh_outside | qcd_test | 0.705 | 0.970 | 0.955 |

## Data and task

Each event holds 4 to 10 reconstructed jets (`INPUTS/Jets/*`, arrays of shape events by 10, float32, with a boolean `MASK` for the real jets). The inputs are pt and mass in GeV (the median mass of the true jet pairs is 116.2 GeV, near the Higgs mass), eta, phi and a b-tag that takes the values 0 and 1. In the HH test file the jets are listed by descending b-tag, so the loader sorts them by pt. It refuses the truth fields `flavor` and `matchedfj` and every field under `TARGETS`.

The targets `h1/b1`, `h1/b2`, `h2/b1` and `h2/b2` are jet slots in the file order, with -1 when a b-quark has no matched jet. The mask of a Higgs boson is true exactly when both of its slots are present (checked on the test file). An event is matched when both masks are true. The task is defined on matched events: 45.1% of the training subset and 44.7% of the test file (26,966 of 60,369 events). Unmatched events are not evaluated, so every accuracy below is conditional on matching.

Candidate jets are the first 8 by pt. All four target jets lie inside this set for 98.96% of the matched training events (96.52% with 7 jets, 99.75% with 9). Eight is the smallest size with at least 98.5%, chosen on training events. On the test file the share is 98.97%: the remaining matched events count as wrong, so no method can pass that bound.

An assignment picks four of the candidate jets and splits them into two pairs. Eight jets give 210 assignments and four jets give 3. Which Higgs boson is named first does not matter. The chance level of an event is one divided by its number of legal assignments.

Training events. A fixed-seed subset of 300,000 of the 1,149,438 events of `hh_mh125_training.h5` holds 135,306 matched events. Those whose four target jets lie among the first 8 jets are split into 2,000 validation events and a label pool of 131,896. The budgets of 100, 1,000 and 10,000 labels are drawn from the pool by seed, and "all" is the whole pool. The validation set sets the learning rate and the stopping step. It is never part of a training set. The test events are `hh_mh125_testing.h5` and nothing else.

Unlabelled events for pretraining are 300,000 events of `hhh_mh125_training.h5` (812,425 in the file) and the 102,367 events of `qcd_training.h5`, 402,367 events in all. A second corpus, named plus-hh, adds 300,000 HH events that are not in the labelled subset. The masked-jet loss is also computed on `hhh_mh125_testing.h5` and `qcd_testing.h5`.

## Models

Set model. Each jet becomes a token of six standardised numbers: log pt, eta, sin phi, cos phi, log(1 + mass) and the b-tag. A transformer encoder without position information (width 64, 3 layers, 4 heads, feed-forward width 128, pre-norm, no dropout) mixes the tokens, so the result does not depend on the order of the jets. A pair head, an MLP on the sum and the product of two jet embeddings plus three pair features (log of the pair mass over 125 GeV, delta R, log of the pair pt), gives a logit for each of the 28 jet pairs. The score of an assignment is the sum of the logits of its two pairs. A softmax over the legal assignments of the event gives the posterior used for accuracy, top-k and calibration. The network has 109,569 parameters.

Masked-jet pretraining. Hide 20 to 30% of the real jets of an event (at least one), replace their tokens by a learned mask token and regress their six standardised features with a squared error. The encoder is trained for 12,000 steps with batch 512 and peak learning rate 1e-3, once (seed 0). Fine-tuning starts from this encoder with a freshly initialised pair head.

Mass pairing, three variants. Each picks the assignment that minimises |m1 - 125| + |m2 - 125|, where m1 and m2 are the invariant masses of the two jet pairs, computed from the four-vectors with the jet mass. The first, `four_best_125`, searches the assignments of the four jets with the highest b-tag, ties broken by pt. `all_125` searches all assignments of the 8 candidate jets. `all_fitted` is `all_125` with the target mass replaced by the median mass of the true pairs in the label pool. A tie in the score counts against the method.

Boosted trees. scikit-learn `HistGradientBoostingClassifier` (learning rate 0.1, 31 leaves, at most 300 iterations) scores each pair from seven features: pair mass, pair pt, delta R, the two b-tags and the two jet pt values. As for the network, an assignment scores the sum of its two pair logits. The iteration count is chosen on the validation events. Training uses the same labelled events as the network at each budget, with seeds 0 to 2 at 100, 1,000 and 10,000 labels and seed 0 on all labels. The trees see pair features only, while the set model sees every jet of the event.

## Experiment

Label budgets are 100, 1,000, 10,000 and all 131,896. The scratch model has seeds 0, 1 and 2 at every budget. The pretrained model has seeds 0, 1 and 2 at 100 and 1,000 labels and seed 0 only at 10,000 and all labels, to fit the CPU time. For one seed, both arms use the same labelled subset, the same head initialisation and the same batch order, so they differ in the encoder weights only.

Training uses AdamW with weight decay 0.01, a linear warm-up over 5% of the steps and a cosine decay to a tenth of the peak rate. Step count and batch size depend on the budget: 300 steps of 100 events at 100 labels, 600 of 128 at 1,000, 2,000 of 256 at 10,000 and 3,000 of 256 on all labels. The state with the lowest validation loss is kept. Of 3e-4, 1e-3 and 3e-3, the peak learning rate 3e-4 gave the best validation loss at 1,000 labels (seed 0) for both arms. It is the smallest value tried, so a lower one might do better.

Ensembles have five members with seeds 0 to 4, at 1,000 and 10,000 labels for the scratch model and at 1,000 labels for the pretrained model. The ensemble posterior is the mean of the member posteriors.

Controls. A network trained on 10,000 labels that were shuffled among training events with the same number of jets keeps the label prior, which can lift it above chance. The other controls are a network trained on random legal labels, the exact accuracy of always naming the most frequent true assignment for the jet count, and untrained networks. The trained controls use the validation events with true labels to choose the stopping step.

Statistics. Intervals are percentile intervals at the 95% level from 2,000 bootstrap resamples of the test events. All quantities use the same resamples, and a difference between two methods is formed event by event. A method with seeds contributes the mean of its per-event outcomes over its seeds, so the interval covers the sampling of test events only. The range over seeds is printed next to it. Calibration uses 15 equal-mass bins on the top-1 probability. `docs/hypotheses.md` fixes the five hypotheses and their verdict rules. It was committed before any test event was scored, with one dated addition (the control diagnostics) made before the first test scoring.

## Checks

- `pytest -q` runs 92 tests with hand-calculated expectations: the number of assignments for 4, 5 and 10 jets, mass pairing on a hand-made four-jet event, exact accuracy, top-k, Brier score and expected calibration error on hand-made posteriors, the invariance of the posterior to the order of the jets, the loader on a small synthetic HDF5 file written with the real schema, and the guard that stops `flavor`, `matchedfj` and any `TARGETS` field from reaching the model.
- `python scripts/mutants.py` applies 25 hand-made faults one at a time to a copy of `src` and runs the tests against the copy. The result is `25 of 25 caught` in `results/mutants.txt`.
- The evaluation chain (training, evaluation, ensembles, report) was run on the validation events with shortened training before any test event was scored. That run only exercised the code, and none of its numbers appear here.
- `ruff check` and `ruff format --check` are clean.

## Reproduce

Python 3.11 or later; the runs here used Python 3.12 and CPU only.

```
pip install -e ".[dev]"
python scripts/download.py
python scripts/prepare.py
python scripts/pretrain.py
python scripts/finetune.py --plan lr
python scripts/finetune.py --plan main
python scripts/finetune.py --plan members
python scripts/finetune.py --plan control
python scripts/baselines.py --split test
python scripts/evaluate.py
python scripts/ensemble.py
python scripts/report.py --figures
```

`download.py` checks the md5 sums from the Zenodo record and `prepare.py` writes the fixed-seed subsets to `data/npz`. For the second corpus run `python scripts/pretrain.py --variant plus-hh` and `python scripts/finetune.py --plan variant` before `evaluate.py`. The timings in `results/finetune_runs.json` come with the load average at the end of each run.

## Limits

- The events are simulated, from one generator chain, with one Higgs mass and no detector variations. Pretraining and test come from the same simulator, so adaptation to real data is not tested.
- The inputs are reconstructed jets, not particles, and the b-tag has two values. Only the four-jet channel is studied, and only matched events are scored.
- The model is small (109,569 parameters) and lightly tuned: three learning rates at one budget and one seed, fixed step counts chosen to fit a CPU time box, and the best learning rate sat at the edge of the grid.
- At all labels the validation loss was still falling at the end of training (the best step was 3,000 of 3,000 for two of three seeds), so the accuracies at that budget are below what longer training would give.
- The boosted trees see pair features only and the set model sees every jet of the event, so the comparison mixes the model class with the information it is given. Event-level features for the trees were not tried.
- The label budgets are subsets of one training file, and the same pool of 131,896 events serves every budget.
- Pretraining ran once. The pretrained arm has three seeds only at 100 and 1,000 labels, and one seed at 10,000 and all labels.
- Intervals come from resampling test events. They do not cover seed or pretraining noise, and three seeds are few.
- Calibration is measured on test events from the same simulation. No recalibration was tried.
- Timings come from a shared laptop with a load average between 13 and 63.

License: Apache 2.0 for the code in this repository. The data are CC-BY 4.0 and belong to their authors.
