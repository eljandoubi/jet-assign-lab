# jet-assign-lab

On public simulated di-Higgs events, how well does a small set model assign the four b-jets to the two Higgs bosons compared with invariant-mass pairing, does pretraining on other processes help with few labels, and are the ranked assignment hypotheses calibrated?

The events are the Zenodo record 10.5281/zenodo.14277439 (Duarte, Li and Stamenkovic, CC-BY 4.0).

## Results

Masked-jet pretraining helps a little, by about 1 point at three of the four budgets, and not by the 3 points that H2 asked for. At 100 labels the pretrained models are ahead of the scratch models by 1.3 points [+0.3, +2.2] over ten seeds. The gain at 1,000 labels is 0.3 [-0.3, +0.9] over ten seeds, which is no clear gain. It is 1.1 [+0.4, +1.9] over five seeds at 10,000 labels and 1.0 [+0.8, +1.3] over three seeds on all labels. H2 asked for at least 3 points at 100 or at 1,000 labels, and both seed-aware intervals end below that, so H2 is contradicted. The registered rule, which averages seeds 0 to 2 and resamples test events only, gives the same verdict (+0.8 [+0.5, +1.1] at 100 labels and -0.3 [-0.6, -0.1] at 1,000 labels).

The gain is small next to the noise between seeds. At 100 labels the paired difference runs from -1.2 to +3.6 points over the ten seeds, with one seed above +3, and at 1,000 labels from -1.4 to +1.5. At 10,000 labels and on all labels it is positive for every seed. A t interval over the per-seed differences is wider in every case: [+0.09, +2.45] at 100 labels, [-0.39, +1.06] at 1,000, [-0.04, +2.15] at 10,000 and [+0.75, +1.33] on all labels. `results/evaluate_test.json` stores it next to each bootstrap interval. At 10,000 labels it includes zero, so that gain is not firmly separated from the noise. The standardisation statistics also move the scratch arm. Fitted on its labelled events only, instead of on the 300,000 sampled inputs, they lift the scratch model by 0.8 points [+0.6, +1.0] at 100 labels and by 0.1 [+0.0, +0.2] at 1,000 labels. Both numbers pair the variant with the main scratch run of each seed, over ten seeds. Against that variant the pretrained models are ahead by 0.5 points at 100 labels and 0.2 at 1,000 labels. These are means of the ten per-seed differences, with no interval, and 7 seeds of 10 are positive in each case. At 100 labels the choice of statistics for the scratch arm changes the gap by 0.8 of its 1.3 points. The pretrained arm was not trained with other statistics. Pretraining itself worked. The masked loss on the HHH and QCD test events is 0.54 and 0.49. The untrained encoder scores 1.04 and 0.96 and the zero vector 0.99 and 0.95. A constant fitted on the HHH and QCD training jets scores 0.99 and 0.92, and the mean of the visible jets of the same event 1.13 and 1.00. Its peak learning rate is higher than that of the scratch arm (1e-3 against 3e-4, each chosen on validation events), so the gain mixes the encoder weights with that choice. Because the encoder was pretrained once, no interval here covers the noise between pretraining runs.

The set model works once there are enough labels. With all 131,896 it reaches 77.0% exact accuracy against 49.3% for the best mass pairing (H1 supported, +27.7 points [+27.1, +28.3]). The boosted-tree pair scorer is better with few labels: 61.8% at 100 labels and 66.9% at 1,000, against 49.1% and 62.4% for the scratch set model over ten seeds. The set model passes the trees between 1,000 and 10,000 labels (72.3% against 68.6%), and the trees stop improving near 69%. At 100 labels the scratch set model is no better than mass pairing: -0.2 points [-1.2, +0.9] over ten seeds.

Two of the five hypotheses failed. H2 is described above. H5 failed because the networks trained on shuffled labels reach 27.0% exact accuracy on average over seeds 0 to 2 (25.4% to 28.3%), 19.2 points above chance [+18.7, +19.6], so the control did not fall to chance. Against the attainable chance level the excess is the same to one decimal. Part of the reason is the label prior: shuffling labels among events with the same number of jets keeps it, and the prior alone gives 20.7%. The shuffled-label models also keep the checkpoint with the best validation loss on true labels, and untrained networks already score between 9.3% and 13.4%. The b-tag is a further reason that fits the numbers. In the test events the jets are ordered by pt. The b-tag is set for 59.3% of the jets in slot 0 and for 15.5% in slot 7, and slot 0 holds one of the four true jets in 81.9% of the events (slot 7: 2.5%). The shuffled labels keep these slot frequencies. A network that cannot see the slot but can see the b-tag therefore has a reason to prefer b-tagged jets. That preference also fits the true labels: the mean b-tag is 0.68 for the four true jets and 0.05 for the other jets. Removing the b-tag from the inputs of the shuffled-label control was not tried. A control with no label prior, trained on random legal labels, reaches 10.3% on average over seeds 0 to 2 (9.7% to 10.7%), which is 2.49 points above chance [+2.29, +2.69], inside the 3 points of H5. That control was added before any test event was scored. Seed 0 of both controls was trained again for the last revision and gave its first result to the last digit. Seeds 1 and 2 were added after the first scoring and leave the verdict on H5 unchanged.

At 1,000 labels the right assignment is among the three best for 84.8% of the events and is the best one for 62.4% (ten seeds). On seeds 0 to 2 the difference is +22.2 points [+21.8, +22.6], above the 10 points of H3 (supported). The ensemble of five scratch models trained on 10,000 labels has an expected calibration error of 0.023 [0.019, 0.028] (H4 supported). Keeping tied confidences in one bin gives the same value.

![Exact assignment accuracy against the number of labels](results/label_budget.png)

Points are means over seeds: ten at 100 and 1,000 labels, five at 10,000 labels and three on all labels (the boosted trees have three at every budget). The bars run from the lowest to the highest seed. The scratch and pretrained points are shifted a little along the axis so that the bars do not overlap.

### Hypotheses

Thresholds are in `docs/hypotheses.md`. Estimates are in points of exact accuracy, except H4 (calibration error). H1, H3 and H5 follow the registered rule: the mean over seeds 0 to 2 and an interval from the test events. H4 uses its five-member ensemble and the same kind of interval. H2 has two rows, the registered rule and a seed-aware one over seeds 0 to 9 whose interval resamples the seeds and then the test events. They give the same verdict, and so does a t interval over the ten per-seed differences, which `results/evaluate_test.json` stores next to the seed-aware interval.

|  | quantity | estimate | threshold | verdict |
|---|---|---|---|---|
| H1 | exact accuracy, scratch at all labels minus best mass pairing | +27.7 [+27.1, +28.3] | at least 10 points | supported |
| H2 registered | exact accuracy, pretrained minus scratch, seeds 0 to 2 | 100: +0.8 [+0.5, +1.1]; 1,000: -0.3 [-0.6, -0.1] | at least 3 points | contradicted |
| H2 seed-aware | exact accuracy, pretrained minus scratch, seeds 0 to 9 | 100: +1.3 [+0.3, +2.2]; 1,000: +0.3 [-0.3, +0.9] | at least 3 points | contradicted |
| H3 | top-3 minus top-1 accuracy, scratch at 1,000 labels | +22.2 [+21.8, +22.6] | at least 10 points | supported |
| H4 | ECE of the 5-member scratch ensemble at 10,000 labels | 0.023 [0.019, 0.028]; ties together 0.023 [0.019, 0.028] | at most 0.05 | supported |
| H5 | exact accuracy minus chance, shuffled labels at 10,000, seeds 0 to 2 | +19.2 [+18.7, +19.6] | within 3 points | contradicted |

### Accuracy on the test events

Per-Higgs is the share of correct pairs. Seeds gives the lowest and the highest exact accuracy over seeds and, in brackets, the number of seeds. For every row with seeds the interval resamples the seeds and then the test events. The first chance row is the registered formula, the mean of one over the number of legal assignments. A second row gives no credit to the 278 matched test events whose four target jets lie outside the candidate set. The last two rows are the normaliser check: the scratch model with standardisation statistics fitted on its labelled events only.

| method | exact, % [95% interval] | per-Higgs | top-2 | top-3 | seeds, lowest to highest (number) |
|---|---|---|---|---|---|
| chance, registered formula | 7.800 |  |  |  |  |
| chance, no credit outside the candidate set | 7.795 |  |  |  |  |
| mass pairing, four_best_125 | 49.3 [48.7, 49.8] | 60.6 | 54.8 | 56.2 |  |
| mass pairing, all_125 | 40.6 [40.1, 41.2] | 55.6 | 55.8 | 64.5 |  |
| mass pairing, all_fitted | 44.2 [43.7, 44.8] | 59.4 | 59.3 | 67.6 |  |
| boosted trees, 100 labels | 61.8 [61.0, 62.6] | 73.8 | 75.2 | 81.5 | 61.0 to 62.2 (3) |
| boosted trees, 1,000 labels | 66.9 [66.3, 67.4] | 77.4 | 80.0 | 85.7 | 66.8 to 67.0 (3) |
| boosted trees, 10,000 labels | 68.6 [68.0, 69.1] | 78.8 | 81.9 | 87.4 | 68.5 to 68.6 (3) |
| boosted trees, all labels | 68.9 [68.4, 69.5] | 79.0 | 82.2 | 87.7 | 68.9 to 69.0 (3) |
| scratch, 100 labels | 49.1 [48.1, 50.2] | 59.9 | 65.7 | 73.8 | 47.2 to 52.1 (10) |
| scratch, 1,000 labels | 62.4 [61.8, 63.1] | 71.5 | 78.2 | 84.8 | 61.5 to 63.9 (10) |
| scratch, 10,000 labels | 72.3 [71.6, 73.0] | 79.8 | 85.7 | 90.5 | 71.2 to 73.0 (5) |
| scratch, all labels | 77.0 [76.5, 77.5] | 83.5 | 88.5 | 92.5 | 76.9 to 77.1 (3) |
| pretrained, 100 labels | 50.4 [49.2, 51.5] | 60.4 | 66.3 | 74.4 | 46.7 to 52.6 (10) |
| pretrained, 1,000 labels | 62.8 [62.2, 63.3] | 71.8 | 78.4 | 84.8 | 62.1 to 63.8 (10) |
| pretrained, 10,000 labels | 73.4 [72.8, 74.0] | 80.7 | 86.2 | 90.8 | 72.5 to 73.7 (5) |
| pretrained, all labels | 78.1 [77.6, 78.5] | 84.4 | 89.3 | 93.0 | 78.0 to 78.1 (3) |
| scratch, 100 labels, normaliser from the labelled events | 49.9 [48.9, 51.0] | 60.6 | 66.6 | 74.6 | 47.7 to 52.7 (10) |
| scratch, 1,000 labels, normaliser from the labelled events | 62.5 [62.0, 63.2] | 71.6 | 78.4 | 84.9 | 61.9 to 63.8 (10) |

### Paired differences

Differences are formed per seed and event on the same test events, and the interval resamples the seeds and then the events. Against the boosted trees a difference uses the seeds that both have. For one seed, the pretrained and scratch models share the label subset, the head initialisation and the batch order. The interval of a difference here can differ a little from the registered interval of the same quantity in the hypothesis table. The last two rows pair the scratch model standardised with the statistics of its labelled events with the main scratch model of the same seed.

| difference in exact accuracy | labels | points [95% interval] | seeds, lowest to highest (number) |
|---|---|---|---|
| scratch minus best mass pairing | 100 | -0.2 [-1.2, +0.9] | -2.0 to +2.8 (10) |
| scratch minus best mass pairing | 1,000 | +13.1 [+12.5, +13.8] | +12.2 to +14.6 (10) |
| scratch minus best mass pairing | 10,000 | +23.1 [+22.2, +23.8] | +21.9 to +23.7 (5) |
| scratch minus best mass pairing | all | +27.7 [+27.1, +28.4] | +27.6 to +27.8 (3) |
| scratch minus boosted trees | 100 | -11.7 [-14.1, -9.2] | -14.3 to -9.0 (3) |
| scratch minus boosted trees | 1,000 | -4.2 [-4.9, -3.5] | -4.8 to -3.8 (3) |
| scratch minus boosted trees | 10,000 | +3.6 [+2.6, +4.5] | +2.5 to +4.4 (3) |
| scratch minus boosted trees | all | +8.1 [+7.6, +8.6] | +7.9 to +8.2 (3) |
| pretrained minus scratch | 100 | +1.3 [+0.3, +2.2] | -1.2 to +3.6 (10) |
| pretrained minus scratch | 1,000 | +0.3 [-0.3, +0.9] | -1.4 to +1.5 (10) |
| pretrained minus scratch | 10,000 | +1.1 [+0.4, +1.9] | +0.3 to +2.5 (5) |
| pretrained minus scratch | all | +1.0 [+0.8, +1.3] | +1.0 to +1.2 (3) |
| scratch with the normaliser of its labelled events minus scratch | 100 | +0.8 [+0.6, +1.0] | +0.5 to +1.4 (10) |
| scratch with the normaliser of its labelled events minus scratch | 1,000 | +0.1 [+0.0, +0.2] | -0.1 to +0.5 (10) |

### Calibration

The ensemble posterior is the mean of the posteriors of five members. Averaging lowered the Brier score in all four cells, but not always the calibration error. For the scratch model at 1,000 labels the ensemble has an ECE of 0.030, above every member (0.011 to 0.019). The scratch ensemble at 10,000 labels (0.023) and the pretrained ensemble at 1,000 labels (0.013) lie inside the range of their members, and the pretrained ensemble at 10,000 labels (0.013) is below every member (0.025 to 0.045). In every cell 12 to 15 of the 15 reliability bins have an accuracy above the confidence, so the posteriors are under-confident. For the scratch ensemble at 10,000 labels, keeping tied confidences in one bin gives 0.023 [0.019, 0.028], the same value as the registered one. The other three cells were not computed that way.

| 5-member ensemble | exact, % | top-3, % | ECE of members | ECE | Brier of members | Brier | bins above the diagonal |
|---|---|---|---|---|---|---|---|
| scratch, 1,000 labels | 64.6 | 86.3 | 0.011 to 0.019 | 0.030 [0.025, 0.035] | 0.493 to 0.505 | 0.474 | 15 of 15 |
| scratch, 10,000 labels | 74.9 | 91.7 | 0.007 to 0.040 | 0.023 [0.019, 0.028] | 0.370 to 0.395 | 0.350 | 12 of 15 |
| pretrained, 1,000 labels | 65.1 | 86.6 | 0.006 to 0.044 | 0.013 [0.010, 0.019] | 0.487 to 0.505 | 0.467 | 13 of 15 |
| pretrained, 10,000 labels | 75.8 | 92.0 | 0.025 to 0.045 | 0.013 [0.011, 0.018] | 0.363 to 0.378 | 0.336 | 12 of 15 |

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

The trained controls give the mean over seeds 0 to 2 and, in the last column, the lowest and the highest seed. Both chance rows are the ones of the accuracy table.

| control | exact accuracy, % | seeds, lowest to highest (number) |
|---|---|---|
| chance, mean of 1 over the legal assignments | 7.800 |  |
| chance, no credit outside the candidate set | 7.795 |  |
| most frequent true assignment per jet count | 20.74 |  |
| untrained network, seeds 0 to 2 | 9.3 to 13.4 |  |
| trained on shuffled labels | 26.96 | 25.4 to 28.3 (3) |
| trained on random legal labels | 10.29 | 9.7 to 10.7 (3) |

The b-tag rate counts the real jets of the 26,966 matched test events in each pt slot. The true-jet share counts the 26,688 of these events whose four target jets lie among the first 8 jets.

| pt slot | jets with the b-tag set, % | events where the slot is a true jet, % |
|---|---|---|
| 0 | 59.3 | 81.9 |
| 1 | 60.9 | 84.6 |
| 2 | 56.6 | 80.7 |
| 3 | 50.4 | 74.8 |
| 4 | 36.6 | 46.2 |
| 5 | 26.9 | 21.4 |
| 6 | 19.8 | 7.8 |
| 7 | 15.5 | 2.5 |

### Pretraining sanity

The masked loss is a squared error in standardised units on one hidden jet per event, the same jets in every column, for the HHH and QCD test events. Features are standardised with HH statistics, so the zero vector is the mean of the HH jets. The fitted constant is the vector that minimises the masked loss on the HHH and QCD training jets: the mean over events of the mean jet. Both constants and an untrained encoder score between 0.92 and 1.04, and the mean of the visible jets of the same event does worse than both constants. The pretrained encoder reaches 0.54 and 0.49.

| evaluated on | pretrained | untrained | zero vector (the HH mean) | constant fitted on HHH and QCD training jets | mean of the visible jets |
|---|---|---|---|---|---|
| hhh_test | 0.540 | 1.042 | 0.987 | 0.993 | 1.129 |
| qcd_test | 0.485 | 0.960 | 0.951 | 0.922 | 1.003 |

## Data and task

Each event holds 4 to 10 reconstructed jets (`INPUTS/Jets/*`, arrays of shape events by 10, float32, with a boolean `MASK` for the real jets). The inputs are pt and mass in GeV (the median mass of the true jet pairs is 116.2 GeV, near the Higgs mass), eta, phi and a b-tag that takes the values 0 and 1. In the HH test file the jets are listed by descending b-tag, so the loader sorts them by pt. It refuses the truth fields `flavor` and `matchedfj` and every field under `TARGETS`.

The targets `h1/b1`, `h1/b2`, `h2/b1` and `h2/b2` are jet slots in the file order, with -1 when a b-quark has no matched jet. The mask of a Higgs boson is true exactly when both of its slots are present (checked on the test file). An event is matched when both masks are true. The task is defined on matched events: 45.1% of the training subset and 44.7% of the test file (26,966 of 60,369 events). Unmatched events are not evaluated, so every accuracy below is conditional on matching.

Candidate jets are the first 8 by pt. All four target jets lie inside this set for 98.96% of the matched training events (96.52% with 7 jets, 99.75% with 9). Eight is the smallest size with at least 98.5%, chosen on training events. On the test file the share is 98.97%: the remaining matched events count as wrong, so no method can pass that bound.

An assignment picks four of the candidate jets and splits them into two pairs. Eight jets give 210 assignments and four jets give 3. Which Higgs boson is named first does not matter. The chance level of an event is one divided by its number of legal assignments. The registered chance level is the mean of this over the matched test events, including the 278 events whose four target jets lie outside the candidate set. No method can score on those, so the attainable chance level gives them zero. Both levels are in the accuracy table.

Training events. A fixed-seed subset of 300,000 of the 1,149,438 events of `hh_mh125_training.h5` holds 135,306 matched events. Those whose four target jets lie among the first 8 jets are split into 2,000 validation events and a label pool of 131,896. The budgets of 100, 1,000 and 10,000 labels are drawn from the pool by seed, and "all" is the whole pool. The validation set sets the learning rate and the stopping step. It is never part of a training set. The test events are `hh_mh125_testing.h5` and nothing else.

Unlabelled events for pretraining are 300,000 events of `hhh_mh125_training.h5` (812,425 in the file) and the 102,367 events of `qcd_training.h5`, 402,367 events in all. The masked-jet loss is also computed on `hhh_mh125_testing.h5` and `qcd_testing.h5`.

## Models

Set model. Each jet becomes a token of six standardised numbers: log pt, eta, sin phi, cos phi, log(1 + mass) and the b-tag. A transformer encoder without position information (width 64, 3 layers, 4 heads, feed-forward width 128, pre-norm, no dropout) mixes the tokens, so the result does not depend on the order of the jets. A pair head gives a logit for each of the 28 jet pairs. It is an MLP on the sum and the product of the two jet embeddings plus three pair features. They are log((m + 1) / 126) for the pair mass m in GeV, delta R divided by 3, and log((pt + 1) / 101) for the pair pt in GeV. The score of an assignment is the sum of the logits of its two pairs. A softmax over the legal assignments of the event gives the posterior used for accuracy, top-k and calibration. The network has 109,569 parameters.

Standardisation. The six features are standardised with their mean and standard deviation over the real jets (up to 10 per event) of the 300,000 sampled events of `hh_mh125_training.h5`, matched or not. These statistics use no label and nothing from the test file, but they include the validation inputs and every unlabelled training event, so a model with 100 labels does not start from those 100 events alone. The pretraining on HHH and QCD events uses the same statistics. The scratch model at 100 and 1,000 labels was also trained with statistics fitted on the labelled events of each run only (see Experiment).

Masked-jet pretraining. One real jet of each event, drawn uniformly, is replaced by a learned mask token, and a small MLP head on the encoder regresses its six standardised features with a squared error. The hidden jet is the only token that carries the mask, so its prediction cannot be shared with another hidden jet, and the model refuses any other number of hidden jets. The encoder is trained for 12,000 steps with batch 512 and peak learning rate 1e-3, once (seed 0), on the 402,367 events of HHH-train and QCD-train. Fine-tuning starts from this encoder with a freshly initialised pair head. A first version hid 20 to 30% of the jets of an event under one shared mask token, so that hidden jets of the same event received identical predictions; it, and a second corpus that added HH events with the same masking, are not reported.

Mass pairing, three variants. Each picks the assignment that minimises |m1 - 125| + |m2 - 125|, where m1 and m2 are the invariant masses of the two jet pairs, computed from the four-vectors with the jet mass. The first, `four_best_125`, searches the assignments of the four jets with the highest b-tag, ties broken by pt. `all_125` searches all assignments of the 8 candidate jets. `all_fitted` is `all_125` with the target mass replaced by the median mass of the true pairs in the label pool.

Boosted trees. scikit-learn `HistGradientBoostingClassifier` (learning rate 0.1, 31 leaves, at most 300 iterations) scores each pair from seven features: pair mass, pair pt, delta R, the two b-tags and the two jet pt values. As for the network, an assignment scores the sum of its two pair logits. The iteration count is chosen on the validation events. Training uses the same labelled events as the network at each budget, with seeds 0 to 2 at every budget. The trees see pair features only, while the set model sees every jet of the event.

## Experiment

Label budgets are 100, 1,000, 10,000 and all 131,896. Both arms have seeds 0 to 9 at 100 and at 1,000 labels, seeds 0 to 4 at 10,000 labels and seeds 0 to 2 on all labels; the large budgets get fewer seeds because their runs are longer. For one seed, both arms use the same labelled subset, the same head initialisation and the same batch order, so they differ in the encoder weights and in the peak learning rate chosen for each arm.

Training uses AdamW with weight decay 0.01, a linear warm-up over 5% of the steps and a cosine decay to a tenth of the peak rate. Step count and batch size depend on the budget: 300 steps of 100 events at 100 labels, 600 of 128 at 1,000, 2,000 of 256 at 10,000 and 3,000 of 256 on all labels. The state with the lowest validation loss is kept. Of 3e-4, 1e-3 and 3e-3, the peak learning rate with the lowest validation loss at 1,000 labels (seed 0) was 3e-4 for the scratch model and 1e-3 for the pretrained model, and each arm keeps its value at every budget. The scratch value is the smallest one tried, so a lower one might do better.

Ensembles have five members with seeds 0 to 4, at 1,000 and 10,000 labels for both arms. The ensemble posterior is the mean of the member posteriors.

Normaliser check. The scratch model at 100 and 1,000 labels was trained again, with seeds 0 to 9, on the same labelled subsets, head initialisations and batch orders as the main scratch runs. Each run fits the statistics on its labelled events, and the validation and test events are standardised with them. Each change in exact accuracy is paired with the main scratch run of the same seed. The pretrained arm, the larger budgets and the pretraining corpus were not repeated.

Controls. A network trained on 10,000 labels that were shuffled among training events with the same number of jets keeps the label prior, which can lift it above chance. Seeds 0, 1 and 2 each use the labelled subset of the scratch run with that seed, and H5 is judged on the mean over them. The other controls are a network trained on random legal labels (also seeds 0 to 2), the exact accuracy of always naming the most frequent true assignment for the jet count, and untrained networks. The trained controls use the validation events with true labels to choose the stopping step.

Statistics. Intervals are percentile intervals at the 95% level from 2,000 bootstrap resamples. For a method with seeds, each resample draws the seeds with replacement and then the test events with replacement, so the interval covers the noise between seeds and the sampling of test events. A difference between two methods is formed per seed and event on the same label subsets. The seeds are fine-tuning seeds: the encoder was pretrained once, so the noise between pretraining runs is not covered. All quantities use the same event resamples. A tie for the top score counts against the method in every measure: the truth then ranks after the tied assignments, and per-Higgs accuracy takes the tied assignment with the fewest true pairs. Calibration uses 15 equal-mass bins on the top-1 probability. A bin edge can cut a run of identical confidences, so the registered value depends on the row order of such a run. A second value keeps a run of identical confidences in the bin that holds its first member. The verdict of H4 uses the registered value, and both are reported. `docs/hypotheses.md` fixes the five hypotheses and their verdict rules. The verdicts follow that registered rule, which averages seeds 0 to 2 for a model with seeds and resamples test events only. H2 gets a second, seed-aware verdict from seeds 0 to 9. The file was committed before any test event was scored. It has five dated additions. The control diagnostics came before the first test scoring, and the seed-aware verdict and the corrected pretraining after it and before the corrected runs were scored. The three-seed shuffled-label control and the added quantities came after the corrected runs were scored and before the new control runs were scored. No threshold or verdict rule moved.

## Checks

- `pytest -q` runs 163 tests with hand-calculated expectations: the number of assignments for 4, 5 and 10 jets, mass pairing on a hand-made four-jet event, exact accuracy, top-k, per-Higgs accuracy, the tie rule and illegal assignments on hand-made scores (an illegal truth counts as a miss in every top-k), the attainable chance level, Brier score and expected calibration error on hand-made posteriors with and without tied confidences kept together, the bootstrap over seeds, the invariance of the posterior to the order of the jets, the loader on a small synthetic HDF5 file written with the real schema, the guard that stops `flavor`, `matchedfj` and any `TARGETS` field from reaching the model, the mass and pt columns of the pair table against hand values, the candidate width that `prepare.py` stores and the other scripts read, one hidden jet per event in the masked pretraining with its losses and the fitted constant against hand values, `build_model`, `mean_loss`, and the pair scorer on padded jets and events without a truth. The evaluation and the ensemble run on stubbed predictions, without training, to check the verdicts at and around each threshold (H2 at 0.03), the registered seeds 0 to 2, the runs each section asks for, the pairing of the normaliser check, the control diagnostics and the ensemble posterior as the mean of all the members. The fine-tuning plans are tested for the seeds of the controls, the standardisation statistics of each plan and the absence of validation events from every training set.
- `python scripts/mutants.py` applies 66 hand-made faults one at a time to a copy of `src`, `scripts`, `tests` and `docs` and runs the tests of the changed file against the copy. The result is `66 of 66 caught` in `results/mutants.txt`. The faults added for the last revision swap the mass and pt columns of the pair table, change the registered seeds and the H2 threshold, replace the ensemble mean by one member, draw the validation events from the label pool, and break the tied-confidence ECE, the illegal-truth rule, the attainable chance, the fitted constant, the stored width, the normaliser of the plans and the section choice and the H5 inputs of `evaluate.py`. `tests/test_evaluate.py` alone catches the changed seeds and the changed H2 threshold.
- Before the full runs, the pretraining script ran for 40 steps and the fine-tuning script with its steps divided by 50. Those runs only exercised the code, and none of their numbers appear here.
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
python scripts/finetune.py --plan normaliser
python scripts/baselines.py --split test
python scripts/evaluate.py
python scripts/ensemble.py
python scripts/btag_slots.py
python scripts/report.py --figures
```

`download.py` checks the md5 sums from the Zenodo record and `prepare.py` writes the fixed-seed subsets to `data/npz`, with the candidate width in `data/npz/prepared.json`. `evaluate.py` and `ensemble.py` recompute every section and cell. `evaluate.py --sections controls normaliser` and `ensemble.py --cells scratch_n10000` recompute only those parts and keep the rest of the results file. The timings in `results/finetune_runs.json` come with the load average at the end of each run.

Provenance. The records and test scores come from a full run of this pipeline and from a later partial re-run. The re-run trained again the pretraining, the learning-rate search, the scratch models at 100, 1,000 and 10,000 labels (seeds 0 to 9, 0 to 9 and 0 to 4) and seed 0 of both controls. It also added the normaliser check and seeds 1 and 2 of both controls. All 33 records trained again equal their first record in best step, validation loss and validation accuracy, the pretraining losses are the same, and the 22 models scored again gave the same test accuracies to the last digit. The scratch ensemble at 10,000 labels was scored again and gave the same values apart from the tied-confidence ECE that was added. The pretrained arm, the scratch and pretrained runs on all labels, the boosted trees and the other ensemble cells keep their results from the first run, because the full pipeline did not fit the time and CPU budget of the revision.

## Limits

- The events are simulated, from one generator chain, with one Higgs mass and no detector variations. Pretraining and test come from the same simulator, so adaptation to real data is not tested.
- The inputs are reconstructed jets, not particles, and the b-tag has two values. Only the four-jet channel is studied, and only matched events are scored.
- The model is small (109,569 parameters) and lightly tuned: three learning rates at one budget and one seed for each arm, fixed step counts chosen to fit a CPU time box, and the best learning rate of the scratch model sat at the edge of the grid. The two arms ended with different learning rates, so part of their difference may come from that choice.
- At all labels the validation loss was still falling at the end of training (the best step was 3,000 of 3,000 for two of three scratch seeds and one of three pretrained seeds), so the accuracies at that budget are below what longer training would give.
- The boosted trees see pair features only and the set model sees every jet of the event, so the comparison mixes the model class with the information it is given. Event-level features for the trees were not tried.
- The label budgets are subsets of one training file, and the same pool of 131,896 events serves every budget.
- The standardisation statistics come from the 300,000 sampled HH training inputs, validation inputs included, and the pretraining uses them too. Refitting them on the labelled events was tried for the scratch model at 100 and 1,000 labels only. The pretrained arm and the larger budgets were not repeated with other statistics.
- The encoder was pretrained once (seed 0), so the noise between pretraining runs is not measured. The seeds of the pretrained arm vary the fine-tuning only. It has ten seeds at 100 and 1,000 labels, five at 10,000 labels and three on all labels.
- Intervals cover the sampling of test events and, for methods with seeds, the noise between seeds. They do not cover pretraining noise, and three seeds (the boosted trees, and both arms on all labels) or five seeds (10,000 labels) are few for a bootstrap over seeds.
- Calibration is measured on test events from the same simulation. No recalibration was tried.
- Timings come from a shared laptop. The load average stored with the fine-tuning runs lies between 4.3 and 43.0 and the one stored with the pretraining between 10.6 and 18.5, so the stored seconds mix the cost of a method with the state of the machine.

License: Apache 2.0 for the code in this repository. The data are CC-BY 4.0 and belong to their authors.
