# Hypotheses

Written before any test file was used to compute a result for the assignment task. Training, the choice of learning rate and the stopping step use validation events cut from the training file only. The judging data are the matched events of `hh_mh125_testing.h5`.

## Rules shared by all hypotheses

- Exact accuracy is the share of test events whose highest-scored assignment is the true assignment of both Higgs bosons. An event whose four target jets are not among the candidate jets counts as wrong.
- Intervals are 95 percent percentile intervals from 2,000 bootstrap resamples of the test events. Every quantity uses the same resamples, and a difference between two methods is formed event by event.
- A model with seeds contributes the mean of its per-event outcomes over seeds 0, 1 and 2. The interval then covers the sampling of test events only, and the spread over seeds is reported next to it.
- The scratch model is the same network trained from random initialisation. It is the model of H1, H3, H4 and H5.
- A hypothesis is supported when the interval of its quantity lies on the stated side of the threshold, contradicted when it lies entirely on the other side, and inconclusive when it contains the threshold.

## H1 Learned model against mass pairing

Quantity: exact accuracy of the scratch model trained on all labels minus the exact accuracy of the best mass-pairing variant. The best variant is the one with the highest exact accuracy on the test events among the three variants, which makes the comparison harder for the model.

Threshold: a difference of at least 0.10. Supported if the lower end of the interval is at least 0.10, contradicted if the upper end is below 0.10.

## H2 Pretraining with few labels

Quantity: exact accuracy of the pretrained model minus the exact accuracy of the scratch model, for the same seeds, label subsets, head initialisation and batch order, at 100 labels and at 1,000 labels.

Threshold: a difference of at least 0.03 at either budget. Supported if at one budget the mean difference is at least 0.03 and the lower end of its interval is above 0. Contradicted if at both budgets the upper end is below 0.03. Otherwise inconclusive.

## H3 Ranked hypotheses

Quantity: top-3 accuracy minus top-1 accuracy of the scratch model trained on 1,000 labels.

Threshold: a difference of at least 0.10. Supported if the lower end of the interval is at least 0.10, contradicted if the upper end is below 0.10.

## H4 Calibration of the ensemble

Quantity: expected calibration error, 15 equal-mass bins on the top-1 posterior probability, of the ensemble of five scratch models (seeds 0 to 4) trained on 10,000 labels. The ensemble posterior is the mean of the posteriors of its members. The interval comes from resampling test events and recomputing the bins.

Threshold: at most 0.05. Supported if the upper end of the interval is at most 0.05, contradicted if the lower end is above 0.05.

## H5 Shuffled-label control

Quantity: exact accuracy of the scratch model trained on 10,000 labels that were shuffled among training events with the same number of jets, minus the exact chance level of each test event (one divided by its number of legal assignments). The checkpoint is chosen on true validation labels, which gives any real signal a chance to be selected.

Threshold: within 0.03 of chance. Supported if the whole interval lies between -0.03 and 0.03, contradicted if it lies entirely outside that band.

## Not hypotheses

The pretrained arm at 10,000 and all labels, the boosted-tree scorer at each budget, per-Higgs accuracy and top-2 accuracy, the Brier score, the reliability curves and the selective accuracy are reported without a threshold.

## Changes

2026-12-02, before any test event was scored: three diagnostics were added next to H5 and H5 itself is unchanged. They are a model trained on random legal labels, the exact accuracy of always naming the most frequent true assignment for the jet count, and the exact accuracy of untrained networks. Shuffling labels among events keeps the label prior, so a model could score above the exact chance level on a shuffled-label control without learning anything about the events. The diagnostics measure that effect.

2026-12-02, after the first test scoring and before the corrected runs were scored: the registered estimator for H2 averages seeds 0, 1 and 2 and resamples test events only, so its interval ignores the spread between seeds (at 100 labels the three seed differences of the first runs were +0.0, +3.0 and +4.0 points). It stays the registered rule, with its text, its quantity and its threshold of 0.03 unchanged. A seed-aware verdict is added next to it. It uses seeds 0 to 9 at both budgets, forms the paired difference for each seed, and takes a percentile interval from 2,000 resamples that draw the seeds first and then the test events. Both verdicts are reported, and the seed-aware one is named first when they differ. The accuracy and difference tables use the seed-aware interval as well.

2026-12-02, same date: the masked-jet pretraining of the first runs hid 20 to 30 percent of the jets of an event under one shared mask token, so the hidden jets of one event received identical predictions. The pretraining now hides one real jet per event. It was run again on the same corpus with the same number of steps, and every pretrained arm was run again with the same rules for the learning rate and the stopping step. H2 is judged on these runs only. The first version is not reported, and the second pretraining corpus that added HH events was dropped with it.

2026-12-02, after the corrected runs were scored and before the new control runs were scored: the shared rules average a model with seeds over seeds 0, 1 and 2, but the shuffled-label control of H5 had only seed 0, so H5 had been judged on one seed. The control was trained again for seeds 0, 1 and 2, each on the labelled subset of the scratch run with the same seed, and H5 is judged on the mean over these three seeds. Its quantity, its threshold and its rule are unchanged, and the seed 0 result of the first scoring is not reported.

2026-12-02, same date: two quantities were added next to registered ones, and no verdict rule changed. The attainable chance level gives zero to an event whose four target jets lie outside the candidate set, where the registered chance level gives it one divided by its number of legal assignments, and H5 reports its excess over both. The calibration error with tied confidences kept together is reported next to the registered one, because 15 equal-mass bins split a run of identical confidences by row order. The verdicts of H4 and H5 use the registered quantities. A check of the standardisation, the scratch model at 100 and 1,000 labels with statistics fitted on its labelled events only, is reported without a threshold.
