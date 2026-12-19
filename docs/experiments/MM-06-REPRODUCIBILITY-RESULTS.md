# MM-06 reproducibility and image-disjoint results

**Status:** completed reproducibility run; exploratory computational result  
**Workflow:** `MM-06 Full Workbook Rerun`, run 1  
**Source commit:** `09eec0e4c57e40af131e2a435ab95cd2b6f7a0fe`  
**Artifact:** `mm06-aggregate-results` (12 aggregate CSV files)

## Execution validation

The GitHub Actions run completed successfully. The regression-test workflow also completed successfully. The MM-06 job completed all of its steps, including dependency installation, the regression suite, the full public-workbook analysis, and aggregate-output publication.

The run used 30 encoder seed blocks and 10,000 bootstrap resamples. It exported aggregate CSV outputs only; raw workbooks, participant identifiers, and stimulus image files were not included in the artifact.

## Dataset and split diagnostics

| Quantity | Result |
|---|---:|
| Published final sample | 39 |
| Participants with valid target/lure trials | 38 |
| Valid target/lure trials | 1,814 |
| Unique stimulus images | 361 |
| Unique target/lure triplets | 227 |
| Connected image components | 134 |
| Image-disjoint CV | Feasible |

The image-disjoint evaluation used five-fold GroupKFold over connected components of the image co-occurrence graph. Each connected component was held out as a unit. Across the five folds, the number of shared images between train and test was **zero in every fold**.

This is image-disjoint evaluation, not participant-disjoint evaluation: all 38 participants appear in both the training and test partitions in each fold. The analysis therefore addresses stimulus-image leakage, but it does not establish generalization to unseen participants.

## Main image-disjoint results

Mean participant-level metrics from the five-fold image-disjoint evaluation:

| Model | Mean AUC | 95% interval |
|---|---:|---:|
| Human ratings | 0.6364 | 0.5995–0.6718 |
| HOG visual features | 0.5952 | 0.5640–0.6254 |
| Nearest-HOG sparse, k-WTA | 0.6210 | 0.5885–0.6518 |
| Willshaw, k-WTA, threshold 0.75 | 0.6201 | 0.5870–0.6524 |
| Willshaw, identity, threshold 1.00 | 0.6102 | 0.5777–0.6407 |

The paired comparison of Willshaw k-WTA at threshold 0.75 against nearest-HOG sparse k-WTA gave:

- AUC difference (Willshaw minus nearest-HOG): **−0.000887**, 95% CI **−0.006725 to 0.005197**.
- Brier-score difference: **+0.000891**, 95% CI **−0.000225 to 0.001944**.
- Log-loss difference: **+0.001999**, 95% CI **−0.000334 to 0.004251**.

All three paired intervals include zero. In this evaluation, the Willshaw associative stage did not demonstrate a measurable advantage over the matched nearest-HOG sparse baseline. The point estimates are very close; this should be described as no demonstrated advantage, not proof that the methods are equivalent.

Human ratings had higher mean AUC than the Willshaw k-WTA model (paired difference −0.016270, 95% CI −0.035160 to 0.003034 when expressed as Willshaw minus human ratings). Human ratings also had lower Brier score and log loss in the paired comparison; those differences favored human ratings.

## Interpretation and limits

1. **The image-leakage control passed.** No stimulus image was shared across training and test folds.
2. **The associative-model advantage was not established.** Willshaw k-WTA at threshold 0.75 performed nearly identically to its nearest-HOG sparse comparator on AUC, with paired intervals spanning zero.
3. **This is a computational comparison against behavioral ratings and visual baselines.** It is not evidence of hippocampal function, biological pattern completion, or neural equivalence.
4. **The evaluation is not participant-independent.** The 38 participants recur across folds, so claims about new-participant generalization are outside this analysis.
5. **Threshold results are exploratory.** The report does not select a threshold as a confirmatory winner.

## Next research step

Keep MM-06's result as a negative/neutral computational finding: image-disjoint validation is now reproducible, but the associative stage has not shown an advantage over the nearest-HOG baseline. Any next experiment should be motivated by a specific mechanism or limitation, not by tuning thresholds until a favorable score appears. A separate participant-held-out evaluation would answer a different generalization question and should be designed explicitly before being run.
