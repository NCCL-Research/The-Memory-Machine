# MM-06 reproducibility and image-disjoint results

**Status:** completed reproducibility run; exploratory computational result  
**Workflow:** `MM-06 Full Workbook Rerun`, runs 1 and 3  
**Source commit:** `7915803ede4d76cd8e4ff1cd79993b35781c4b1c` for the joint-generalization rerun  
**Artifact:** `mm06-aggregate-results` (13 aggregate CSV files in the joint-generalization rerun)

## Stimulus-source provenance

MM-06 now resolves stimulus images from the immutable upstream repository commit
`55f470787d96e5e0f13afafd7711db954d6ddd4a`, rather than the moving `master`
branch. The generated metadata records both the source repository and exact
revision. A future source update should change this pin deliberately and be
reported as a new stimulus-source version; existing result artifacts remain
tied to the revision recorded when they were generated.

## Execution validation

The GitHub Actions runs completed successfully. The regression-test suite, full public-workbook analysis, and aggregate-output publication all completed successfully.

The joint-generalization rerun used 30 encoder seed blocks and 10,000 bootstrap resamples. It exported aggregate CSV outputs only; raw workbooks, participant identifiers, and stimulus image files were not included in the artifact.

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
| Joint participant-and-image components | 1 |
| Joint participant-and-image-disjoint CV | Infeasible |

The image-disjoint evaluation used five-fold GroupKFold over connected components of the image co-occurrence graph. Each connected component was held out as a unit. Across the five folds, the number of shared images between train and test was **zero in every fold**.

This is image-disjoint evaluation, not participant-disjoint evaluation: all 38 participants appear in both the training and test partitions in each fold. The analysis therefore addresses stimulus-image leakage, but it does not establish generalization to unseen participants.

### Joint participant-and-image generalization

A second feasibility check constructed a bipartite graph linking each participant to every image-co-occurrence component represented in that participant's trials. Any participant or image component shared across trials links those trials transitively; a connected component must therefore remain wholly in either training or test data to prevent both forms of leakage.

The observed graph contained exactly **one joint component**, comprising all **38 participants** and all **134 image components**. Consequently, there are not enough independent groups to create a valid joint participant-and-image-disjoint cross-validation split. Joint CV was not run, and no weaker split was substituted.

This is a property of the current dataset's connectivity, not a software or workflow failure. The result means MM-06 cannot estimate performance on entirely unseen participants and entirely unseen image components simultaneously.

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
2. **Joint participant-and-image generalization is not estimable from this dataset.** All participants and image components belong to one connected bipartite component, so a leakage-safe joint split cannot be formed.
3. **The associative-model advantage was not established.** Willshaw k-WTA at threshold 0.75 performed nearly identically to its nearest-HOG sparse comparator on AUC, with paired intervals spanning zero.
4. **This is a computational comparison against behavioral ratings and visual baselines.** It is not evidence of hippocampal function, biological pattern completion, or neural equivalence.
5. **The image-disjoint evaluation is not participant-independent.** The 38 participants recur across folds, so claims about new-participant generalization are outside that analysis.
6. **Threshold results are exploratory.** The report does not select a threshold as a confirmatory winner.

## Next research step

Keep MM-06's result as a negative/neutral computational finding: image-disjoint validation is reproducible, but the associative stage has not shown an advantage over the nearest-HOG baseline, and joint participant-and-image generalization is infeasible in the current connected dataset.

A future dataset intended to estimate both forms of generalization must be designed with multiple independent participant–image blocks: participants in one block must not recur in another block, and image components must not cross block boundaries. The grouping and feasibility rules should be specified before data collection, not imposed after observing outcomes. Until such data exist, report participant-held-out and image-held-out analyses as distinct estimands rather than combining them into a claim of joint generalization.
