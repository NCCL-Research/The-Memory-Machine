# MM-08 — Independent Generalization Across Participants and Images

**Status:** Design proposal; no dataset selected and no confirmatory analysis started  
**Predecessor:** MM-06 visual-feature and associative-memory evaluation  
**Related work:** MM-07A encoding-history traceability audit  
**Branch:** `feat/mm08-independent-generalization-design`

## 1. Why this is MM-08

The repository already distinguishes MM-07A, an encoding-history traceability audit, from the planned MM-07 episodic-memory model. This independent-generalization evaluation is therefore assigned MM-08 to avoid silently redefining an existing research milestone.

MM-06 established image-disjoint evaluation, but its participant–image bipartite graph had one connected component. It therefore could not estimate performance on simultaneously unseen participants and unseen image components. MM-08 will address that evaluation limitation without changing the interpretation of MM-06.

## 2. Research question

**How well do computational models of visual-memory-related behaviour predict outcomes for participants and image components that were both absent from model development?**

The primary estimand is out-of-block predictive performance when an entire pre-defined participant–image block is held out from every stage of model development.

This is a computational generalization question. It is not a test of hippocampal function or a claim of biological equivalence.

## 3. Objectives

1. Identify an existing, appropriately licensed dataset whose structure supports independent participant–image blocks.
2. Define the block structure and eligibility rules before inspecting confirmatory outcomes.
3. Implement grouped evaluation that holds out whole blocks.
4. Enforce participant and image-component separation across all training, tuning, preprocessing, and test stages.
5. Compare the MM-06 baselines under the same data and split rules.
6. Quantify uncertainty at the independent-block level and report feasibility honestly.

## 4. Hypotheses and comparisons

### Primary feasibility question

Can the candidate dataset support multiple independent participant–image blocks, with sufficient observations and outcome variation in both development and held-out data?

This is a design gate, not a performance hypothesis.

### Primary predictive question

Do the pre-specified computational baselines achieve predictive performance above the appropriate no-information reference on held-out blocks?

### Secondary comparative question

Does the Willshaw associative-memory stage improve predictive performance over the matched nearest-HOG sparse k-WTA baseline on held-out blocks?

No directional advantage is assumed. MM-06 did not establish such an advantage, and MM-08 must not presuppose one.

## 5. Dataset eligibility and block structure

A candidate dataset is eligible only if its provenance, licence, task design, participant structure, image identities, and outcome definitions can be documented.

Each independent block must contain:
- A participant set used only in that block.
- An image-component set used only in that block.
- Behavioural observations connecting participants and image components within that block.

Across blocks:
- No participant may occur in more than one block.
- No image component may occur in more than one block.
- Duplicate or near-duplicate stimuli must be assigned to the same image component.
- All observations for a participant and all linked image components must remain together.

A bipartite graph connecting participants to image components is a useful audit. Its connected components identify indivisible units under the no-crossing rule. However, a graph with one connected component is not eligible for joint independent-block evaluation. Do not split a connected component after observing outcomes merely to manufacture folds.

### Dataset audit report

For every candidate, record:
- Dataset name, source, version, licence, and citation.
- Task and outcome definitions.
- Number of participants and observations.
- Number of unique images and image components.
- Participant–image graph node, edge, and connected-component counts.
- Block sizes and outcome coverage per block.
- Missingness and exclusion rules.
- Whether the split design is feasible without leakage.
- Any restrictions on redistribution or derived outputs.

No dataset is selected in this design document. Selection requires a separate, source-grounded audit.

## 6. Evaluation protocol

### Primary: held-out independent blocks

Use outer cross-validation over the pre-defined independent blocks. Each outer test fold contains one or more complete blocks. Its participants and image components must be absent from the corresponding training data.

The number of folds and the number of blocks per fold must be determined by the number and sizes of eligible blocks, not assumed to be five.

If the number of independent blocks is too small for stable model development and evaluation, stop at feasibility or use a clearly labelled exploratory analysis. Do not report an unstable split as confirmatory evidence.

### Model development within each outer fold

All fitted transformations and choices must be learned from the outer training data only:
- Feature scaling, selection, or dimensionality reduction.
- Model fitting.
- Hyperparameter selection.
- Threshold selection.
- Calibration.
- Any data-driven feature or stimulus filtering.

Use grouped inner validation over the outer training blocks when there are enough independent blocks to support it. If not, pre-specify fixed model settings or report that nested tuning is infeasible. The outer test fold must never guide model selection.

### Separate estimands

If supported by the dataset, participant-disjoint-only and image-disjoint-only analyses may be reported as secondary evaluations. They must be labelled separately. Neither is a substitute for the primary joint held-out-block estimand.

## 7. Model set

Preserve the MM-06 model families where their input and outcome definitions are compatible:

1. HOG visual-feature baseline.
2. Nearest-HOG sparse k-WTA baseline.
3. Willshaw k-WTA associative-memory condition.
4. Willshaw identity condition.
5. A no-information reference appropriate to the outcome.

Human behavioural ratings may be included only if their role is unambiguous and does not leak held-out outcomes into model inputs. They must not be treated as a deployable predictor if they are the outcome or contain information unavailable at prediction time.

All models must use the same outer folds and comparable information. Any model that cannot be fit without violating the split rules must be excluded with the reason documented.

## 8. Outcomes and metrics

Retain metrics compatible with MM-06 where appropriate:
- ROC-AUC, when both outcome classes are present.
- Brier score.
- Log loss.

Also report:
- Per-block metrics and sample sizes.
- Pooled out-of-fold metrics, clearly distinguished from block-level summaries.
- Calibration diagnostics where sample size permits.
- Performance variability across independent blocks.
- The number of blocks contributing to each metric.

Do not calculate or interpret AUC for a test block containing only one outcome class. Predefine how such blocks are handled and report their count; do not silently discard them.

## 9. Statistical analysis

The independent block is the primary unit for uncertainty and generalization claims. Individual trials within a block are not independent replicates of the block-level generalization process.

The analysis plan must:
- Predefine the primary metric and primary model comparison.
- Report effect estimates and uncertainty intervals.
- Respect block clustering when estimating uncertainty.
- Avoid trial-level bootstrap procedures that treat correlated trials as independent.
- Report all eligible blocks, including blocks with unusable outcome distributions.
- Distinguish failure to establish an advantage from evidence of equivalence.

Before confirmatory analysis, run simulation-based feasibility and precision analyses using plausible block counts, block sizes, class balance, and between-block variability. Do not invent a universal minimum sample size or promise adequate power without this analysis.

## 10. Leakage and integrity tests

The evaluation pipeline must fail if any of the following occur:
- A participant appears in both outer training and test data.
- An image component appears in both outer training and test data.
- A duplicate or near-duplicate image crosses the split.
- A fitted preprocessing step uses held-out data.
- Hyperparameter, threshold, or model selection uses outer-test outcomes.
- Test outcomes enter feature construction or prediction inputs.
- A split assignment changes without a recorded design/version update.

Tests must cover both valid and deliberately invalid synthetic split examples. Exported audit artifacts should use pseudonymous identifiers or aggregate summaries and must not expose raw participant identifiers or restricted stimulus files.

## 11. Reproducibility

Each run should record:
- Dataset source, version, licence, and checksum where permitted.
- Split specification and block assignment version.
- Model and preprocessing configuration.
- Random seeds and software versions.
- Exclusion and missing-data decisions.
- Per-block predictions and aggregate metrics, subject to dataset terms.
- Leakage-test results.

Use immutable dataset versions where possible. Do not overwrite raw inputs or prior experiment outputs.

## 12. Ethics and data governance

Prefer existing public datasets with clear research permissions. Public availability does not automatically mean unrestricted redistribution or unrestricted reuse.

Any new human-participant data collection requires appropriate institutional ethics review, informed consent, and qualified adult/institutional supervision. Do not recruit participants or collect identifiable data before those requirements are met.

## 13. Interpretation boundaries

MM-08 evaluates computational prediction on held-out participant–image blocks. It does not, by itself, establish:
- Hippocampal function or a neural mechanism.
- Biological pattern separation or pattern completion.
- Neural equivalence.
- Clinical, diagnostic, or individual-level utility.

A positive result supports generalization only to the population and stimulus/task distribution represented by the eligible dataset. A negative or inconclusive result is a valid outcome and must be reported.

## 14. Milestones and decision gates

| Milestone | Deliverable | Gate |
|---|---|---|
| M1 | Candidate dataset inventory | Provenance and licence are documented |
| M2 | Dataset structure audit | Multiple independent blocks are demonstrably feasible |
| M3 | Block and split specification | Participant and image-component separation is testable |
| M4 | Leakage-test implementation | Valid and invalid synthetic cases pass/fail as expected |
| M5 | Precision/feasibility simulation | Planned estimates have defensible precision |
| M6 | Frozen analysis plan | Outcomes, metrics, comparisons, exclusions, and split rules are fixed |
| M7 | Confirmatory evaluation | Run only if all preceding gates pass |
| M8 | Results report and manuscript update | Report all results and limitations |

## 15. Immediate next action

Do not modify the MM-06 pipeline or begin model tuning yet. First create a candidate-dataset inventory and audit each candidate against Section 5. The first concrete output should be a comparison table with source links, licence, participant count, stimulus structure, task compatibility, and whether independent blocks are possible.

**Current decision:** MM-08 prioritizes joint generalization across unseen participants and unseen image components. Model improvement is secondary and must be evaluated only after the data and split design pass the feasibility gates.
