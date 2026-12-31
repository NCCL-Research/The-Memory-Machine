# The Memory Machine

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24475098.svg)](https://doi.org/10.5281/zenodo.24475098)
[![Tests](https://github.com/NCCL-Research/The-Memory-Machine/actions/workflows/tests.yml/badge.svg)](https://github.com/NCCL-Research/The-Memory-Machine/actions/workflows/tests.yml)

**The Memory Machine (MM)** is a computational research project from the Neural Computation and Cognition Lab (NCCL). It develops and evaluates modular models of sparse representation, associative memory, retrieval, and mnemonic discrimination.

The project studies computational questions motivated by episodic memory research. Its models are abstractions: results from these implementations are not, by themselves, evidence that a model reproduces hippocampal computation or establishes a biological mechanism.

## Current research status

**MM-06 is the latest completed evaluation.** The reproducibility workflow and regression tests completed successfully. MM-06 compared human behavioural ratings, visual-feature baselines, sparse k-WTA representations, and Willshaw associative-memory variants using image-disjoint cross-validation.

The main result is cautious and currently negative/neutral: the tested Willshaw associative stage did not demonstrate a measurable advantage over its nearest-HOG sparse comparator. The available dataset also cannot support a leakage-safe evaluation that holds out both participants and image components simultaneously.

See [MM-06 reproducibility and image-disjoint results](docs/experiments/MM-06-REPRODUCIBILITY-RESULTS.md) for the full methods, diagnostics, estimates, and limitations.

## MM-06 at a glance

| Dataset / evaluation item | Result |
|---|---:|
| Public final sample | 39 participants |
| Participants with valid target/lure trials | 38 |
| Valid target/lure trials | 1,814 |
| Unique stimulus images | 361 |
| Unique target/lure triplets | 227 |
| Connected image components | 134 |
| Image-disjoint evaluation | Five-fold; feasible |
| Joint participant-and-image-disjoint evaluation | Infeasible |

The five-fold image-disjoint evaluation grouped connected image components so that no stimulus image appeared in both training and test data in any fold. However, **all 38 participants appeared in both training and test partitions**. This controls image overlap, not participant overlap.

A separate bipartite connectivity analysis linked participants to the image components represented in their trials. All 38 participants and all 134 image components formed one connected component. Therefore, the dataset cannot be split into independent groups while keeping both participants and image components disjoint. Joint cross-validation was not run, and no weaker substitute was presented as joint generalization.

### Mean AUC

| Model / comparator | Mean AUC |
|---|---:|
| Human ratings | 0.6364 |
| HOG visual features | 0.5952 |
| Nearest-HOG sparse k-WTA | 0.6210 |
| Willshaw k-WTA, threshold 0.75 | 0.6201 |
| Willshaw identity, threshold 1.00 | 0.6102 |

For Willshaw k-WTA (threshold 0.75) minus nearest-HOG sparse k-WTA, the paired AUC difference was **−0.000887** (95% CI [−0.006725, 0.005197]). The paired Brier-score difference was **+0.000891** (95% CI [−0.000225, 0.001944]), and the log-loss difference was **+0.001999** (95% CI [−0.000334, 0.004251]). Each interval includes zero; this does not establish an advantage, nor does it prove equivalence.

The human-rating minus Willshaw k-WTA AUC difference was **−0.016270** (95% CI [−0.035160, 0.003034], expressed as Willshaw minus human). This interval also includes zero.

### Reproducibility

The completed MM-06 joint-generalization rerun used 30 encoder seed blocks and 10,000 bootstrap resamples. Its published workflow artifact contained 13 aggregate CSV files. It did not contain raw workbooks, participant identifiers, or stimulus image files.

The regression-test workflow also passed on the current main-branch update. Check the Actions badge for the latest run.

## Research modules

### MM-01 — sparse encoders and controlled overlap

MM-01 provides the foundational synthetic-data and encoder components:

- Fixed-sparsity binary pattern-pair generation with stochastic overlap and realized-overlap recording.
- Cue degradation conditions for missing features and feature substitutions.
- Hamming distance, normalized Hamming distance, and Jaccard similarity.
- In-memory storage for fixed-dimensional boolean representations.
- Four encoder families: identity, dense Gaussian-threshold, competitive k-WTA, and random feature-hash binary encoders.
- Vectorized batch encoding and deterministic experiment provenance.
- A paired experiment runner with seed blocks, pair-level outputs, block summaries, and finite-bank collision diagnostics.
- A transparent nearest-neighbour retrieval baseline that returns all minimum-distance ties.

The MM-01 runner and analysis utilities are implemented, but the proposed full MM-01 design remains provisional. A smoke-test run is not a completed confirmatory experiment.

### MM-06 — visual-feature and associative-memory evaluation

MM-06 extends the computational evaluation to visual stimuli and behavioural target/lure judgements. It includes visual-feature extraction, sparse encoder comparisons, Willshaw associative-memory conditions, and held-out evaluation diagnostics.

The latest analysis supports image-disjoint evaluation only. It does not establish participant-independent or joint participant-and-image generalization.

## Interpretation and scientific limits

- These are computational and behavioural comparisons, not neural recordings.
- HOG features and image-derived representations are not hippocampal measurements.
- The current results do not demonstrate hippocampal function, biological pattern separation, biological pattern completion, or neural equivalence.
- A lower similarity or a higher classification score alone does not establish a better memory representation.
- Nearest-neighbour retrieval is not, by itself, evidence of pattern completion.
- Confidence intervals spanning zero mean that an advantage was not established; they do not prove that two methods are equivalent.
- MM-06's image-disjoint results must not be described as participant-independent.
- Joint participant-and-image generalization requires a future dataset with multiple independent participant–image blocks. Participants and image components must not cross block boundaries, and the grouping plan should be specified before data collection.

## Manuscript and experiment reports

- [Preliminary framework manuscript](manuscript/manuscript.md)
- [MM-01 smoke-run reproducibility note](docs/experiments/MM-01-SMOKE-REPRODUCIBILITY.md)
- [MM-06 reproducibility and image-disjoint results](docs/experiments/MM-06-REPRODUCIBILITY-RESULTS.md)

The manuscript is a developing research document. Consult the experiment report for the latest completed MM-06 methods and results.

## Contributing

Contributions to code, tests, documentation, and reproducibility infrastructure are welcome. See the [contributor guide](docs/CONTRIBUTING.md) for setup instructions, research-integrity standards, and the pull-request process.

## Installation

The package requires Python 3.10 or later. Install the core package and development dependencies:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

For the MM-06 visual-feature analysis dependencies:

```bash
python -m pip install -e ".[mm06]"
```

The core package depends on NumPy. The `dev` extra installs pytest; the `mm06` extra installs Pillow, OpenPyXL, scikit-image, scikit-learn, and SciPy.

## Reproducibility principles

- Use explicit seeds or random-number generators for stochastic components.
- Keep raw outputs and analysis outputs traceable to their run configuration.
- Use a new output directory for each experiment run; do not overwrite raw outputs.
- Report the grouping unit and leakage checks for every held-out evaluation.
- Distinguish implementation tests, exploratory computational findings, and confirmatory evidence.
- Report separation metrics alongside information-preservation and retrieval measures.

## Project status

MM-01 infrastructure and the MM-06 computational evaluation pipeline are implemented. MM-06's current image-disjoint results are reproducible, but the associative-memory advantage was not established and joint participant-and-image generalization is infeasible with the current dataset. Further claims require appropriately designed data and independent validation.
