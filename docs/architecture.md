# Software architecture

The Memory Machine (MM) is a modular Python research codebase for computational studies of memory, representation, associative storage, retrieval, and behavioural evaluation. The package separates reusable mechanisms from experiment-specific orchestration so that methods can be inspected and compared without treating any implementation as a validated biological model.

## Package layout

The installable package lives in `src/memory_machine/`.

| Package | Responsibility |
|---|---|
| `data` | Generate binary patterns and construct degraded retrieval cues, including missing-feature and feature-substitution conditions. |
| `encoding` | Transform input patterns into representations using identity, Gaussian-threshold, competitive k-WTA, and random feature-hash encoder families. |
| `storage` | Store fixed-dimensional representations and expose memory collections. |
| `retrieval` | Provide transparent nearest-neighbour ranking and a Hopfield-network retrieval implementation. |
| `associative` | Provide a binary Willshaw-style associative-memory implementation. |
| `evaluation` | Compute representation and retrieval metrics, including Hamming distance, normalized Hamming distance, and Jaccard similarity. |
| `experiments` | Implement experiment-specific data handling, conditions, execution, analysis, and reporting. |

The package is intentionally modular: encoding, storage, associative learning, retrieval, and evaluation can be tested and compared as separate components where the experiment design permits.

## Experiment modules

Experiment implementations are located in `src/memory_machine/experiments/`. The repository currently contains modules for:

- **MM-01:** foundational pattern generation, encoder comparisons, cue degradation, retrieval baselines, and associated analysis utilities.
- **MM-02 / MM-02B:** associative-memory and selection-robustness experiment implementations.
- **MM-03 / MM-03B:** additional associative-memory experiment and calibration implementations.
- **MM-04:** behavioural-data experiment utilities.
- **MM-05:** behavioural pattern-separation analysis.
- **MM-06:** visual-feature, sparse-encoder, and Willshaw associative-memory comparisons on public behavioural/stimulus data.
- **MM-07A:** an encoding-history traceability audit for object-task recognition trials.

The presence of an implementation does not mean that every proposed protocol has been executed or that every experiment is confirmatory. Consult the README and the corresponding experiment documentation for the current status, design, results, and limitations of each module. In particular, MM-06's completed evaluation and its limits are documented in [the MM-06 reproducibility report](experiments/MM-06-REPRODUCIBILITY-RESULTS.md), while MM-08 is currently a design proposal rather than an implemented confirmatory analysis.

## Reproducibility and validation

- Stochastic components accept explicit seeds or random-number generators where applicable.
- Experiment runners record configuration and provenance so outputs can be traced to a run.
- Tests cover core data, encoding, storage, retrieval, associative-memory, metric, and experiment behaviour.
- GitHub Actions runs the regression suite on pushes to `main` and on pull requests.
- MM-06's visual-feature workflow uses optional dependencies installed through the `mm06` extra; the core package and test suite do not require those visual-analysis dependencies.

Install the core package and development dependencies:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

For MM-06 visual-feature analysis:

```bash
python -m pip install -e ".[mm06,dev]"
```

## Scientific interpretation boundary

MM is a computational research codebase. Its implementations are abstractions and baselines, not direct measurements of neural activity.

- A computational result does not by itself demonstrate hippocampal function, a biological mechanism, or neural equivalence.
- A retrieval implementation should not be described as biological pattern completion without an appropriate operational definition and supporting evidence.
- Implementation tests establish software behaviour, not scientific validity.
- Exploratory, proposed, completed, and confirmatory work must be labelled distinctly.
- Evaluation reports must state the held-out unit and relevant leakage controls. Image-disjoint evaluation is not participant-independent evaluation; joint generalization requires independent participant-and-image blocks.

For contributor expectations and research-integrity requirements, see [CONTRIBUTING.md](CONTRIBUTING.md). For the current research scope and completed findings, start with the [README](../README.md).
