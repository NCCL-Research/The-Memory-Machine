# The Memory Machine

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24475098.svg)](https://doi.org/10.5281/zenodo.24475098)
[![Tests](https://github.com/NCCL-Research/The-Memory-Machine/actions/workflows/tests.yml/badge.svg)](https://github.com/NCCL-Research/The-Memory-Machine/actions/workflows/tests.yml)

A cognitive science and computational neuroscience research project investigating episodic memory, hippocampal pattern separation, pattern completion, and memory retrieval through computational modelling and controlled experiments.

## Research status

This repository is in an early software-development and protocol-design stage. The current manuscript and MM-01 protocol are preliminary. The software components currently implemented are infrastructure and computational baselines; they are not confirmatory evidence for biological pattern separation, pattern completion, or biological equivalence.

## Scope

- Pattern separation: distinguishing overlapping input episodes.
- Pattern completion: evaluating retrieval from incomplete or altered cues.
- Episodic retrieval under interference.
- Capacity, robustness, and representational information preservation.

The model is an experimental computational framework, not a claim that a simplified simulation reproduces the hippocampus.

## Current implementation

- **Data:** fixed-sparsity binary pattern-pair generation with stochastic overlap and recorded realized overlap.
- **Cue degradation:** separate missing-feature and feature-substitution conditions, with explicit random sources and edit metadata.
- **Evaluation:** binary Hamming distance, normalized Hamming distance, and Jaccard similarity.
- **Storage:** an in-memory store for fixed-dimensional boolean representations.
- **Encoding:** identity, dense Gaussian-threshold, competitive k-WTA, and random feature-hash binary encoders. Stochastic parameters are fixed per encoder instance; the MM-01 factory shares the same Gaussian weight values between E1 and E2.
- **Batch encoding:** vectorized transforms for all four encoders.
- **Experiment execution:** a paired MM-01 runner with seed blocks, realized-overlap recording, pair-level outputs, block summaries, and finite-bank collision diagnostics.
- **Retrieval:** a transparent nearest-neighbour baseline ranked by Hamming distance, returning all minimum-distance ties.

The MM-01 runner and a separate analysis routine are implemented, but the recommended design remains provisional pending researcher approval. The analysis groups outcomes by realized shared-feature count, summarizes pairs within each seed block, and estimates across-block uncertainty with a percentile bootstrap that resamples blocks rather than individual pairs. No full MM-01 experiment has been run or reported.

## Manuscript

The preliminary methods/framework manuscript is in [`manuscript/manuscript.md`](manuscript/manuscript.md). It distinguishes implemented software from proposed experiments and contains explicit literature-review placeholders; it is not a submission-ready paper.

## Development

Install the project and development dependencies with:

    python -m pip install -e ".[dev]"
    python -m pytest

A GitHub Actions workflow runs the test suite on pushes to `main` and pull requests. The suite covers data generation, cue degradation, metrics, storage, retrieval, encoders, experiment provenance, and realized-overlap analysis. Check the Actions badge above for the current result.

## Reproducibility and interpretation

Stochastic components require explicit seeds or random-number generators. The MM-01 runner can write pair-level and block-level CSV files plus a JSON metadata record. `analyze_mm01_by_realized_overlap` produces block-level and across-block curves, with 95% percentile-bootstrap intervals over seed-block means; `write_mm01_overlap_analysis` writes the two analysis tables as separate CSVs, and `write_mm01_overlap_plot` creates a dependency-free SVG curve with block-bootstrap error bars. A small smoke-test run is covered by CI; the full proposed 30-block design has not been run.

Example exploratory smoke test:

```python
from memory_machine.experiments import (
    analyze_mm01_by_realized_overlap,
    run_mm01_experiment,
    write_mm01_overlap_analysis,
    write_mm01_overlap_plot,
)

result = run_mm01_experiment(
    n_blocks=2,
    pairs_per_condition=20,
    base_seed=20261128,
    output_dir="results/mm01_smoke_test",
)
analysis = analyze_mm01_by_realized_overlap(result["pair_results"])
write_mm01_overlap_analysis(analysis, "results/mm01_smoke_test/analysis")
write_mm01_overlap_plot(analysis, "results/mm01_smoke_test/realized_overlap.svg")
```

Use a new output directory for each run. Do not overwrite raw outputs. Results must distinguish implementation checks from evidence about memory encoding or retrieval.

Separation metrics must be reported alongside information-preservation and retrieval measures. A lower output similarity alone is not evidence of a better memory representation. Nearest-neighbour selection is not, by itself, pattern completion.

## Status

Preliminary research and software-development stage. MM-01 encoders and an executable paired experiment runner now exist with automated tests. The recommended protocol is still provisional; no full experiment, confirmatory analysis, biological validation, or MM-02 retrieval experiment has been completed.
