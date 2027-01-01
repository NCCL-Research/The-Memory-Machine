# MM-01 smoke-run reproducibility note

**Status:** exploratory smoke run; not a confirmatory experiment and not
approval of the proposed MM-01 protocol
**Source commit:** `5ed8b546e46d13953f853b2d368ec02f6dbf042f`
**Workflow:** `.github/workflows/run-mm01.yml` defaults (2 blocks, 20 pairs per
condition) or the equivalent local Python calls below

This note documents reproducing the small MM-01 smoke configuration from a
clean checkout. It shows that the runner and the block-aware analysis execute
deterministically; it makes no claim about the proposed 30 x 200 design and
does not evaluate any encoder.

## Environment

Recorded on the reproduction machine (the workflow pins Python 3.12):

| Component | Version |
|---|---|
| Python | 3.14.6 |
| NumPy | 2.6.0 |
| memory-machine | 0.1.0 (editable install) |
| pytest | 9.2.0 |
| Platform | Windows 64-bit |

## Commands

```bash
git clone https://github.com/NCCL-Research/The-Memory-Machine.git
cd The-Memory-Machine
python -m venv venv
venv/Scripts/activate            # use venv/bin/activate on Linux or macOS
python -m pip install -e ".[dev]"
python -m pytest                # 156 passed
```

Run the smoke configuration and the analysis:

```bash
python - <<'PY'
from memory_machine.experiments import (
    run_mm01_experiment,
    analyze_mm01_by_realized_overlap,
    write_mm01_overlap_analysis,
    write_mm01_overlap_plot,
)

out = "results/mm01_smoke_run"
result = run_mm01_experiment(
    n_blocks=2,
    pairs_per_condition=20,
    base_seed=20261128,
    output_dir=out,
)
analysis = analyze_mm01_by_realized_overlap(
    result["pair_results"], bootstrap_samples=2000, seed=20261130
)
write_mm01_overlap_analysis(analysis, out)
write_mm01_overlap_plot(analysis, out + "/mm01_realized_overlap_plot.svg")
PY
```

The GitHub Actions workflow runs only the first call. The analysis calls are
separate and were run locally for this note.

## Configuration

| Setting | Value |
|---|---|
| `n_blocks` | 2 |
| `pairs_per_condition` | 20 |
| `retention_probabilities` | 0.0, 0.2, 0.4, 0.6, 0.8 (default) |
| `base_seed` | 20261128 |
| Analysis `bootstrap_samples` | 2000 |
| Analysis `seed` | 20261130 |
| Analysis `n_active` | 16 |

## Outputs

All files are written under the output directory, which is ignored by git via
`results/*`:

- `mm01_pair_results.csv` (800 rows)
- `mm01_block_summaries.csv`
- `mm01_collision_diagnostics.csv`
- `mm01_run_metadata.json`
- `mm01_realized_overlap_block_curve.csv` (128 rows)
- `mm01_realized_overlap_across_blocks.csv` (68 rows)
- `mm01_realized_overlap_plot.svg`

## Validation

- All four encoders (`identity`, `gaussian_threshold`, `kwta`, `random_hash`)
  appear on every one of the 200 generated pairs in both seed blocks, with
  identical `shared_active` and seed values across encoders.
- Every row satisfies `realized_input_overlap == shared_active / 16`.
- The analysis output is grouped by `(encoder, shared_active, block)` with no
  duplicate cells, and the across-block intervals state that they resample
  seed-block means rather than individual pairs.
- Repeating the run with the same configuration and seed returned identical
  rows. On the environment above, `mm01_pair_results.csv` hashed to
  `5e6da50aa884f7871663fc50fc906171d1adc43c975462b7b5cd2f7a732e78e1` and
  `mm01_realized_overlap_across_blocks.csv` to
  `3b95394bff0afc5f3b0d2b695b0751ae2184bf9c75e48f662f2108b97c4bf215`.
  Hashes may differ across NumPy versions; the metadata records the versions
  used.
- `mm01_run_metadata.json` reports status `exploratory computational run` and
  replication unit `seed block`.

## Limitations

- Two seed blocks and 20 pairs per condition make this a smoke run only.
  Across-block intervals rest on two block means, and cells with fewer than
  two contributing blocks report degenerate intervals.
- Realized overlap depends on the generated patterns, so not every target
  retention probability maps to a distinct overlap count.
- The workflow artifact contains raw runner outputs only; the block-aware
  analysis must be run with the commands above.
- Nothing here supports biological claims, protocol approval, or the proposed
  full design.
