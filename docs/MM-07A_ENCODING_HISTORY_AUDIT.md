# MM-07A: Encoding-History Traceability Audit

## Purpose

MM-07A is a data-provenance and construct-definition milestone. It reconstructs the two encoding presentations associated with each eligible Object Task target/lure recognition record and tests whether the workbook's stimulus fields agree with the task-generation rules.

It is **not** the MM-07 episodic-memory model and does not reconstruct a participant's complete encoding sequence or full memory store.

## Source-grounded mapping

The published Object Task uses an initial encoding presentation followed by either an exact repeat or a similar version. At recognition, target items use the first version, whereas lure items use the third version that was not used during encoding. The published design selects target and lure items across both encoding-history conditions.

The task-generation implementation at [`zs-nemecz/TerKepEsz`, `MRI_version/trk_module.py`](https://github.com/zs-nemecz/TerKepEsz/blob/MRI_version/trk_module.py) provides the concrete mapping:

| Recognition row field | Meaning |
|---|---|
| `EncodingImage` | First encoded version (member A) |
| `EncodingTrialIndex` | Index of the first encoding event used to anchor the recognition item |
| `EncodingStimType == ERP` | Exact-repeat condition: first image A, second image A |
| `EncodingStimType == OLP` | Object-lure-pair/similar condition: first image A, second image B |
| `StimType == TARGET` | Recognition image A |
| `StimType == LURE` | Recognition image C |

The module validates that `EncodingImage == TripletMemberA`, that the target/lure recognition image agrees with A/C, and that the triplet filenames resolve to one fractal family with three distinct image versions.

The current MM-06 image source uses the `master` branch, while the published paper points to `MRI_version`. A direct Git object comparison found 543 matching fractal image files between those locations, with identical blob hashes for every matched filename. This supports image-file identity across those two branches; it does not establish that every workbook field has been mapped correctly.

## Analysis units and outputs

The internal record is one participant × recognition trial. The CLI exports aggregate counts only:

- valid and invalid encoding-history trials;
- counts in the four recognition-type × encoding-condition cells;
- mapping-check pass rates;
- issue counts;
- participant coverage summaries without participant identifiers.

Raw participant identifiers and stimulus filenames are not written to output files.

## Important limitations

1. The audit reconstructs the two exposure identities for each tested item; it does not yet recover every item presented during the full Object Encoding runs.
2. `EncodingTrialIndex` is the first-encoding anchor, not a verified index for the second encoding event.
3. The mapping is task-implementation-grounded and must be checked against the actual workbook values by the run. A passing unit test is not a substitute for that empirical data audit.
4. The complete participant memory store requires the full encoding event sequence, including items that were encoded but not included among the recognition probes. This milestone does not claim that sequence is available from the current recognition workbook.
5. The analysis is behavioural and stimulus-level. It does not validate a neural or hippocampal mechanism.

## Run

From the repository root, after adding the module and tests:

```bash
python -m pytest tests/test_mm07a_encoding_history.py -q
python -m memory_machine.experiments.mm07a_encoding_history \
  --cache-dir external/mm07a \
  --output-dir artifacts/mm07a
```

The module reuses the existing public OSF workbook downloader from MM-05. A GitHub Actions workflow is included to run the unit tests and publish aggregate audit tables only.
