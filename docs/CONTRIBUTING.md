# Contributing to The Memory Machine

Thank you for your interest in contributing to The Memory Machine (MM), a computational research project from the Neural Computation and Cognition Lab.

Contributions are welcome in software, testing, documentation, reproducibility, and research infrastructure. You do not need to be an expert in every module. Please start with a focused change and explain its motivation.

## Before starting

1. Read the [README](../README.md) and [architecture overview](architecture.md).
2. Check open issues and existing pull requests for related work.
3. For a substantial change, open an issue first to discuss scope and avoid duplicated effort.
4. Do not upload private participant data, identifiable information, restricted stimuli, credentials, or data whose licence does not permit redistribution.

## Development setup

MM requires Python 3.10 or later.

```bash
git clone https://github.com/NCCL-Research/The-Memory-Machine.git
cd The-Memory-Machine
python -m pip install -e ".[dev]"
python -m pytest
```

For MM-06 visual-feature work:

```bash
python -m pip install -e ".[mm06,dev]"
```

Create a focused branch for your change. Keep pull requests small enough to review.

## What makes a good contribution

- Fixes a reproducible bug and includes a regression test.
- Adds tests for an existing behaviour or a meaningful edge case.
- Improves installation, documentation, accessibility, or reproducibility.
- Adds a computational method with a clear interface, validation, and comparison against an appropriate baseline.
- Improves experiment provenance, data validation, leakage checks, or reporting.

For code changes, include or update tests where practical. Preserve the existing package structure and avoid adding dependencies unless they are justified.

## Research and evidence standards

The repository distinguishes implementation correctness from scientific evidence. Contributions must preserve that distinction.

- Label exploratory analyses, protocol drafts, confirmatory analyses, and completed evaluations accurately.
- Do not describe a proposed or unexecuted protocol as a completed experiment.
- Report the evaluation unit, split/grouping unit, seeds, exclusions, and relevant uncertainty.
- Check for participant, stimulus, image, session, and other forms of data leakage where applicable.
- Compare new methods with appropriate baselines; do not assume a more complex model is better.
- Negative, null, inconclusive, and failed results are valid outcomes and must not be hidden.
- Do not claim biological validation, neural equivalence, or a demonstrated brain mechanism from computational results alone.
- Do not overwrite prior raw outputs. Use a new, clearly named output directory and preserve provenance.

If a contribution changes an experiment's design or interpretation, explain the change and its implications in the pull request.

## Pull request process

1. Describe the problem and the proposed change.
2. Explain the implementation and any design trade-offs.
3. List the tests and commands you ran, with their outcomes.
4. Identify changes to results, protocols, dependencies, or scientific interpretation.
5. Link related issues and documentation.
6. Keep unrelated refactors out of the pull request.

A maintainer may request changes, ask for additional tests, or close a contribution that is out of scope. Opening a pull request does not imply acceptance.

## Review and maintainership

The project is currently maintained by NCCL-Research. Maintainers are responsible for setting project direction, reviewing contributions, deciding releases, and protecting research integrity. Contributors should not assume merge or release permissions.

Repeated, high-quality contributions may lead to invitations to take on additional responsibilities. Such responsibilities are assigned explicitly by project maintainers; they are not automatically conferred by opening issues or pull requests.

## Questions

For questions about a proposed contribution, open a GitHub issue with enough context to reproduce or understand the question. For security-sensitive reports, do not publish exploit details or sensitive data in a public issue; contact the repository maintainers privately through GitHub.
