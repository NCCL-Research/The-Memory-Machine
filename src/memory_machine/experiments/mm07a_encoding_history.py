"""MM-07A: audit trial-specific object-task encoding histories.

This module reconstructs the two encoding presentations associated with each
Object Task recognition trial in the Nemecz et al. public behavioural workbook.
It does not reconstruct the participant's complete encoding list or full
72-item memory store.

Mapping is taken from the task's published methods and stimulus-generation
implementation:
- ERP (Exact Repeat Pair): A is presented at both encoding exposures.
- OLP (Object Lure Pair): A is presented first and B second.
- TARGET recognition presents A.
- LURE recognition presents C.

The workbook's EncodingImage/EncodingTrialIndex fields refer to the first
encoding presentation for the recognition item. The second presentation is
identified by EncodingStimType and the triplet mapping.

Only aggregate outputs are written. Participant identifiers and raw image
filenames are retained in memory only and are never exported by the CLI.

- Folarera Kassim
(FolatheDuckofDuckingburg)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from statistics import median
from typing import Any, Iterable

from memory_machine.experiments.mm05_pattern_separation import (
    _load_workbook_rows,
    _normalise_id,
    download_osf_workbooks,
)

_IMAGE_RE = re.compile(r"^(?P<family>\d+)(?P<variant>[abc])\.(?:jpg|jpeg|png)$", re.I)
_REQUIRED_FIELDS = (
