"""Analyze one run set from its saved tables (``scripts/analyze.py``)."""

from __future__ import annotations

from pathlib import Path

from social_learning.analysis.animate import render_runs
from social_learning.analysis.gate import agreement
from social_learning.analysis.records import write_common_records
from social_learning.analysis.tables import Record, write_csv, write_summary
from social_learning.runs import Results


def analyze_folder(folder: str | Path, *, gifs: bool = False, runs: int = 3) -> list[Path | Record]:
    """Write ``<run set>/analysis/`` (summary, contrasts, common records, and for
    ``forced_watching`` the agreement gate) and, with ``gifs``, ``<run set>/gifs/``.

    Returns what it wrote: file paths and gate rows.
    """
    root = Path(folder)
    written: list[Path | Record] = [write_summary(root)]
    common = write_common_records(root)
    if common:
        written.append(common)
    if Results(root).manifest["config"] == "forced_watching":
        gate = agreement(root)
        if gate:
            write_csv(root / "analysis" / "gate.csv", gate)
            written.extend(gate)
    if gifs:
        written.extend(render_runs(root, runs=runs))
    return written
