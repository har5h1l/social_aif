"""Results folders: one folder per config, one atomic write per finished run.

A config's results folder (``loop.results_folder``) holds ``config.toml`` (resolved, without the scale),
``manifest.json`` (schema, config hash, source fingerprint, git commit and dirty flag, scales
used, run list) and ``runs/<run_id>/`` with the run's CSV tables, ``beliefs.npz`` and
``done.json``. A run folder appears only when the run finished (written under a temporary name,
then renamed). Resuming skips finished runs and refuses a different config, different source, or a run whose receipt
names different source (one receipt check, ``Results.done``, shared with analysis);
a larger scale adds runs to the same folder.

The **source fingerprint** is a SHA-256 over every file under ``src/`` (tracked or not),
``pyproject.toml``, ``uv.lock`` and the config hash. It ties each run to the code that made it:
resuming with a different fingerprint raises, and readers refuse a folder whose runs differ. The
git commit is recorded too, as information only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
import tomllib
import uuid
import warnings
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

SCHEMA_VERSION = 3
LABELS = ("paper", "diagnostics", "future")
ROOT = Path(__file__).resolve().parents[2]

Rows = Sequence[Mapping[str, Any]]
Task = TypeVar("Task")


@dataclass(frozen=True)
class RunOutput:
    """Everything one finished run saves: named tables and optional named arrays."""

    tables: Mapping[str, Rows]
    arrays: Mapping[str, NDArray[Any]] | None = None


# ---- Configuration and random streams ----


def load_config(path: str | Path, *, scale: str) -> dict[str, Any]:
    """Read a config TOML and apply ``[scale.<scale>]`` over ``[run]``. Returns a new dict."""
    with Path(path).open("rb") as handle:
        raw = tomllib.load(handle)
    scales = raw.pop("scale")
    if scale not in scales:
        raise ValueError(f"config has no scale {scale!r}; choose from {sorted(scales)}")
    resolved = {**raw, "run": {**raw["run"], **scales[scale]}}
    resolved["config_name"] = Path(path).stem
    resolved["label"] = config_label(path, str(raw["realization"]))
    resolved["scale_name"] = scale
    return resolved


def config_label(path: str | Path, realization: str) -> str | None:
    """The label of a config at ``configs/<label>/<realization>/<name>.toml`` (one of
    ``LABELS``); None for a config elsewhere (test configs)."""
    folder = Path(path).resolve().parent
    if folder.parent.name not in LABELS:
        return None
    if folder.name != realization:
        raise ValueError(f"{path} sits in {folder.name}/ but its realization is {realization}")
    return folder.parent.name


def stream_rng(root_seed: int, key: str, channel: str) -> np.random.Generator:
    """Independent named random stream derived from (root_seed, key, channel)."""
    digest = hashlib.sha256(f"v1|{int(root_seed)}|{key}|{channel}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def config_hash(settings: Mapping[str, Any]) -> str:
    text = json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def source_fingerprint(config_sha256: str, root: Path = ROOT) -> str:
    """SHA-256 over src/ (every file except caches), pyproject.toml, uv.lock and the config hash."""
    digest = hashlib.sha256(f"config|{config_sha256}".encode())
    files = sorted(
        path
        for path in (root / "src").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and ".egg-info" not in str(path)
    )
    for path in [*files, root / "pyproject.toml", root / "uv.lock"]:
        digest.update(f"|{path.relative_to(root).as_posix()}|".encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def git_identity() -> dict[str, Any]:
    """Current commit and whether tracked files differ from it."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unavailable", "dirty": True}


# ---- Results folders ----


@dataclass(frozen=True)
class Results:
    path: Path

    @property
    def manifest(self) -> dict[str, Any]:
        return dict(json.loads((self.path / "manifest.json").read_text(encoding="utf-8")))

    def run_path(self, run_id: str) -> Path:
        return self.path / "runs" / run_id

    def done(self, run_id: str) -> bool:
        """The one receipt check (resume and analysis): finished under this folder's source.

        A run without a receipt is unfinished; a receipt from other source code raises.
        """
        receipt = self.run_path(run_id) / "done.json"
        if not receipt.exists():
            return False
        source = json.loads(receipt.read_text(encoding="utf-8")).get("source_sha256")
        if source != self.manifest["source_sha256"]:
            raise ValueError(
                f"{self.path}: run {run_id} was made by other source code ({str(source)[:12]}); "
                "do not resume or analyze this folder"
            )
        return True

    def write_run(self, run_id: str, output: RunOutput, receipt: Mapping[str, Any]) -> None:
        final = self.run_path(run_id)
        temporary = final.with_name(f".{final.name}.{uuid.uuid4().hex[:8]}")
        temporary.mkdir(parents=True)
        for table, rows in output.tables.items():
            write_csv(temporary / f"{table}.csv", rows)
        if output.arrays:
            np.savez(temporary / "beliefs.npz", **dict(output.arrays))  # type: ignore[arg-type]
        (temporary / "done.json").write_text(
            json.dumps({"run_id": run_id, **receipt}, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        if final.exists():
            shutil.rmtree(final)
        os.replace(temporary, final)

    def update(self, **fields: Any) -> None:
        save_json(self.path / "manifest.json", {**self.manifest, **fields})


def open_results(
    folder: str | Path,
    settings: Mapping[str, Any],
    run_ids: Sequence[str],
    *,
    source_root: Path = ROOT,
) -> Results:
    """Create the config's results folder, or reopen it after checking config and source match."""
    path = Path(folder)
    unscaled = {
        key: value for key, value in settings.items() if key not in ("run", "scale_name", "label")
    }
    unscaled["run"] = {k: v for k, v in settings["run"].items() if k not in ("runs",)}
    digest = config_hash(unscaled)
    fingerprint = source_fingerprint(digest, source_root)
    results = Results(path)
    if (path / "manifest.json").exists():
        manifest = results.manifest
        if manifest["schema_version"] != SCHEMA_VERSION:
            raise ValueError("results folder was written with a different schema version")
        if manifest["config_sha256"] != digest:
            raise ValueError(
                f"{path} holds results for a different config; move it or use a new config name"
            )
        if manifest["source_sha256"] != fingerprint:
            raise ValueError(
                f"{path} was made by different source code (fingerprint "
                f"{manifest['source_sha256'][:12]}, now {fingerprint[:12]}); restore that code "
                "or start a new folder"
            )
        known = list(manifest["run_ids"])
        results.update(
            run_ids=known + [run for run in run_ids if run not in known],
            scales=sorted(set(manifest["scales"]) | {settings["scale_name"]}),
        )
        return results
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.toml").write_text(_toml(unscaled), encoding="utf-8")
    save_json(
        path / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "realization": settings["realization"],
            "config": settings["config_name"],
            "config_sha256": digest,
            "source_sha256": fingerprint,
            "settings": unscaled,
            "scales": [settings["scale_name"]],
            "run_ids": list(run_ids),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "git": git_identity(),
            "warnings": [],
        },
    )
    return results


def run_all(
    results: Results,
    tasks: Sequence[Task],
    simulate: Callable[[Task], RunOutput],
    *,
    run_id: Callable[[Task], str],
    workers: int = 1,
) -> str:
    """Simulate every unfinished run, writing each one as it finishes.

    With ``workers > 1`` runs go to that many spawned processes; ``simulate`` must then be
    picklable. Each run draws only from its own named streams, so the tables do not depend on
    ``workers`` or on finishing order. Each run's ``done.json`` records the folder's source
    fingerprint, checked when the folder was opened by this process.
    """
    start_git = results.manifest["git"]
    fingerprint = results.manifest["source_sha256"]
    pending = [task for task in tasks if not results.done(run_id(task))]

    def write(task: Task, timed: tuple[RunOutput, float, float]) -> None:
        identifier, (output, seconds, peak) = run_id(task), timed
        git = git_identity()
        if git["commit"] != start_git["commit"]:
            message = f"run {identifier} used commit {git['commit']}; the folder began at {start_git['commit']}"
            warnings.warn(message, stacklevel=3)
            results.update(warnings=[*results.manifest.get("warnings", []), message])
        receipt = {
            "source_sha256": fingerprint,
            "seconds": seconds,
            "peak_rss_mib": peak,
            "git": git,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        results.write_run(identifier, output, receipt)

    if workers == 1:
        for task in pending:
            write(task, _timed(simulate, task))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            futures = {pool.submit(_timed, simulate, task): task for task in pending}
            try:
                for future in as_completed(futures):
                    write(futures[future], future.result())
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
    return "complete" if all(results.done(run_id(task)) for task in tasks) else "partial"


def _timed(simulate: Callable[[Task], RunOutput], task: Task) -> tuple[RunOutput, float, float]:
    """One run with its wall seconds and its process's peak memory (MiB)."""
    started = time.perf_counter()
    output = simulate(task)
    return output, time.perf_counter() - started, peak_rss_mib()


# ---- Reading saved results ----


def finished_runs(folder: str | Path) -> list[str]:
    """Finished runs in manifest order (``Results.done``: raises on a foreign receipt)."""
    results = Results(Path(folder))
    return [run for run in results.manifest["run_ids"] if results.done(run)]


def read_table(folder: str | Path, table: str) -> list[dict[str, str]]:
    """Concatenate one table across finished runs, in manifest order."""
    results = Results(Path(folder))
    rows: list[dict[str, str]] = []
    for run_id in finished_runs(folder):
        path = results.run_path(run_id) / f"{table}.csv"
        if path.exists():
            rows.extend(read_csv(path))
    return rows


def read_run(folder: str | Path, run_id: str) -> tuple[dict[str, list[dict[str, str]]], Any]:
    """One finished run's tables (CSV strings) and arrays (``np.load`` mapping or None)."""
    path = Results(Path(folder)).run_path(run_id)
    if not (path / "done.json").exists():
        raise FileNotFoundError(f"run {run_id} is not finished in {folder}")
    tables = {table.stem: read_csv(table) for table in sorted(path.glob("*.csv"))}
    arrays = np.load(path / "beliefs.npz") if (path / "beliefs.npz").exists() else None
    return tables, arrays


# ---- Files ----


def write_csv(path: Path, rows: Rows) -> None:
    columns: dict[str, None] = {}
    for row in rows:
        columns.update(dict.fromkeys(row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(value) for key, value in row.items()})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save_json(path: str | Path, content: Any) -> None:
    target = Path(path)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}")
    temporary.write_text(
        json.dumps(content, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    os.replace(temporary, target)


def peak_rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def _cell(value: Any) -> Any:
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, default=_plain)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _toml(settings: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> str:
    scalars, tables, arrays = [], [], []
    for key, value in settings.items():
        if isinstance(value, Mapping):
            tables.append((key, value))
        elif isinstance(value, list) and value and all(isinstance(v, Mapping) for v in value):
            arrays.append((key, value))
        else:
            scalars.append(f"{key} = {json.dumps(value, default=str)}")
    lines = []
    if scalars:
        if prefix:
            lines.append(f"[{'.'.join(prefix)}]")
        lines.extend(scalars)
        lines.append("")
    for key, value in tables:
        lines.append(_toml(value, (*prefix, key)))
    for key, items in arrays:
        for item in items:
            lines.append(f"[[{'.'.join((*prefix, key))}]]")
            lines.extend(f"{k} = {json.dumps(v, default=str)}" for k, v in item.items())
            lines.append("")
    return "\n".join(lines)
