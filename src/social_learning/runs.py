"""Workers, and saving, merging and loading results.

One config has one results folder, holding ``config.toml``, ``manifest.json`` and one CSV per table.

Seeds are simulated in blocks.
Each finished block is one part, a folder ``parts/<first seed>/`` with one CSV per table.
A part appears only when complete: it is written under a temporary name, then renamed.

Merging writes each table to a temporary file, checks it, then renames it.
``seeds_merged`` in the manifest is updated after all tables are in place.
Only that step makes a merge count, so calling ``run_blocks`` again repairs any interruption.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tomllib
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd

from social_learning.configs import to_toml

SCHEMA_VERSION = 6
ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = "src/social_learning/analysis"
THREAD_VARIABLES = ("NPROC", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

Tables = dict[str, list[dict[str, Any]]]
Simulate = Callable[[dict[str, Any], range], Tables]
Part = TypeVar("Part")
Result = TypeVar("Result")


# ---- Running ----


def results_folder(settings: Mapping[str, Any], output_root: str | Path | None = None) -> Path:
    """``results/smoke/<name>`` for smoke runs, else ``results/<group>/<name>``."""
    root = ROOT / "results" if output_root is None else Path(output_root)
    group = "smoke" if settings["scale_name"] == "smoke" else settings["group"]
    return root / str(group) / str(settings["config_name"])


def run_jobs(job: Callable[[Part], Result], parts: Sequence[Part], workers: int) -> list[Result]:
    """``job`` of each part, in spawned workers when ``workers > 1``; results in the parts' order.

    The first failure cancels the parts not yet started.
    """
    if workers == 1:
        return [job(part) for part in parts]
    # Spawned workers inherit these before they import numpy or jax.
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(job, part) for part in parts]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
        return [future.result() for future in futures]


def run_blocks(
    folder: str | Path, settings: dict[str, Any], simulate: Simulate, workers: int = 1
) -> None:
    """Simulate and merge every seed the folder does not hold yet.

    ``simulate(settings, seeds)`` returns named tables of rows, each row with a ``seed``.
    It must be picklable when ``workers > 1``.
    """
    path = Path(folder)
    seeds, size = settings["run"]["seeds"], settings["run"]["seeds_per_block"]
    merged = _open_folder(path, settings)["seeds_merged"]
    _clean(path, merged)
    if seeds <= merged:
        return
    blocks = [range(first, first + size) for first in range(merged, seeds, size)]
    missing = [block for block in blocks if not _part(path, block.start).exists()]
    run_jobs(partial(_write_part, path, settings, simulate), missing, workers)  # a part each
    _merge(path, blocks)
    _clean(path, seeds)


def _part(folder: Path, first_seed: int) -> Path:
    return folder / "parts" / f"{first_seed:08d}"


def _write_part(folder: Path, settings: dict[str, Any], simulate: Simulate, block: range) -> None:
    """Simulate one block and save its tables."""
    tables = simulate(settings, block)
    final = _part(folder, block.start)
    temporary = final.with_name(f".{final.name}.tmp")
    temporary.mkdir(parents=True)
    if not tables:
        raise ValueError(f"simulate returned no tables for seeds {block}")
    for table, rows in tables.items():
        if {row["seed"] for row in rows} != set(block):
            raise ValueError(f"table {table!r} does not hold exactly the seeds of {block}")
        _write_rows(temporary / f"{table}.csv", rows)
    os.replace(temporary, final)


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Columns in order of first appearance; a missing value or None is an empty cell."""
    columns = list(dict.fromkeys(column for row in rows for column in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cell(row.get(column)) for column in columns])


def _cell(value: Any) -> Any:
    """NumPy scalars become Python ones, so floats are written in full."""
    return value.item() if isinstance(value, np.generic) else value


# ---- Merging ----


def _merge(folder: Path, blocks: Sequence[range]) -> None:
    """Add the parts of these blocks to the merged tables, then count them in the manifest."""
    manifest = read_manifest(folder)
    merged, seeds = blocks[0].start, blocks[-1].stop
    parts = [_part(folder, block.start) for block in blocks]
    names = {path.stem for part in parts for path in part.glob("*.csv")}
    rows = {}
    for table in sorted(names | set(manifest["rows"])):
        sources = [part / f"{table}.csv" for part in parts]
        sources = [source for source in sources if source.exists()]
        old_rows = manifest["rows"].get(table, 0)
        rows[table] = _merge_table(folder / f"{table}.csv", sources, merged, seeds, old_rows)
    _write_json(folder / "manifest.json", {**manifest, "seeds_merged": seeds, "rows": rows})


def _merge_table(
    target: Path, parts: Sequence[Path], merged: int, seeds: int, old_rows: int
) -> int:
    """Replace one table by its rows below ``merged`` plus the parts. Returns the row count."""
    old = [target] if target.exists() else []
    columns = list(dict.fromkeys(column for path in [*old, *parts] for column in _header(path)))
    temporary = target.with_name(f".{target.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        kept = sum(_copy_rows(path, writer, columns, below=merged) for path in old)
        if kept != old_rows:
            raise ValueError(f"{target} holds {kept} merged rows; the manifest says {old_rows}")
        added = sum(_copy_rows(path, writer, columns) for path in parts)
    _check_table(temporary, seeds, kept + added)
    os.replace(temporary, target)
    return kept + added


def _header(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return next(csv.reader(handle))


def _copy_rows(path: Path, writer: Any, columns: Sequence[str], below: int | None = None) -> int:
    """Stream rows into ``writer`` in its column order, optionally only seeds under ``below``."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        order = [header.index(column) if column in header else None for column in columns]
        seed = header.index("seed")
        count = 0
        for row in reader:
            if below is None or int(row[seed]) < below:
                writer.writerow(["" if index is None else row[index] for index in order])
                count += 1
    return count


def _check_table(path: Path, seeds: int, rows: int) -> None:
    """The written file holds ``rows`` rows and exactly the seeds 0 to ``seeds - 1``."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        column = next(reader).index("seed")
        found: set[int] = set()
        count = 0
        for row in reader:
            found.add(int(row[column]))
            count += 1
    if found != set(range(seeds)) or count != rows:
        raise ValueError(f"{path}: expected {rows} rows and seeds 0 to {seeds - 1}")


def _clean(folder: Path, merged: int) -> None:
    """Delete unfinished temporary files and the parts already merged."""
    for path in folder.glob(".*.tmp"):
        path.unlink()
    parts = folder / "parts"
    if not parts.exists():
        return
    for path in sorted(p for p in parts.iterdir() if p.is_dir()):
        if path.name.endswith(".tmp") or int(path.name) < merged:
            shutil.rmtree(path)
    if not any(parts.iterdir()):
        parts.rmdir()


# ---- The results folder ----


def _open_folder(folder: Path, settings: Mapping[str, Any]) -> dict[str, Any]:
    """Create the folder, or check that it was made by this config and code. Returns the manifest."""
    identity = _identity(settings)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
    if settings["scale_name"] != "smoke":
        paths = [settings[key] for key in ("config_path", "base_path") if key in settings]
        _refuse_uncommitted([Path(path) for path in paths])
    fingerprint = source_fingerprint(digest)
    if (folder / "manifest.json").exists():
        manifest = read_manifest(folder)
        if manifest["config_sha256"] != digest:
            raise ValueError(f"{folder} holds results for a different config")
        if manifest["fingerprint"] != fingerprint:
            raise ValueError(f"{folder} was made by different code; restore it or use a new folder")
        return manifest
    if any(folder.glob("*.csv")):
        raise ValueError(f"{folder} has tables but no manifest")
    folder.mkdir(parents=True, exist_ok=True)
    _write_text(folder / "config.toml", to_toml(identity))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "config_sha256": digest,
        "fingerprint": fingerprint,
        "git": git_identity(),
        "versions": _versions(),
        "seeds_merged": 0,
        "rows": {},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(folder / "manifest.json", manifest)
    return manifest


def _identity(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The settings without the scale and number of seeds, which may change in one folder."""
    local = ("scale_name", "config_path", "base_path")
    identity = {k: v for k, v in settings.items() if k not in local}
    identity["run"] = {k: v for k, v in settings["run"].items() if k != "seeds"}
    return identity


def read_manifest(folder: Path) -> dict[str, Any]:
    manifest = dict(json.loads((folder / "manifest.json").read_text(encoding="utf-8")))
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"{folder} was written with a different schema version")
    return manifest


def _versions() -> dict[str, str]:
    packages = {"numpy": "numpy", "jax": "jax", "pymdp": "inferactively-pymdp"}
    found = {name: version(package) for name, package in packages.items()}
    return {"python": platform.python_version(), **found}


# ---- Code identity ----


def _source_files() -> list[Path]:
    """The files that make the data: src/ without analysis, and uv.lock."""
    analysis = ROOT / ANALYSIS
    files = [
        path
        for path in (ROOT / "src").rglob("*")
        if path.is_file()
        and not path.is_relative_to(analysis)
        and "__pycache__" not in path.parts
        and ".egg-info" not in str(path)
        and path.name != ".DS_Store"
    ]
    return [*sorted(files), ROOT / "uv.lock"]


def _locked_packages() -> bytes:
    """uv.lock without this package's own entry, so a new version number changes nothing."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    others = [item for item in lock["package"] if "editable" not in item.get("source", {})]
    return json.dumps({**lock, "package": others}, sort_keys=True).encode()


def source_fingerprint(config_sha256: str) -> str:
    """SHA-256 over the config hash, every source file and the locked packages."""
    digest = hashlib.sha256(f"config|{config_sha256}".encode())
    for path in _source_files():
        content = _locked_packages() if path.name == "uv.lock" else path.read_bytes()
        digest.update(f"|{path.relative_to(ROOT).as_posix()}|{len(content)}|".encode())
        digest.update(content)
    return digest.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def git_identity() -> dict[str, Any]:
    """Current commit and whether the checkout differs from it."""
    try:
        return {"commit": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unavailable", "dirty": True}


def _refuse_uncommitted(configs: Sequence[Path]) -> None:
    """Raise unless every fingerprinted file, with the config and its base, is committed as it stands."""
    for config in configs:
        if not config.is_relative_to(ROOT):
            raise ValueError(f"{config} is outside the repository; full runs need it in git")
    files = {path.relative_to(ROOT).as_posix() for path in [*_source_files(), *configs]}
    paths = ["src", f":(exclude){ANALYSIS}", "uv.lock", *map(str, configs)]
    untracked = files - set(_git("ls-files", "-z", "--", *paths).split("\0"))
    changed = _git("status", "--porcelain", "--", *paths)
    if untracked or changed:
        listed = "\n".join([*sorted(untracked), changed]).strip()
        raise ValueError(f"commit these before a full run:\n{listed}")


# ---- Reading saved results ----


def load(folder: str | Path, table: str) -> pd.DataFrame:
    """The merged rows of one table. pandas reads each written float back exactly."""
    path = Path(folder)
    merged = read_manifest(path)["seeds_merged"]
    if not merged:
        raise ValueError(f"{path} has no merged seeds yet")
    frame = pd.read_csv(
        path / f"{table}.csv",
        keep_default_na=False,
        na_values=["", "nan"],
        low_memory=False,
    )
    # An interrupted merge can leave later seeds in a table; they do not count yet.
    return frame[frame["seed"] < merged]


def check_code(folder: str | Path) -> None:
    """Raise unless today's code made this folder. A replay with other code would differ silently."""
    manifest = read_manifest(Path(folder))
    if source_fingerprint(manifest["config_sha256"]) != manifest["fingerprint"]:
        raise ValueError(
            f"{folder} was made by other code; check out commit {manifest['git']['commit']} first"
        )


# ---- Writing files ----


def _write_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _write_json(path: Path, content: Any) -> None:
    _write_text(path, json.dumps(content, indent=2, sort_keys=True) + "\n")
