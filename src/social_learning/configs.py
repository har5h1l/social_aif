"""Configs: reading them over their base, and saving them with the results. Named random streams."""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def stream_rng(root_seed: int, key: str, channel: str) -> np.random.Generator:
    """Independent named random stream derived from (root_seed, key, channel)."""
    digest = hashlib.sha256(f"v2|{int(root_seed)}|{key}|{channel}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def load_config(path: str | Path, scale: str) -> dict[str, Any]:
    """Read a config, over its ``base`` if it names one, and apply ``[scale.<scale>]`` over ``[run]``.

    Adds ``config_name``, ``group`` (the parent folder), ``scale_name``, ``config_path`` and, for a
    config with a base, ``base_path``. ``base`` and ``learners`` are resolved away.
    """
    source = Path(path).resolve()
    settings, base = _resolve(source)
    scales = settings.pop("scale")
    if scale not in scales:
        raise ValueError(f"{path} has no scale {scale!r}; choose from {sorted(scales)}")
    run = {**settings["run"], **scales[scale]}
    seeds, block = run["seeds"], run["seeds_per_block"]
    if seeds <= 0 or seeds % block:
        raise ValueError(f"{path}: seeds = {seeds} is not a multiple of seeds_per_block = {block}")
    return {
        **settings,
        "run": run,
        "config_name": source.stem,
        "group": source.parent.name,
        "scale_name": scale,
        "config_path": str(source),
        **({} if base is None else {"base_path": str(base)}),
    }


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _resolve(source: Path) -> tuple[dict[str, Any], Path | None]:
    """A config's settings and the path of its base, if it has one.

    ``base`` is relative to the config and has no base of its own. ``learners`` keeps the base's
    ``[[agents]]`` of those names, in that order.
    """
    settings = _read_toml(source)
    if "base" not in settings:
        if "learners" in settings:
            raise ValueError(f"{source} names learners but no base to take them from")
        return settings, None
    path = (source.parent / settings.pop("base")).resolve()
    base = _read_toml(path)
    if "base" in base:
        raise ValueError(f"{source}: its base {path.name} has a base of its own")
    if "learners" in settings:
        if "agents" in settings:
            raise ValueError(f"{source} has both learners and [[agents]]")
        entries = {entry["name"]: entry for entry in base["agents"]}
        names = settings.pop("learners")
        unknown = [name for name in names if name not in entries]
        if unknown:
            raise ValueError(f"{source}: {path.name} has no learners named {unknown}")
        settings["agents"] = [entries[name] for name in names]
    return _overlay(base, settings), path


def _overlay(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """Tables merge key by key; every other value replaces the base's."""
    merged = dict(base)
    for key, value in over.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            value = _overlay(merged[key], value)
        merged[key] = value
    return merged


def load_settings(folder: str | Path) -> dict[str, Any]:
    """The settings saved in the folder's config.toml."""
    return _read_toml(Path(folder) / "config.toml")


def to_toml(settings: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> str:
    """Write plain values, tables and arrays of flat tables as TOML."""
    scalars, tables, arrays = [], [], []
    for key, value in settings.items():
        if isinstance(value, Mapping):
            tables.append((key, value))
        elif isinstance(value, list) and value and all(isinstance(v, Mapping) for v in value):
            arrays.append((key, value))
        else:
            scalars.append(f"{key} = {_value(value)}")
    lines = []
    if prefix and (scalars or not (tables or arrays)):
        lines.append(f"[{'.'.join(prefix)}]")
    if scalars or lines:
        lines.extend([*scalars, ""])
    for key, value in tables:
        lines.append(to_toml(value, (*prefix, key)))
    for key, items in arrays:
        for item in items:
            lines.append(f"[[{'.'.join((*prefix, key))}]]")
            lines.extend(f"{k} = {_value(v)}" for k, v in item.items())
            lines.append("")
    return "\n".join(lines)


def _value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
