"""Configs, random streams, saving in blocks, recovery after interruption, and loading."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from social_learning import runs
from social_learning.configs import load_config, load_settings, stream_rng
from social_learning.runs import (
    THREAD_VARIABLES,
    check_code,
    load,
    results_folder,
    run_blocks,
)

CONFIG = """
episode = "foraging"

[run]
root_seed = 7
seeds_per_block = 2
episodes_per_run = 2
steps_per_episode = 3

[world]
step_cost = 0.02

[scale.smoke]
seeds = 4

[scale.full]
seeds = 8

[[agents]]
name = "alone"
kind = "alone"
"""


class Interrupted(BaseException):
    """Stands in for a kill: no library code catches it and carries on."""


def simulate(settings: dict[str, Any], seeds: range) -> dict[str, list[dict[str, Any]]]:
    episodes, steps = [], []
    for seed in seeds:
        rng = stream_rng(settings["run"]["root_seed"], f"run{seed}", "map")
        row = {"seed": seed, "agent": "alone", "score": rng.random(), "cue": None}
        if seed >= 4:
            row["late"] = 1  # a column that only later blocks have
        episodes.append(row)
        steps += [{"seed": seed, "step": step, "cell": int(rng.integers(9))} for step in range(3)]
    return {"episodes": episodes, "steps": steps}


def failing(bad_seed: int, settings: dict[str, Any], seeds: range) -> Any:
    if bad_seed in seeds:
        raise RuntimeError("block failed")
    return simulate(settings, seeds)


def thread_variables(settings: dict[str, Any], seeds: range) -> Any:
    values = [os.environ.get(name) for name in THREAD_VARIABLES]
    return {"episodes": [{"seed": seed, "threads": "".join(map(str, values))} for seed in seeds]}


def forbidden(settings: dict[str, Any], seeds: range) -> Any:
    raise AssertionError(f"seeds {seeds} were simulated again")


def config(
    folder: Path, text: str = CONFIG, scale: str = "smoke", seeds: int | None = None
) -> dict[str, Any]:
    """Load the demo config. ``seeds`` asks for more of them without leaving the smoke scale."""
    path = folder / "tests" / "demo.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    settings = load_config(path, scale)
    if seeds is not None:
        settings["run"]["seeds"] = seeds
    return settings


def tables(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.glob("*.csv")}


def assert_same_results(folder: Path, reference: Path) -> None:
    assert tables(folder) == tables(reference)
    assert sorted(path.name for path in folder.iterdir()) == sorted(
        path.name for path in reference.iterdir()
    )
    saved = json.loads((folder / "manifest.json").read_text())
    expected = json.loads((reference / "manifest.json").read_text())
    for key in ("seeds_merged", "rows"):
        assert saved[key] == expected[key]


# ---- Streams and configs ----


def test_stream_is_the_named_v2_hash():
    digest = hashlib.sha256(b"v2|7|run0|map").digest()
    expected = np.random.default_rng(int.from_bytes(digest[:16], "little")).random(3)
    np.testing.assert_array_equal(stream_rng(7, "run0", "map").random(3), expected)


def test_a_stream_changes_only_its_own_draw():
    names = [(7, "run0", "map"), (7, "run0", "memory"), (7, "run1", "map"), (8, "run0", "map")]
    alone = [stream_rng(*name).random(4) for name in names]
    assert len({tuple(draw) for draw in alone}) == len(names)
    streams = [stream_rng(*name) for name in names]
    streams[1].random(100)  # using one stream more leaves the others where they were
    for index in (0, 2, 3):
        np.testing.assert_array_equal(streams[index].random(4), alone[index])


def test_config_applies_the_scale_and_checks_blocks(tmp_path):
    settings = config(tmp_path, scale="full")
    assert settings["run"]["seeds"] == 8 and settings["run"]["seeds_per_block"] == 2
    assert (settings["config_name"], settings["group"], settings["scale_name"]) == (
        "demo",
        "tests",
        "full",
    )
    with pytest.raises(ValueError, match="multiple"):
        config(tmp_path, CONFIG.replace("seeds = 4", "seeds = 3"))
    with pytest.raises(ValueError, match="no scale"):
        config(tmp_path, scale="huge")


def test_results_folders(tmp_path):
    assert results_folder(config(tmp_path), tmp_path) == tmp_path / "smoke" / "demo"
    assert results_folder(config(tmp_path, scale="full"), tmp_path) == tmp_path / "tests" / "demo"
    assert results_folder(config(tmp_path)) == runs.ROOT / "results" / "smoke" / "demo"


# ---- A base and overrides ----

BASE = CONFIG + """
[[agents]]
name = "second"
kind = "alone"
"""


def override(folder: Path, text: str, base: str = BASE) -> Path:
    """Write ``base`` as tests/demo.toml and ``text`` as a config that names it."""
    (folder / "tests").mkdir(parents=True, exist_ok=True)
    (folder / "tests" / "demo.toml").write_text(base)
    path = folder / "other" / "variant.toml"
    path.parent.mkdir(exist_ok=True)
    path.write_text('base = "../tests/demo.toml"\n' + text)
    return path


def test_tables_merge_over_the_base_and_other_values_replace(tmp_path):
    path = override(tmp_path, "[world]\nfood = 2.0\n[scale.full]\nseeds = 2\n")
    settings = load_config(path, "full")
    assert settings["world"] == {"step_cost": 0.02, "food": 2.0}
    assert settings["run"]["seeds"] == 2 and settings["run"]["root_seed"] == 7
    assert [entry["name"] for entry in settings["agents"]] == ["alone", "second"]
    assert (settings["config_name"], settings["group"]) == ("variant", "other")
    assert "base" not in settings


def test_learners_keeps_the_named_ones_in_that_order(tmp_path):
    settings = load_config(override(tmp_path, 'learners = ["second", "alone"]\n'), "full")
    assert [entry["name"] for entry in settings["agents"]] == ["second", "alone"]
    assert "learners" not in settings


def test_an_own_list_of_agents_replaces_the_bases(tmp_path):
    path = override(tmp_path, '[[agents]]\nname = "own"\nkind = "alone"\n')
    assert load_config(path, "full")["agents"] == [{"name": "own", "kind": "alone"}]


@pytest.mark.parametrize(
    "text, base, message",
    [
        ('learners = ["nobody"]\n', BASE, "no learners named"),
        ("", 'base = "x.toml"\n' + BASE, "base of its own"),
        ('learners = ["alone"]\n[[agents]]\nname = "own"\nkind = "alone"\n', BASE, "both"),
    ],
    ids=["unknown learner", "a base with a base", "two lists"],
)
def test_a_config_over_a_base_refuses(tmp_path, text, base, message):
    with pytest.raises(ValueError, match=message):
        load_config(override(tmp_path, text, base), "full")


def test_learners_need_a_base(tmp_path):
    with pytest.raises(ValueError, match="no base"):
        config(tmp_path, 'learners = ["alone"]\n' + CONFIG)


def test_the_saved_config_is_the_merged_one(tmp_path):
    path = override(tmp_path, 'learners = ["alone"]\n[world]\nfood = 2.0\n')
    folder = tmp_path / "results"
    run_blocks(folder, load_config(path, "smoke"), simulate)
    saved = load_settings(folder)
    assert {"base", "base_path", "learners"}.isdisjoint(saved)
    assert saved["world"] == {"step_cost": 0.02, "food": 2.0}
    changed = override(
        tmp_path,
        'learners = ["alone"]\n[world]\nfood = 2.0\n',
        BASE.replace("step_cost = 0.02", "step_cost = 0.03"),
    )
    with pytest.raises(ValueError, match="different config"):
        run_blocks(folder, load_config(changed, "smoke"), forbidden)


# ---- Saving and loading ----


def test_run_saves_tables_manifest_and_settings(tmp_path):
    folder = tmp_path / "results"
    settings = config(tmp_path)
    run_blocks(folder, settings, simulate)
    assert sorted(path.name for path in folder.iterdir()) == [
        "config.toml",
        "episodes.csv",
        "manifest.json",
        "steps.csv",
    ]
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["schema_version"] == 6 and manifest["seeds_merged"] == 4
    assert set(manifest["versions"]) == {"python", "numpy", "jax", "pymdp"}
    assert {"git", "fingerprint", "created_utc"} <= set(manifest)
    saved = load_settings(folder)
    assert saved["agents"] == settings["agents"] and saved["world"] == settings["world"]
    assert "seeds" not in saved["run"] and saved["run"]["root_seed"] == 7
    steps = load(folder, "steps")
    assert list(steps["seed"]) == [seed for seed in range(4) for _ in range(3)]


def test_values_round_trip_exactly(tmp_path):
    values = [0.1 + 0.2, 1e-300, -0.0, float("inf"), np.float64(1 / 3), float("-inf")]

    def rows(settings: dict[str, Any], seeds: range) -> Any:
        return {
            "episodes": [
                {"seed": np.int64(seed), "value": value, "name": "None", "empty": None}
                for seed in seeds
                for value in values
            ]
        }

    folder = tmp_path / "results"
    run_blocks(folder, config(tmp_path), rows)
    frame = load(folder, "episodes")
    assert [float(x).hex() for x in frame["value"][:6]] == [float(x).hex() for x in values]
    assert set(frame["name"]) == {"None"} and frame["empty"].isna().all()


def test_growing_gives_the_same_bytes_and_shrinking_does_nothing(tmp_path):
    small, large = config(tmp_path), config(tmp_path, seeds=8)
    grown, direct = tmp_path / "grown", tmp_path / "direct"
    run_blocks(direct, large, simulate)
    run_blocks(grown, small, simulate)
    run_blocks(grown, large, simulate)
    assert_same_results(grown, direct)
    before = {path.name: path.read_bytes() for path in grown.iterdir()}
    run_blocks(grown, small, forbidden)
    run_blocks(grown, large, forbidden)
    assert {path.name: path.read_bytes() for path in grown.iterdir()} == before
    episodes = load(grown, "episodes")
    assert episodes["late"].isna().sum() == 4 and len(episodes) == 8


def test_workers_do_not_change_the_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("NPROC", "4")
    settings = config(tmp_path, seeds=8)
    run_blocks(tmp_path / "one", settings, simulate)
    run_blocks(tmp_path / "two", settings, simulate, workers=2)
    assert_same_results(tmp_path / "two", tmp_path / "one")
    run_blocks(tmp_path / "threads", settings, thread_variables, workers=2)
    assert set(load(tmp_path / "threads", "episodes")["threads"]) == {111}


# ---- Interruptions ----


def interrupt_replace(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Stop just before the rename that would create ``name``."""
    replace = os.replace

    def stop(source: Any, target: Any) -> None:
        if Path(target).name == name:
            raise Interrupted
        replace(source, target)

    monkeypatch.setattr(os, "replace", stop)


def interrupt_manifest(monkeypatch: pytest.MonkeyPatch, after: bool) -> None:
    """Stop just before or just after the manifest update that counts a merge."""
    write = runs._write_json

    def stop(path: Path, content: dict[str, Any]) -> None:
        counting = content["seeds_merged"] > 0 and bool(content["rows"])
        counting = counting and content != json.loads(path.read_text())
        if counting and after:
            write(path, content)
        if counting:
            raise Interrupted
        write(path, content)

    monkeypatch.setattr(runs, "_write_json", stop)


def interrupt_deletion(monkeypatch: pytest.MonkeyPatch, half: bool) -> None:
    """Stop while deleting merged parts: after one part, or halfway through one."""
    rmtree = shutil.rmtree

    def stop(path: Path) -> None:
        if half:
            next(path.glob("*.csv")).unlink()
        else:
            rmtree(path)
        raise Interrupted

    monkeypatch.setattr(shutil, "rmtree", stop)


CRASHES: dict[str, Callable[[pytest.MonkeyPatch], None]] = {
    "writing a part": partial(interrupt_replace, name="00000006"),
    "before the first table": partial(interrupt_replace, name="episodes.csv"),
    "between two tables": partial(interrupt_replace, name="steps.csv"),
    "before the manifest": partial(interrupt_manifest, after=False),
    "after the manifest": partial(interrupt_manifest, after=True),
    "between two parts": partial(interrupt_deletion, half=False),
    "inside one part": partial(interrupt_deletion, half=True),
}


@pytest.mark.parametrize("growing", [False, True], ids=["fresh", "growing"])
@pytest.mark.parametrize("point", CRASHES)
def test_calling_again_repairs_an_interruption(tmp_path, monkeypatch, point, growing):
    settings = config(tmp_path, seeds=8)
    folder, reference = tmp_path / "broken", tmp_path / "reference"
    run_blocks(reference, settings, simulate)
    if growing:
        run_blocks(folder, config(tmp_path), simulate)
    with monkeypatch.context() as patch, pytest.raises(Interrupted):
        CRASHES[point](patch)
        run_blocks(folder, settings, simulate)
    merged = json.loads((folder / "manifest.json").read_text())["seeds_merged"]
    if merged:  # loading never shows seeds that are not counted
        assert set(load(folder, "steps")["seed"]) == set(range(merged))
    # Only a crash while the parts were being written leaves seeds to simulate.
    run_blocks(folder, settings, simulate if point == "writing a part" else forbidden)
    assert_same_results(folder, reference)


@pytest.mark.parametrize("workers", [1, 2])
def test_a_failed_block_keeps_finished_parts(tmp_path, workers):
    settings = config(tmp_path, seeds=8)
    folder, reference = tmp_path / "broken", tmp_path / "reference"
    with pytest.raises(RuntimeError, match="block failed"):
        run_blocks(folder, settings, partial(failing, 6), workers)
    assert (folder / "parts" / "00000000" / "steps.csv").exists()
    assert not tables(folder)
    with pytest.raises(ValueError, match="no merged seeds"):
        load(folder, "steps")
    run_blocks(folder, settings, partial(failing, 0))  # block 0 is not simulated again
    run_blocks(reference, settings, simulate)
    assert_same_results(folder, reference)


def test_an_interrupted_creation_starts_again(tmp_path, monkeypatch):
    folder, settings = tmp_path / "results", config(tmp_path)
    with monkeypatch.context() as patch, pytest.raises(Interrupted):
        interrupt_replace(patch, "manifest.json")
        run_blocks(folder, settings, simulate)
    run_blocks(folder, settings, simulate)
    assert sorted(path.name for path in folder.iterdir()) == [
        "config.toml",
        "episodes.csv",
        "manifest.json",
        "steps.csv",
    ]


# ---- Refusals ----


def test_merge_refuses_a_damaged_table(tmp_path):
    folder = tmp_path / "results"
    run_blocks(folder, config(tmp_path), simulate)
    path = folder / "steps.csv"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(ValueError, match="manifest says"):
        run_blocks(folder, config(tmp_path, seeds=8), simulate)


def test_a_part_must_hold_its_seeds(tmp_path):
    def short(settings: dict[str, Any], seeds: range) -> Any:
        return {"episodes": [{"seed": seeds.start}]}

    with pytest.raises(ValueError, match="exactly the seeds"):
        run_blocks(tmp_path / "results", config(tmp_path), short)
    assert not (tmp_path / "results" / "parts" / "00000000").exists()


def test_refuses_another_config_or_schema(tmp_path):
    folder = tmp_path / "results"
    run_blocks(folder, config(tmp_path), simulate)
    other = config(tmp_path, CONFIG.replace("step_cost = 0.02", "step_cost = 0.03"))
    with pytest.raises(ValueError, match="different config"):
        run_blocks(folder, other, forbidden)
    manifest = json.loads((folder / "manifest.json").read_text())
    (folder / "manifest.json").write_text(json.dumps({**manifest, "schema_version": 5}))
    with pytest.raises(ValueError, match="schema"):
        run_blocks(folder, config(tmp_path), forbidden)
    with pytest.raises(ValueError, match="schema"):
        load(folder, "steps")


LOCK = """[[package]]
name = "us"
version = "1.0"
source = { editable = "." }

[[package]]
name = "numpy"
version = "2.0"
"""


def git(root: Path, *args: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    options = [*identity, "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    subprocess.run(["git", *options, *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small committed repository that runs.py treats as its own."""
    root = (tmp_path / "repo").resolve()
    (root / "src" / "social_learning" / "analysis").mkdir(parents=True)
    (root / "src" / "social_learning" / "code.py").write_text("x = 1\n")
    (root / "src" / "social_learning" / "analysis" / "stats.py").write_text("y = 1\n")
    (root / "pyproject.toml").write_text("[project]\n")
    (root / "uv.lock").write_text(LOCK)
    config(root / "configs")
    git(root, "init")
    git(root, "add", ".")
    git(root, "commit", "-m", "start")
    monkeypatch.setattr(runs, "ROOT", root)
    return root


def test_folder_refuses_changed_code_but_not_changed_analysis(repository, tmp_path):
    settings = load_config(repository / "configs" / "tests" / "demo.toml", "smoke")
    folder = tmp_path / "results"
    run_blocks(folder, settings, simulate)
    (repository / "src" / "social_learning" / "analysis" / "stats.py").write_text("y = 2\n")
    run_blocks(folder, settings, forbidden)
    check_code(folder)
    (repository / "uv.lock").write_text(LOCK.replace("1.0", "1.1"))  # our own new version
    check_code(folder)
    (repository / "uv.lock").write_text(LOCK.replace("2.0", "2.1"))  # another numpy
    with pytest.raises(ValueError, match="other code"):
        check_code(folder)
    (repository / "uv.lock").write_text(LOCK)
    (repository / "src" / "social_learning" / "code.py").write_text("x = 2\n")
    with pytest.raises(ValueError, match="different code"):
        run_blocks(folder, settings, forbidden)
    with pytest.raises(ValueError, match="other code"):  # nor may it be replayed
        check_code(folder)


@pytest.mark.parametrize(
    "changed",
    ["src/social_learning/code.py", "src/social_learning/new.py", "uv.lock", "configs"],
)
def test_full_refuses_uncommitted_files_and_smoke_does_not(repository, tmp_path, changed):
    path = repository / "configs" / "tests" / "demo.toml"
    full = load_config(path, "full")
    run_blocks(tmp_path / "clean", full, simulate)
    (repository / "src" / "social_learning" / "analysis" / "stats.py").write_text("y = 2\n")
    run_blocks(tmp_path / "analysis", full, simulate)
    target = path if changed == "configs" else repository / changed
    with target.open("a") as handle:
        handle.write("\n# edit\n")
    with pytest.raises(ValueError, match="commit these"):
        run_blocks(tmp_path / "dirty", load_config(path, "full"), forbidden)
    assert not (tmp_path / "dirty").exists()
    run_blocks(tmp_path / "smoke", load_config(path, "smoke"), simulate)


def test_full_refuses_an_uncommitted_base(repository, tmp_path):
    path = repository / "configs" / "tests" / "variant.toml"
    path.write_text('base = "demo.toml"\n')
    git(repository, "add", ".")
    git(repository, "commit", "-m", "variant")
    run_blocks(tmp_path / "clean", load_config(path, "full"), simulate)
    with (path.parent / "demo.toml").open("a") as handle:
        handle.write("\n# edit\n")
    with pytest.raises(ValueError, match="commit these"):
        run_blocks(tmp_path / "dirty", load_config(path, "full"), forbidden)


def test_full_refuses_a_config_outside_the_repository(repository, tmp_path):
    with pytest.raises(ValueError, match="outside"):
        run_blocks(tmp_path / "results", config(tmp_path, scale="full"), forbidden)


# ---- tools/launch.py ----


def test_launch_counts_a_detached_child_tree():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from launch import process_tree

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; x = bytearray(80 * 2**20); time.sleep(5)"],
        start_new_session=True,
    )
    try:
        time.sleep(1.0)
        rss, pids = process_tree(child.pid)
        assert child.pid in pids and rss > 60
    finally:
        child.kill()
        child.wait()
