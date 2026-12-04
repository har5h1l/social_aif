"""Results folders: source fingerprint, refusal on resume and refusal of mixed folders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from social_learning.runs import RunOutput, finished_runs, open_results, run_all

SETTINGS = {
    "realization": "preference_learning",
    "config_name": "demo",
    "scale_name": "smoke",
    "run": {"runs": 2, "episodes_per_run": 1},
    "agents": [{"name": "a", "kind": "oracle"}],
}


def fake_source(root: Path) -> Path:
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "src" / "pkg" / "code.py").write_text("x = 1\n")
    (root / "pyproject.toml").write_text("[project]\n")
    (root / "uv.lock").write_text("lock\n")
    return root


def simulate(task: str) -> RunOutput:
    return RunOutput({"episodes": [{"run_id": task, "value": 1}]})


def test_resume_refuses_after_a_source_edit(tmp_path):
    source = fake_source(tmp_path / "repo")
    folder = tmp_path / "results"
    results = open_results(folder, SETTINGS, ["a-seed000", "a-seed001"], source_root=source)
    run_all(results, ["a-seed000"], simulate, run_id=str)
    receipt = json.loads((folder / "runs" / "a-seed000" / "done.json").read_text())
    assert receipt["source_sha256"] == results.manifest["source_sha256"]
    open_results(folder, SETTINGS, ["a-seed000", "a-seed001"], source_root=source)  # unchanged
    (source / "src" / "pkg" / "new_untracked.py").write_text("y = 2\n")
    with pytest.raises(ValueError, match="different source"):
        open_results(folder, SETTINGS, ["a-seed000", "a-seed001"], source_root=source)


def test_readers_refuse_a_folder_with_mixed_fingerprints(tmp_path):
    source = fake_source(tmp_path / "repo")
    folder = tmp_path / "results"
    results = open_results(folder, SETTINGS, ["a-seed000", "a-seed001"], source_root=source)
    run_all(results, ["a-seed000", "a-seed001"], simulate, run_id=str)
    assert finished_runs(folder) == ["a-seed000", "a-seed001"]
    done = folder / "runs" / "a-seed001" / "done.json"
    receipt = json.loads(done.read_text())
    done.write_text(json.dumps({**receipt, "source_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="other source code"):
        finished_runs(folder)
    with pytest.raises(ValueError, match="other source code"):  # resume uses the same check
        run_all(results, ["a-seed000", "a-seed001"], simulate, run_id=str)


def test_launch_counts_a_detached_child_tree():
    import subprocess
    import sys
    import time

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
