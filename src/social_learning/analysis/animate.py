"""Render a saved run as a GIF: the graph, the learner's belief and its action values per step."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from social_learning.envs.foraging import MAPS, graph  # noqa: E402
from social_learning.runs import Results, finished_runs, read_run  # noqa: E402

COLOURS = {"red": "tab:red", "blue": "tab:blue", "empty": "lightgrey"}


def node_positions(arms: tuple[int, ...]) -> dict[int, tuple[float, float]]:
    """Hub at the origin; arms radiate at equal angles."""
    g = graph(arms)
    positions = {0: (0.0, 0.0)}
    for arm, length in enumerate(arms):
        angle = np.pi / 2 + 2 * np.pi * arm / len(arms)
        for depth in range(1, length + 1):
            positions[g.node_at(arm, depth)] = (depth * np.cos(angle), depth * np.sin(angle))
    return positions


def _json(value: str) -> Any:
    return json.loads(value) if value not in ("", None) else None


def ep_row(episodes: dict[str, dict[str, str]], episode: str, column: str) -> str | None:
    """A column of one saved episode row, or None when this agent does not write it."""
    return episodes[episode].get(column) or None


def render_run(folder: str | Path, run_id: str, out: str | Path, *, max_frames: int = 200) -> Path:
    root = Path(folder)
    settings = Results(root).manifest["settings"]
    world_learning = settings["realization"] == "world_learning"
    arms = (
        tuple(settings["world"]["arms"])
        if world_learning
        else (settings["world"]["corridor_length"],) * 2
    )
    g, positions = graph(arms), node_positions(arms)
    tables, _ = read_run(root, run_id)
    expert = {
        (r["episode"], r["step"]): r["expert_position"] for r in tables["evaluator"] if r["step"]
    }
    truth = {r["episode"]: r for r in tables["evaluator"] if not r["step"]}
    episodes = {r["episode"]: r for r in tables["episodes"]}
    frames = []
    for row in tables["steps"][:max_frames]:
        episode = row["episode"]
        figure, (world_axis, belief_axis, value_axis) = plt.subplots(1, 3, figsize=(11, 3.6))
        for left, right in g.edges:
            (x0, y0), (x1, y1) = positions[left], positions[right]
            world_axis.plot([x0, x1], [y0, y1], color="black", linewidth=1)
        if world_learning:
            food = dict(zip(g.patches, _json(truth[episode]["map"])))
        else:
            ep = episodes[episode]
            food = {
                g.node_at(0, int(ep["red_depth"])): "red",
                g.node_at(1, int(ep["blue_depth"])): "blue",
            }
        for node, (x, y) in positions.items():
            world_axis.scatter(
                x, y, s=260, color=COLOURS.get(food.get(node, ""), "white"), edgecolors="black"
            )
        expert_position = expert.get((episode, row["step"]))
        if expert_position not in ("", None):
            x, y = positions[int(str(expert_position))]
            world_axis.scatter(x + 0.15, y + 0.15, s=90, marker="s", color="orange", label="expert")
        x, y = positions[int(str(row["position"]))]
        world_axis.scatter(x - 0.15, y - 0.15, s=90, marker="o", color="green", label="learner")
        world_axis.set_title(f"{run_id}  episode {episode}  step {row['step']}", fontsize=8)
        world_axis.axis("equal")
        world_axis.axis("off")
        world_axis.legend(fontsize=6, loc="upper left", bbox_to_anchor=(-0.05, 1.0))
        if world_learning and row.get("map_marginal"):
            maps = np.array(_json(row["map_marginal"]))
            red = [
                sum(m for map_, m in zip(MAPS, maps) if map_[patch] == "red") for patch in range(3)
            ]
            belief_axis.bar(["arm 1", "arm 2", "arm 3"], red, color="tab:red")
            belief_axis.set_ylim(0, 1)
            belief_axis.set_title(
                f"P(red at patch); P(expert wants red) = {float(row['p_expert_red'] or 0):.2f}",
                fontsize=8,
            )
        elif ep_row(episodes, episode, "mean_w") is not None:
            ep = episodes[episode]
            masses = [float(ep[f"regime_{name}"]) for name in ("red", "blue", "stay")]
            belief_axis.bar(["red", "blue", "stay"], masses, color=["tab:red", "tab:blue", "grey"])
            belief_axis.set_ylim(0, 1)
            belief_axis.set_title(
                f"regime masses; mean c = ({float(ep['mean_w']):.2f}, {float(ep['mean_kappa']):.2f})",
                fontsize=8,
            )
        values = _json(row.get("action_values", ""))
        if isinstance(values, dict):
            value_axis.bar(list(values), list(values.values()))
        elif isinstance(values, list):
            finite = [(str(i), v) for i, v in enumerate(values) if v is not None]
            value_axis.bar([k for k, _ in finite], [v for _, v in finite])
        value_axis.set_title(f"action values; chose {row['action']}", fontsize=8)
        buffer = io.BytesIO()
        figure.tight_layout()
        figure.savefig(buffer, format="png", dpi=80)
        plt.close(figure)
        buffer.seek(0)
        frames.append(Image.open(buffer).convert("P"))
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(target, save_all=True, append_images=frames[1:], duration=500, loop=0)
    return target


def render_runs(folder: str | Path, *, runs: int = 3) -> list[Path]:
    """GIFs for the first ``runs`` seeds of each agent kind present."""
    root = Path(folder)
    chosen: list[str] = []
    for run_id in finished_runs(root):
        agent = run_id.rsplit("-seed", 1)[0]
        if len([r for r in chosen if r.rsplit("-seed", 1)[0] == agent]) < runs:
            chosen.append(run_id)
    return [render_run(root, run_id, root / "gifs" / f"{run_id}.gif") for run_id in chosen]
