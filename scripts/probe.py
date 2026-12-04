"""Probe a finished world-learning run set, then analyze the probe.

A probe replays the run set's saved runs with one change and writes into the run set, at
<run set>/probes/<probe>/. All four resume at run boundaries.

retained: kept versus reset P(expert prefers red) at checkpoints.
first_action: forced wait versus best move at step 1.
hedging: in-arm waits of blue-expert episodes re-planned with a look-ahead that covers the rest
of the episode (steps 5 and 6).
horizon: step-1 decisions of late expert-present episodes re-planned at other look-aheads and
information weights.

python scripts/probe.py retained results/paper/data/world_learning/main --workers 4
python scripts/probe.py retained results/smoke/world_learning/main --checkpoints 2 4
python scripts/probe.py first_action results/paper/data/world_learning/learner_cues --agents preference_inferred_q0.6
python scripts/probe.py hedging results/paper/data/world_learning/longer_episodes_bonus_off --agents preference_inferred_a0_b0 --workers 2
python scripts/probe.py horizon results/paper/data/world_learning/main --agents preference_inferred --horizons 6 9 --weights 0,0 1,1
"""

import argparse

from social_learning.analysis.probes import run_probe
from social_learning.probes import (
    FIRST_ACTION_EPISODES,
    HEDGING_PER_CELL,
    HEDGING_STEPS,
    HORIZON_LATE,
    HORIZON_QUANTILES,
    PROBES,
    RETAINED_CHECKPOINTS,
)


def weight_pair(text: str) -> tuple[float, float]:
    """An ``ALPHA,BETA`` argument."""
    try:
        alpha, beta = (float(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: weights are written ALPHA,BETA") from None
    return alpha, beta


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("probe", choices=PROBES)
    parser.add_argument("folder")
    parser.add_argument(
        "--checkpoints", type=int, nargs="+", default=list(RETAINED_CHECKPOINTS),
        help="retained: episodes trained before each evaluation (default 10 20 40)",
    )  # fmt: skip
    parser.add_argument("--agents", nargs="+", help="first_action: the trained agents to probe")
    parser.add_argument(
        "--episodes", type=int, nargs="+", default=list(FIRST_ACTION_EPISODES),
        help="first_action: episodes to replay (default 0-9 and 30-39)",
    )  # fmt: skip
    parser.add_argument(
        "--steps", type=int, nargs="+", default=list(HEDGING_STEPS),
        help="hedging: steps whose in-arm waits are re-planned (default 5 6)",
    )  # fmt: skip
    parser.add_argument(
        "--per-cell", type=int, default=HEDGING_PER_CELL,
        help="hedging: waits sampled per agent, step and initial belief (default 20)",
    )  # fmt: skip
    parser.add_argument(
        "--horizons", type=int, nargs="+",
        help="horizon: look-aheads (default: the loop's and the whole episode)",
    )  # fmt: skip
    parser.add_argument(
        "--weights", nargs="+", type=weight_pair, metavar="ALPHA,BETA",
        help="horizon: information weight pairs, e.g. 0,0 1,1 (default: the agent's own and 0,0)",
    )  # fmt: skip
    parser.add_argument(
        "--quantiles", type=float, nargs="+", default=list(HORIZON_QUANTILES),
        help="horizon: quantiles of the kept P(expert prefers red) within each goal",
    )  # fmt: skip
    parser.add_argument(
        "--late", type=int, default=HORIZON_LATE,
        help="horizon: first episode index counted as late (default 10)",
    )  # fmt: skip
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.probe != "retained" and not args.agents:
        parser.error(f"{args.probe} needs --agents")
    folder, summary = run_probe(
        args.probe,
        args.folder,
        agents=args.agents,
        checkpoints=args.checkpoints,
        episodes=args.episodes,
        steps=args.steps,
        per_cell=args.per_cell,
        horizons=args.horizons,
        weights=args.weights,
        quantiles=args.quantiles,
        late=args.late,
        workers=args.workers,
    )
    print(folder)
    print(summary)


if __name__ == "__main__":
    main()
