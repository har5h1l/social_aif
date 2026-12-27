"""Make one config's derived tables and print its numbers, or replay one run step by step.

python scripts/analyze.py --config foraging --root results
python scripts/analyze.py --show foraging --agent full --seed 12
"""

import argparse
from pathlib import Path

from social_learning.runs import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--config", help="print this config's tables")
    what.add_argument("--show", metavar="CONFIG", help="replay one run of this config")
    parser.add_argument("--root", type=Path, default=ROOT / "results", help="results to read")
    parser.add_argument("--agent", help="with --show")
    parser.add_argument("--seed", type=int, help="with --show")
    parser.add_argument("--workers", type=int, default=1, help="processes making derived tables")
    args = parser.parse_args()
    if args.show and (args.agent is None or args.seed is None):
        parser.error("--show needs --agent and --seed")

    from social_learning.analysis.paper import find_folders

    name = args.show or args.config
    folders = find_folders(args.root)
    if name not in folders:
        parser.error(f"no results for {name} under {args.root}")
    if args.show:
        from social_learning.analysis.replays import show

        print(show(folders[name], args.agent, args.seed))
        return

    from social_learning.analysis.paper import config_tables, derive

    derive(folders[name], workers=args.workers)
    for row in config_tables(args.root, name):
        print(
            f"{row['part']:>13}  {row['quantity']:<22} {row['group']:<70}"
            f" {row['estimate']:9.3f} [{row['lower']:9.3f}, {row['upper']:9.3f}] {row['runs']:5d}"
        )


if __name__ == "__main__":
    main()
