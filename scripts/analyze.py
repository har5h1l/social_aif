"""Analyze one run set from its saved tables (summary, contrasts, common records), and
optionally render GIFs of its runs.

python scripts/analyze.py results/paper/data/preference_learning/main
python scripts/analyze.py results/smoke/world_learning/main --gifs --runs 1

Writes <run set>/analysis/ and, with --gifs, <run set>/gifs/.
"""

import argparse

from social_learning.analysis.summary import analyze_folder


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder")
    parser.add_argument("--gifs", action="store_true", help="also render GIFs of saved runs")
    parser.add_argument("--runs", type=int, default=3, help="GIFs per agent")
    args = parser.parse_args()
    for item in analyze_folder(args.folder, gifs=args.gifs, runs=args.runs):
        print(item)


if __name__ == "__main__":
    main()
