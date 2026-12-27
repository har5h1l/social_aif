"""Draw the paper's figures from paper.csv.

python scripts/figures.py --root results
"""

import argparse
from pathlib import Path

from social_learning.runs import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=ROOT / "results", help="holds paper.csv")
    parser.add_argument("--out", type=Path, help="where to write; defaults to <root>/figures")
    args = parser.parse_args()

    from social_learning.analysis.figures import write_figures

    out = args.out or args.root / "figures"
    written = write_figures(args.root / "paper.csv", out)
    print(f"{len(written)} figure files written to {out}")


if __name__ == "__main__":
    main()
