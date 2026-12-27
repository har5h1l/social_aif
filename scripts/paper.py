"""Rebuild the derived tables and compute every reported number from saved results.

python scripts/paper.py --root results --workers 8 --check printed.csv
"""

import argparse
from pathlib import Path

from social_learning.analysis.paper import check, write_paper
from social_learning.runs import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=ROOT / "results", help="results to read")
    parser.add_argument("--out", type=Path, help="where to write; defaults to the root")
    parser.add_argument("--check", type=Path, help="CSV of printed values to compare with")
    parser.add_argument("--workers", type=int, default=1, help="processes making derived tables")
    args = parser.parse_args()
    out = args.out or args.root
    rows = write_paper(args.root, out, workers=args.workers)
    print(f"{len(rows)} numbers written to {out}")
    if args.check:
        problems = check(rows, args.check)
        print("\n".join(problems) or "the printed values agree")
        if problems:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
