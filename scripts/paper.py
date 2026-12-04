"""Regenerate every number the paper reports from saved results.

python scripts/paper.py                      # all experiments
python scripts/paper.py --experiments e05 e10
python scripts/paper.py --check              # also compare with the receipts' printed values

Reads the run sets in results/paper/data/. Writes results/paper/experiments/<eNN>_<name>/
numbers.csv per experiment. With all experiments it also writes, in results/paper/, README.md
(the map: experiment -> run sets and probes read -> outputs), numbers.csv, numbers.tex (LaTeX
macros \\pn{<id>}, \\pnci{<id>}), tables/primary.tex (Table 2) and figures/fig2-4 (PDF).
--check compares the numbers with tests/references/paper_numbers.csv (the values the receipts
printed; rows with a note are known differences) and exits 1 on a disagreement.
"""

import argparse
import sys
from pathlib import Path

from social_learning.analysis.paper import (
    EXPERIMENTS,
    Results,
    check_reference,
    write_paper,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", default="results/paper/data", help="run sets")
    parser.add_argument("--out", default="results/paper", help="output folder")
    parser.add_argument("--experiments", nargs="*", default=list(EXPERIMENTS), choices=EXPERIMENTS)
    parser.add_argument("--check", action="store_true", help="compare with the receipts' values")
    parser.add_argument("--reference", default="tests/references/paper_numbers.csv")
    args = parser.parse_args()
    rows, figures = write_paper(Results(Path(args.results)), args.out, args.experiments)
    for path in figures:
        print(path)
    print(f"{len(rows)} numbers -> {args.out}")
    if args.check:
        problems = check_reference(rows, args.reference)
        print("\n".join(problems) or f"all checked numbers agree with {args.reference}")
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
