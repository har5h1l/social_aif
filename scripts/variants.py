"""Print the numbers of a run with a limited view of the expert (configs/variants/).

python scripts/variants.py results/variants/near
"""

import argparse

import pandas as pd

from social_learning.analysis.variants import same_choices, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", help="the results folder of one run")
    args = parser.parse_args()
    table = summary(args.folder)
    with pd.option_context("display.max_rows", None, "display.width", 120):
        print(table.round(4).to_string(index=False))
    print(
        f"same actions, full and no_social_curiosity: {same_choices(args.folder):.1%} of episodes"
    )


if __name__ == "__main__":
    main()
