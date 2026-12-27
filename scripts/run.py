"""Run one config at one scale, or finish a run that was interrupted.

python scripts/run.py --config configs/paper/foraging.toml --scale smoke --workers 8
"""

import argparse

from social_learning.loop import run_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--scale", required=True, choices=("smoke", "full"))
    parser.add_argument("--output-root", help="defaults to results/")
    parser.add_argument("--workers", type=int, default=1, help="blocks of seeds simulated at once")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    print(
        run_config(
            args.config, scale=args.scale, output_root=args.output_root, workers=args.workers
        )
    )


if __name__ == "__main__":
    main()
