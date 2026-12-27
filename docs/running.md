# Running

## Install

Install Python 3.12.11 and [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync --extra dev --extra visualization --locked
```

## `run.sh`

| Command | What it does |
| --- | --- |
| `./run.sh check` | install, run the tests and static checks |
| `./run.sh smoke` | run every paper and supplementary config at smoke scale, then the analysis and the figures |
| `./run.sh reproduce-paper` | the same at full scale (5,000 seeds), written to `results/`: everything the paper reports |
| `./run.sh paper` | only the analysis: the derived tables, every reported number and the figures, from the runs in `results/` |

`WORKERS=8 ./run.sh reproduce-paper` sets how many processes run at once (default 4). Rerunning resumes.
`RESULTS=<folder>` changes where results are read and written (default `results/`).

## One config

```bash
uv run python scripts/run.py --config configs/paper/foraging.toml --scale smoke
```

The scale is `smoke` (50 seeds) or `full` (5,000). `--workers N` simulates N blocks of
seeds at once. `--output-root` changes the results root. Running the same command again finishes an
interrupted run. See [saving and resuming](results.md#saving-and-resuming).

## Analysis

```bash
uv run python scripts/analyze.py --config foraging --root results/smoke
```

This makes the config's derived tables and prints its numbers. Configs that take the solitary
learner from `foraging` need it under the same root; without it those rows are left out.
`--workers N` makes the derived tables in N processes.

```bash
uv run python scripts/analyze.py --show foraging --agent full --seed 12 --root results/smoke
```

This replays one run and prints every step with its beliefs and action values.

```bash
uv run python scripts/paper.py --root results/smoke
```

This rebuilds every derived table, then writes `paper.csv` and `paper.tex` under the root (or
`--out`). `./run.sh paper` runs this and then draws the figures. It uses the runs it finds and says
what it leaves out. `--workers N` makes the derived tables in N processes. Run it again after a change
to the analysis code. `--check <csv>` compares the numbers with printed values. The default root is `results/`, which holds the full runs.

```bash
uv run python scripts/figures.py --root results/smoke
```

This draws the figures from `paper.csv` under the root, and writes them to `<root>/figures/` (or
`--out`). It needs the `visualization` extra, and rows from every config that a figure shows; if a row
is missing it names it and writes nothing.

## Cost

On a 2-core ARM machine with `WORKERS=2`, `./run.sh reproduce-paper` took 3 hours 49 minutes, and each
worker used about 830 MB of memory.

Measure time and memory before an expensive run. The limit counts the whole process tree and stops it
when a limit is passed:

```bash
uv run python tools/launch.py --minutes 60 --memory-mib 6144 -- uv run python scripts/run.py --config configs/paper/foraging.toml --scale smoke --workers 4
```

## Checks

```bash
uv run pytest
```

```bash
uv run black --check src scripts tools tests && uv run isort --check-only src scripts tools tests
```

```bash
uv run mypy src scripts tools && uv run python -m compileall -q src scripts tools tests
```
