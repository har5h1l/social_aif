#!/usr/bin/env bash
# Check the code and run the experiments. Every step only calls the scripts in scripts/.
#
#   ./run.sh check             install, run the tests and static checks
#   ./run.sh smoke             every paper and supplementary config at smoke scale, then the analysis
#   ./run.sh reproduce-paper   the same at full scale (5,000 seeds), in results/: everything the paper reports
#   ./run.sh paper             only the analysis: derived tables, reported numbers and figures from results/
#
# Rerunning resumes: finished blocks of seeds are skipped.
# WORKERS=8 sets how many processes run at once (default 4).
# RESULTS=<folder> changes where results are read and written (default results).
set -euo pipefail
cd "$(dirname "$0")"

WORKERS="${WORKERS:-4}"
RESULTS="${RESULTS:-results}"
PY=(uv run python)

install() {
    uv sync --extra dev --extra visualization --locked
}

checks() {
    printf '%s\n' tests/test_*.py | xargs -P "$WORKERS" -I{} uv run pytest -q {}
    uv run black --check src scripts tools tests
    uv run isort --check-only src scripts tools tests
    uv run mypy src scripts tools
    uv run python -m compileall -q src scripts tools tests
}

# run <scale>: every paper config, then every supplementary one, each with WORKERS blocks of seeds at once.
run() {
    for config in configs/paper/*.toml configs/supplementary/*.toml; do
        "${PY[@]}" scripts/run.py --config "$config" --scale "$1" --output-root "$RESULTS" \
            --workers "$WORKERS"
    done
}

# analyze <root>: rebuild the derived tables, every reported number and the figures from <root>.
analyze() {
    "${PY[@]}" scripts/paper.py --root "$1" --workers "$WORKERS"
    "${PY[@]}" scripts/figures.py --root "$1"
}

case "${1:-}" in
    check)
        install
        checks
        ;;
    smoke)
        printf '%s\n' configs/paper/*.toml configs/supplementary/*.toml |
            xargs -P "$WORKERS" -I{} \
                uv run python scripts/run.py --config {} --scale smoke --output-root "$RESULTS"
        analyze "$RESULTS/smoke"
        ;;
    paper)
        analyze "$RESULTS"
        ;;
    reproduce-paper)
        install
        run full
        analyze "$RESULTS"
        ;;
    *)
        sed -n '2,12p' "$0"
        exit 2
        ;;
esac
