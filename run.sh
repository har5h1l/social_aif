#!/usr/bin/env bash
# Reproduce the paper from a fresh clone. Every step only calls the scripts in scripts/.
#
#   ./run.sh check         install, run the checks, smoke-run paper and diagnostic configs and reproduction probes (about 10 minutes)
#   ./run.sh paper         numbers, tables and manuscript Figs. 4–6 from the run sets in results/paper/data/
#                          (about 3 minutes; needs the full runs, made by `reproduce-paper`)
#   ./run.sh reproduce-paper  every paper run set and reproduction probe at full scale, their analyses, then the
#                          paper (about 170 CPU-hours in all, so about two days at 4 workers)
#   ./run.sh diagnostics   the diagnostic run sets at full scale (about 18 CPU-hours)
#
# WORKERS=8 ./run.sh reproduce-paper   sets the processes per run set (default 4).
# Rerunning resumes: finished runs are skipped. Runs are deterministic (named random streams), so
# a rerun with the same code gives the same tables, and `paper.py --check` compares the numbers
# with the values recorded in tests/references/paper_numbers.csv.
set -euo pipefail
cd "$(dirname "$0")"

WORKERS="${WORKERS:-4}"
PY=(uv run python)

install() {
    uv sync --extra dev --extra visualization --locked
}

checks() {
    uv run pytest
    uv run black --check src scripts tools tests
    uv run isort --check-only src scripts tools tests
    uv run mypy src scripts tools
    uv run python -m compileall -q src scripts tools tests
}

# run <label> <scale>: every config of one label at one scale.
run() {
    for config in configs/"$1"/*/*.toml; do
        "${PY[@]}" scripts/run.py --config "$config" --scale "$2" --workers "$WORKERS"
    done
}

# analyze <folder>...: summary tables of each run set.
analyze() {
    for folder in "$@"; do
        "${PY[@]}" scripts/analyze.py "$folder"
    done
}

# probes <world-learning folder> [retained options]: the three probes the paper reads.
probes() {
    local world=$1
    shift
    "${PY[@]}" scripts/probe.py retained "$world/main" --workers "$WORKERS" "$@"
    "${PY[@]}" scripts/probe.py first_action "$world/main_bonus_off" \
        --agents preference_inferred_a0_b0 --workers "$WORKERS"
    "${PY[@]}" scripts/probe.py first_action "$world/learner_cues" \
        --agents preference_inferred_q0.6 preference_inferred_q0.8 preference_inferred_q0.95 \
        --workers "$WORKERS"
}

case "${1:-}" in
    check)
        install
        checks
        run paper smoke
        run diagnostics smoke
        analyze results/smoke/*/*/
        probes results/smoke/world_learning --checkpoints 2 4
        ;;
    paper)
        "${PY[@]}" scripts/paper.py --check
        ;;
    reproduce-paper)
        install
        run paper full
        probes results/paper/data/world_learning
        analyze results/paper/data/*/*/
        "${PY[@]}" scripts/paper.py --check
        ;;
    diagnostics)
        install
        run diagnostics full
        analyze results/diagnostics/data/*/*/
        ;;
    *)
        sed -n '2,14p' "$0"
        exit 2
        ;;
esac
