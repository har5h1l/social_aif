# Configs

One TOML per experiment configuration, at `configs/<label>/<task>/<name>.toml`. The
configuration key `realization` matches the task folder. The label determines where
`scripts/run.py` writes the runs.

| Label | Meaning | Pilot and full runs write to |
| --- | --- | --- |
| `paper/` | Configurations read by `scripts/paper.py`, including supplementary analyses | `results/paper/data/<task>/<name>/` |
| `diagnostics/` | Configurations for implementation and method checks | `results/diagnostics/data/<task>/<name>/` |

Smoke runs of any config write to `results/smoke/<task>/<name>/`. [Test configs](tests/)
are for the test suite. The [experiment map](../docs/experiments.md) and the generated
`results/paper/README.md` identify which configuration outputs each analysis reads. The
[running guide](../docs/running.md) describes the TOML sections.
