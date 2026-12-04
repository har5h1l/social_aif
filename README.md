# Learning by Explaining: Social Inference and Learning in Active Inference

**Paper:** [Learning by Explaining: Social Inference and Learning in Active Inference (PDF)](manuscript/paper.pdf) — preprint draft, 3 December 2026.

This repository accompanies the first version of *Learning by Explaining*. The study asks how
an active-inference learner can learn by explaining another agent's behavior. The learner uses
a generative model to infer what an expert wants and what it may believe, including when that
belief is wrong. The same model helps the learner infer the state of the environment, decide
when to seek social information, and choose how to act on what it learns.

- **Preference learning** infers the expert's preferences from its choices across known layouts.
- **World learning** jointly infers the hidden map and the expert's preferences and private
  evidence, reconstructing the expert's beliefs under each hypothesis.

The repository contains the implementation, experiment configurations, and analysis for the
preprint. [Experimental data](results/README.md) · [Documentation](docs/README.md)

![The learner reconstructs the expert’s belief and action under each hypothesis and uses the resulting social observation to update its beliefs about the expert and the world.](docs/framework-diagram.png)

*Figure 1 from the manuscript. The learner’s model of the expert over one step.*

## Quick start

Use Bash on macOS or Linux. On Windows, run these commands inside WSL 2 with a Linux
distribution and its own Git, Git LFS, and uv installations. The saved-data workflow was
verified on Apple silicon macOS.

Install Git and [uv](https://docs.astral.sh/uv/), then clone the repository and install its
locked dependencies with Python 3.12.11. If you are reproducing a cited result, check out its
software tag or commit before installing. Skipping Git LFS downloads at clone time lets you
try the code without fetching the paper data.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/har5h1l/social_aif.git
cd social_aif
uv python install 3.12.11
uv sync --extra dev --extra visualization --locked
```

| Workflow | Command | What to expect |
| --- | --- | --- |
| Try a small experiment | `uv run python scripts/run.py --config configs/paper/preference_learning/main.toml --scale smoke` | Writes to `results/smoke/preference_learning/main/`. No archive needed. |
| Rebuild the paper results from saved data | `./run.sh paper` | Download and extract the archive below first. Allow about 3 minutes. |
| Rerun the full experiments and rebuild the paper results | `./run.sh reproduce-paper` | Start with an empty `results/paper/data/`. Allow about 170 CPU-hours. Completed runs are skipped on restart. |
| Verify the implementation | `./run.sh check` | Tests, static checks, smoke experiments, and smoke replays. Allow about 10 minutes. |

For full reproduction, the default is four worker processes per configuration. Set
`WORKERS=8` before the command to use eight. Timings are estimates and depend on the machine.
[Reproduction guide](docs/running.md)

## Rebuild the figures from saved data

Install [Git LFS](https://git-lfs.com/) and run these commands from the repository root.
The download is 979 MiB (about 1.03 GB), and the extracted results use about 2.3 GiB.
Extract into a checkout without an existing `results/paper/` directory.

```bash
git lfs install --local
git lfs pull --include="results/paper.tar.gz"
shasum -a 256 -c results/paper.tar.gz.sha256
```

On Linux, `sha256sum -c results/paper.tar.gz.sha256` also verifies the archive. Proceed once
the checksum reports `OK`.

```bash
tar -xzf results/paper.tar.gz -C results
./run.sh paper
```

The command checks numerical references and writes `results/paper/numbers.csv`,
`results/paper/tables/primary.tex`, and the figure PDFs under `results/paper/figures/`.
Manuscript Figure 5 is `fig4_acquisition_use.pdf`. Figures 4 and 6 are
`fig2_social_inference.pdf` and `fig3_seeking.pdf`, respectively.
[Results format](docs/results.md)

## Find your way around

| If you want to… | Start here |
| --- | --- |
| Understand the model and the two tasks | [Model and tasks](docs/README.md#understand-the-model) |
| Match results in the paper to experiments and settings | [Experiment map](docs/experiments.md) and [configs](configs/README.md) |
| Read or extend the implementation | [Code walkthrough](docs/architecture.md), [library](src/social_learning/), and [tests](tests/) |
| Read the saved tables and verify where they came from | [Results format](docs/results.md) |

## Citation

If you use this software or build on the methods described in the paper, please cite:

> Shah, H. (2026). *Learning by Explaining: Social Inference and Learning in Active Inference.*

When reporting reproduced results, also cite the software tag or commit you used.
See [citation metadata](CITATION.cff) and the [MIT license](LICENSE).

## Feedback

The research and implementation remain under active development. Feedback and questions are
welcome by [email](mailto:28hshah@gmail.com) or through the
[repository's issue tracker](https://github.com/har5h1l/social_aif/issues).
