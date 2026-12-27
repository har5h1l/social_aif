# Learning by Explaining: Social Inference and Learning in Active Inference

A learner watches or forages beside an expert that may want something else and may be wrong about
the world. The learner assumes the expert's model has the same structure as its own (*structural
synchrony*). It infers what the expert wants and which *cue* (a hint about the map that may be
wrong) it got, and uses that explanation to find its own food and to choose where to watch. The
learner is an active-inference agent, and so is the expert, except in the experiments where it
follows a rule. Everything happens in one foraging task.

**Paper: coming soon on arXiv.** This is version 2 of the project: a new task, new code and new results.
Until the paper is out, you can read
[the paper of version 1 (PDF)](https://github.com/har5h1l/social_aif/blob/v1.0.0/manuscript/paper.pdf).
Its code and data are at the tag [`v1.0.0`](https://github.com/har5h1l/social_aif/tree/v1.0.0).

## The task in brief

Two agents forage in a 5 x 5 grid with three patches: one holds red food, one blue, one nothing. The
learner wants red but does not know which patch has it. Each episode has nine steps, and the
measure is whether the learner finds its food in time (the code calls this `survived`). Alone, it can
check at most two patches, so it finds red at most two times in three. The expert may want red or
blue, and gets a cue: a map that is right 70% of the time.

If the expert walks to a patch and eats, what does that say? It depends on what the expert wants
and on whether its cue is right. The learner infers both, together with the map.

| Experiment | Question |
| --- | --- |
| 1. Understanding someone | On a known map, what does the expert want, even when it is mistaken? |
| 2. Learning about the world through them (main) | Does explaining the expert help the learner find its own food, and what does a wrong assumption cost? |
| 3. Choosing where to watch | Where would the learner watch the expert, and does it help it find food later? |
| 4. When they are built differently | The expert does not work as the learner assumes. Does explaining it still help? |

## Main results

Full run, 5,000 seeds. A learner that forages alone finds its food in time in 67.2% of episodes. The
gains below are percentage points over that learner, with 95% intervals.

- **Explaining the expert helps.** A learner that works out what the expert wants and which cue it got
  gains 16.0 points [15.5, 16.6].
- **Wrong assumptions cost.** Taking the expert's cue to be always right gains only 7.6 points
  [7.1, 8.2]. Taking the expert to want the same food gains 24.1 when that is true and loses 15.8 when
  it is not.
- **Choosing where to watch helps a little.** After one look, a learner that chose the most informative
  situation finds food 1.3 points [0.4, 2.2] more often than one that was given a random situation.
- **A different kind of expert can remove the gain.** Beside an expert that plans fewer steps ahead than
  the learner assumes, the gain is 0.7 points [0.2, 1.3]. Beside one that ignores food, the learner does
  slightly worse than alone (-1.4 points [-2.0, -0.8]).

## How it got here

Version 1 studied the two halves of this problem in separate tasks: inferring a preference on a
known map, and learning a map from an expert that could be mistaken. Version 2 joins them in one
task, because an error about what someone wants can turn into an error about the world. It also
tests what happens when the learner's assumptions about the expert are wrong. v2 shares no results
with v1.

## Quick start

Use Bash on macOS or Linux (on Windows, inside WSL 2). Install [uv](https://docs.astral.sh/uv/), then
clone the repository. `GIT_LFS_SKIP_SMUDGE=1` leaves out the saved results, which you do not need to try
the code.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/har5h1l/social_aif.git
cd social_aif
uv python install 3.12.11
uv sync --extra dev --extra visualization --locked
uv run python scripts/run.py --config configs/paper/foraging.toml --scale smoke
uv run python scripts/analyze.py --config foraging --root results/smoke
```

A smoke run checks the pipeline. Its numbers are not results.

| To… | Run |
| --- | --- |
| Rebuild every number and figure from the saved runs | `./run.sh paper` (extract the archive below first) |
| Repeat all runs and the analysis | `./run.sh reproduce-paper` (about 4 hours on 2 cores) |
| Run the tests and static checks | `./run.sh check` |

## Rebuild the numbers and figures from saved data

Install [Git LFS](https://git-lfs.com/), then download the archive (192 MiB; about 1.1 GB extracted), check it
and extract it:

```bash
git lfs install --local
git lfs pull --include="results/results.tar.gz"
shasum -a 256 -c results/results.tar.gz.sha256
tar -xzf results/results.tar.gz -C results
./run.sh paper
```

This rewrites `results/paper.csv`, `results/paper.tex` and `results/figures/`.
[Results format](docs/results.md)

## Find your way around

| If you want to… | Start here |
| --- | --- |
| Understand the model and the task | [Framework](docs/framework.md) and [the task](docs/tasks.md) |
| See what is tested | [Experiments](docs/experiments.md) and [configs](configs/README.md) |
| Run it | [Running](docs/running.md) |
| Read or extend the code | [Code walkthrough](docs/architecture.md), [library](src/social_learning/) and [tests](tests/) |
| Read saved tables | [Results format](docs/results.md) |

## Citation

Please cite this work as below, or use "Cite this repository" on GitHub.

> Shah, H., & Albarracin, M. (2026). *Learning by Explaining: Social Inference and Learning in Active
> Inference.* https://github.com/har5h1l/social_aif

```bibtex
@misc{shah2026learning,
  title  = {Learning by Explaining: Social Inference and Learning in Active Inference},
  author = {Shah, Harshil and Albarracin, Mahault},
  year   = {2026},
  url    = {https://github.com/har5h1l/social_aif}
}
```

See [`CITATION.cff`](CITATION.cff). When reporting reproduced results, also give the tag or commit you
used. The code is under the [MIT license](LICENSE).

## Contact

I'd welcome feedback. Reach me at [28hshah@gmail.com](mailto:28hshah@gmail.com). More about me:
[harshils.com](https://harshils.com).
