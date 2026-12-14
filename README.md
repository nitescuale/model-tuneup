# model-tuneup

An agent skill (Claude Code / Agent Skills format) to **evaluate and improve an already-trained tabular ML model with honest measurement**.

> **Status: experimental (v0).** A first pilot comparing an agent with and without the skill is running. Results will be published in this repository, including unfavourable ones.

## Why

Modern coding agents already know which knobs to turn on a model. What goes wrong is the measurement: a metric chosen silently, gains that are noise, the test set read during tuning. model-tuneup moves every number into a script:

- the objective (metric, error costs, smallest useful gain) is frozen before any measurement;
- 20% of the data is sealed as a test set, read once at the end;
- every change is run on the same frozen cross-validation folds and judged by a paired statistical verdict (Nadeau-Bengio corrected), not by the agent;
- the decision threshold can be derived from the costs of errors.

## Contents

| Path | What it is |
|---|---|
| `skills/model-tuneup/SKILL.md` | The skill: hard rules and a 7-step procedure |
| `skills/model-tuneup/scripts/tuneup.py` | The single measurement script: `init`, `cv`, `compare`, `threshold`, `final`, `status` |
| `skills/model-tuneup/templates/entry_template.py` | Template of the `fit_predict` entry the agent writes for each model version |
| `tests/` | Unit tests of the script (`python -m unittest discover -s tests`) |
| `bench/` | Pilot benchmark: synthetic "junior" projects with a large hidden test set, a harness that runs `claude -p` with and without the skill, and a grader |

## Install (Claude Code)

Copy `skills/model-tuneup` into your project's `.claude/skills/` (or `~/.claude/skills/`). Requires Python ≥ 3.10 with numpy, pandas, scipy and scikit-learn.

## Scope of v0

Binary classification and regression on tabular data. Not for building a first model, deep learning or LLM fine-tuning.

## License

Apache-2.0
