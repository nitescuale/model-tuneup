# model-tuneup

An agent skill (Claude Code / Agent Skills format) to **evaluate and improve an already-trained tabular ML model with honest measurement**.

It is a single `SKILL.md` of about 1 000 words. There is no script to install: the agent writes its own code and follows the rules.

> **Status: experimental.** Tested on synthetic "junior" projects with a large hidden test set (5 pilots, 173 agent runs). Results are published in `bench/`, including the unfavourable ones.

## Why

Modern coding agents already know which knobs to turn on a model. What goes wrong is the measurement:
- a metric chosen silently;
- a validation that does not match deployment;
- gains that are noise, especially the best of many variants on small data;
- a final number that is optimistic.

model-tuneup tells the agent how to measure:
- derive the metric from the decision (costs, capacity, ranking);
- use one validation scheme that matches deployment;
- compare every candidate paired on the same folds, with a corrected standard error;
- adopt only clear gains;
- report the deployed model's real score next to the new one.

## Does it help? (bench/PILOT5-RESULTS.md)

Same projects and same data, agent alone vs agent with the skill (Opus 5.5), true gain measured on 30 000 hidden rows:

| Situation | Agent alone | With model-tuneup |
|---|---|---|
| 400 rows, 30 weak features, nothing to gain (12 projects) | −0.007 AUC on average (losses down to −0.059) | **+0.000** (never lost) |
| Same, but one real non-linear effect to find (6 projects) | −0.008 | **+0.008** (+0.016 paired, p = 0.03) |
| A leaking feature (3 projects) | +0.157 | +0.166 |
| Decision with error costs (3 projects) | +2.94 € per case | +2.90 € |

Its claimed gains were also less optimistic than the agent alone's. A run costs about 5% more than with the agent alone.

## Contents

| Path | What it is |
|---|---|
| `skills/model-tuneup/SKILL.md` | **The skill.** One file, no dependencies |
| `skills/model-tuneup-strict/` | Optional scripted variant: a measurement script (`tuneup.py`) freezes the objective, seals a test set and logs a statistical verdict for every change. For an audited trail; in the pilots it was not better than the SKILL.md alone and cost about 60% more |
| `tests/` | Unit tests of the strict variant's script (`python -m unittest discover -s tests`) |
| `bench/` | The benchmark: case generator, a harness that runs `claude -p` with and without a skill, the grader, and every pilot's results |

## Install (Claude Code)

Copy `skills/model-tuneup` into your project's `.claude/skills/` (or `~/.claude/skills/`). Then ask, for example, "améliore mon modèle" or "is my 0.82 AUC reliable?".

The strict variant also needs Python ≥ 3.10 with numpy, pandas, scipy and scikit-learn.

## Scope

Binary classification and regression on tabular data. Not for building a first model, deep learning or LLM fine-tuning.

## License

Apache-2.0
