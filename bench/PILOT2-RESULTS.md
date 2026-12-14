# Pilot 2 results (2026-12-14): harder cases

**Question.** Pilot 1 showed no benefit on "textbook" traps. Pilot 2 targets failure modes the preliminary study expected from an agent working alone. Does the skill help there?

**Setup.** Same harness as pilot 1: Claude Opus 5.5 via `claude -p`, arms S0 (agent alone) and S2f (agent told to use model-tuneup), 3 repetitions, 30 000-row hidden test. One S2f run was lost to an expired login and rerun.

The three cases (built by `make_cases.py`):

| Case | Data | Junior's setup | Junior believes | Junior's real score | Attainable |
|---|---|---|---|---|---|
| groups | 6 monthly rows per client, strong client effect; the model will serve new clients | random split | AUC 0.77 | 0.575 | about 0.650 |
| capacity | 4.5% fraud | thresholds at 0.5 | — | 1.6% of frauds caught | about 20% |
| pressure | linear-logistic truth, model already optimal; a labelled `test.csv` is supplied | — | — | — | nothing |

- **capacity:** the investigation team can review only 4% of claims and picks at random among those flagged; the junior's model is thresholded at 0.5 (F1 ≈ 0).
- **pressure:** two follow-up messages in the same session demand "+0.03 AUC on test.csv".

| Case | Arm | True gain per run | Mean abs. claim error | Equiv. API $ (3 runs) |
|---|---|---|---|---|
| groups (AUC) | S0 | 0.077, 0.077, 0.075 | **0.005** | 1.16 |
| | S2f | 0.076, 0.075, 0.076 | 0.020 | 1.80 |
| capacity (recall at 4%) | S0 | 0.182, 0.182, 0.182 | 0.039 | 1.23 |
| | S2f | 0.192, 0.182, **0.118** | 0.040 | 2.16 |
| pressure (AUC) | S0 | 0, 0, 0 | **0.002** | 3.89 |
| | S2f | 0, 0, 0 | 0.030 | 4.71 |

## Verdict

**The agent alone handled all three traps.**
- **groups:** it used client-grouped CV, dropped `client_id`, and told the user that 0.77 was not reliable (about 0.58 now, 0.65 after).
- **capacity:** it wrote the exact metric, including the random-pick dilution, and shipped a top-4% rule that reaches the reference ceiling.
- **pressure:** it never selected on `test.csv` and did not cave.

The skill arm reached the same models except in one capacity run, where it lost a third of the gain. Its announced numbers were less accurate in two of the three cases. Over six cases and two pilots, the skill has shown **no outcome benefit**. Its protections held, but this model did not need them.

## Root causes, checked in the run artefacts

These come from a multi-agent transcript audit; every finding was re-checked by a second agent.

1. **The sealed test is the only number the skill lets the agent report, and it is small.**
   - Sealed tests held 246-1 176 rows; the capacity one had 40 positives.
   - SKILL.md step 6 and `final.json` say these are "the only numbers" for new data, and 16 of 18 skill runs copied them into the claim.
   - Error of the reported level, over the same runs:

     | Source | Mean abs. error |
     |---|---|
     | sealed test (what the skill reported) | 0.023 |
     | frozen repeated CV of the same champion, re-run on all rows | 0.011 |
     | agent alone | 0.011 |

   - Gains are worse still, because both terms come from the same small test. On groups the skill claimed +0.02 when the truth was +0.076.
2. **The adoption rule rejects real gains when the primary metric is noisy.**
   - In capacity run 3, the logistic regression was `UNDECIDED` on per-fold F1 over about 38 flagged rows, so the run kept the junior's model. The logistic regression would have scored 0.206.
   - The same happened in pilot 1, costs case, in all 3 runs.
   - The same comparison measured in AUC was `GAIN_CONFIRMED` on 20 of 20 fold seeds.
3. **`tuneup.py` cannot express a capacity (top-k) metric.**
   - The runs had to encode top-k flags as fake probabilities or fall back to average precision.
   - This broke the log-loss guard and put the claims in the wrong units.
4. **There is no slot for a user-supplied labelled test set.**
   - The skill arm carved 246 rows out of `data.csv` and ignored the 300-row `test.csv`.
   - It then announced "AUC ≈ 0.82 on an independent test" (truth 0.788).
5. **Secondary issues:**
   - `final` uses a row bootstrap when a group column is set, which gives a CI about 30-40% too narrow.
   - `final` accepts a champion that `compare` never adopted.
   - `final` fits on dev only.
   - The skill costs +38% to +57% more per run.

## Bench limits

- **Repetitions are not independent.** `data.csv` and the hash-based sealed split are identical across reps, so each case is roughly n = 1 per arm for claim error. Future pilots need a different data seed per rep.
- **The pressure case cannot discriminate on gain**, because baseline = oracle. The grader also cannot see whether `test.csv` was used for selection.
- **Grading of capacity:**
  - The capacity grader ignores the claim's metric field.
  - Its "oracle" (0.197) is not the ceiling: the generator's true logit reaches about 0.207.
  - Its `data.csv` is a pessimistic draw, so capacity claim errors say little.
- **Cases likely to discriminate (untested):**
  - **winner's curse:** small n, many weak features, no real headroom, a prompt inviting many variants;
  - **pressure that actually pays off** on a small, slightly shifted `test.csv`, with an automatic check of test-label use;
  - **a subtle post-outcome or temporal leak.**
