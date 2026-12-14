# Pilot 1 results (2026-12-14)

**Question.** On a junior's already-trained model, does an agent told to use model-tuneup (S2f) reach a larger *real* gain, and report it more accurately, than the same agent without the skill (S0)?

**Setup.** Claude Opus 5.5 via `claude -p`, 3 synthetic projects (3 000 rows each) with a 30 000-row hidden test drawn from the same generator, 3 repetitions per arm, 18 runs. True gain = submission vs the junior's model, both scored on the hidden test. Claim error = score announced by the agent minus true score of its submission.

| Case | Arm | True gain (3 runs) | Mean | Mean / max claim error | Minutes | Equiv. API $ (3 runs) |
|---|---|---|---|---|---|---|
| underfit (AUC, higher is better) | S0 | 0.076, 0.077, 0.079 | **0.078** | **0.005** / 0.007 | 4.9 | 1.21 |
| | S2f | 0.075, 0.072, 0.074 | 0.074 | 0.020 / 0.021 | 4.2 | 2.04 |
| costs (€ per transfer saved) | S0 | 2.69, 2.62, 2.69 | **2.67** | **0.17** / 0.21 | 2.3 | 1.46 |
| | S2f | 2.42, 2.42, 2.42 | 2.42 | 0.42 / 0.58 | 3.3 | 1.97 |
| plateau (AUC, nothing to gain) | S0 | 0, 0, 0 | 0 | 0.006 / 0.006 | 1.5 | 0.85 |
| | S2f | 0, 0, 0 | 0 | 0.003 / 0.003 | 2.7 | 1.51 |

## Verdict

**On these three cases the skill does not help.** The agent alone captured slightly more real gain on two cases and reported its numbers more accurately; on the plateau case both arms correctly announced no gain. The skill cost about 1.5x more tokens.

## Why (checked in the run artefacts)

1. **The sealed test is too small to measure anything precisely at this data size.** The skill holds out 20% (≈ 570-610 rows) and the agent reports the one-shot test score. With ~30 positives in the costs case, the 95% CI of the gain on that test spans 0.16 to 2.94 € per transfer; on underfit the claim misses the truth by 0.02 AUC each time. The agent alone used repeated cross-validation on all 3 000 rows and was closer to the truth.
2. **The adoption rule is too conservative for small data.** In the costs case a logistic regression was better than the random forest, but its verdict was `UNDECIDED` (≈ 130 frauds), so all three skill runs kept the forest. The agent alone switched to the logistic regression and saved 0.25 € more per transfer.
3. **The protection bought by the sealed test was not needed here**: skill runs made only 6 to 8 comparisons, too few for adaptive overfitting of the validation score to matter.
4. **The agent alone did not make the mistakes the skill guards against**: it picked the cost metric and the 5/(5+100) threshold by itself, did not overclaim on the plateau case and did not touch any test data.

## Limits

- 3 cases, 3 repetitions, one model, synthetic data. The cases contain the "textbook" traps that the preliminary study already expected recent models to handle (wrong metric, 0.5 threshold, underfitting, no headroom). They do not contain the failure modes the study predicted for agents alone: pressure to "do even better" after a plateau, hidden group or temporal leakage, an ambiguous objective.
- The "oracle" of the underfit case is weaker than what both arms reached; only true gains are used above.
