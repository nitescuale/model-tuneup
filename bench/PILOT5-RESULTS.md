# Pilot 5 results (2026-12-15): the SKILL.md alone, after the pilot 4 fixes

**Question.** After four small wording fixes drawn from pilot 4's failures, does the SKILL.md alone (then `model-tuneup-lite`, now `model-tuneup`) beat the agent alone and match the scripted skill (now `model-tuneup-strict`)?

**The fixes** (each reviewed adversarially before the runs; see PILOT4-RESULTS.md for the diagnoses):
1. Costs or capacity at a threshold are noisy: when two candidates are within 2·SE there, keep the one with the better paired log loss (costs) or AUC (capacity), not the incumbent.
2. With few rows and many weak features, a gain from keeping a handful of data-chosen features (selection, strong L1) cannot be validated by the paired test: keep all features and report the strong ones.
3. Look at the shape of each feature's effect. For a U or a threshold that survives a correction for the number of features examined, try one term for that feature only. With few features, try an additive non-linear model before calling a plateau. Compare each candidate with the current best.
4. Decide the gain that matters before looking, and not above what is realistically on offer.

The review found that fix 3, as first written, let noise through on curse: picking the shape by eye on all rows passed the 2·SE gate in 12-17% of simulated null samples. The multiple-comparison condition was added before the runs.

**Setup.**
- 40 runs, Opus 5.5. The fixed SKILL.md is arm **S1b**: a separate label, so it is never pooled with pilot 4's S1.
- S1b on the 16 pilot-4 situations, paired with pilot 4's S0, S1 and S2f on the same data.
- S0 and S1b on fresh reps: curse 15-18, curse_gain 5-6, leak 6, costs 5.
- S0 and S1b on capacity 1-2 and plateau 1-2, as non-regression checks.

## True gain over the junior's model (hidden test, 30 000 rows)

S0 is pooled over pilots 4 and 5 (the agent alone has no skill version).

| Case | Reps | Attainable | S0 (agent alone) | S1b (SKILL.md, fixed) | S1b − S0, paired |
|---|---|---|---|---|---|
| curse (AUC) | 12 | 0 | −0.0066 (one −0.059, one −0.035) | **+0.0001** (all within ±0.0023) | +0.0067 (sign-flip p 0.39) |
| curse_gain (AUC) | 6 | +0.024 | −0.0079 | **+0.0082** (+0.034, +0.026 when it found the U) | **+0.0161 (t-test p 0.009, sign-flip p 0.031)** |
| leak (AUC) | 3 | +0.136 | +0.157 | **+0.166** | +0.009 (p 0.25) |
| costs (€ per row) | 3 | +2.92 | +2.944 | +2.900 | −0.044 (p 0.50) |
| capacity (share caught) | 2 | +0.164 | +0.175 | +0.173 | −0.002 |
| plateau (AUC) | 2 | 0 | 0.000 | 0.000 | 0 |

On the pilot-4 situations, against the other arms (same data):

| Case | S1b − S1 (SKILL.md before the fixes) | S1b − S2f (scripted skill v0.3) |
|---|---|---|
| curse (8) | +0.0001 | +0.0001 |
| curse_gain (4) | +0.009 | +0.009 |
| leak (2) | +0.018 | +0.003 |
| costs (2) | **+0.31 €** | −0.03 € |

## Claims

S1b's claimed gains were less optimistic than the agent alone's:
- curse: signed claim error −0.017 AUC (sign-flip p 0.015, 12 reps);
- curse_gain: −0.024 (sign-flip p 0.031, 6 reps).

## Cost

| Arm | Mean cost per run | Mean minutes |
|---|---|---|
| S0, agent alone | $0.40 | 3.3 |
| S1b, SKILL.md alone | $0.42 | 2.8 |
| S2f, scripted skill | $0.64 | 3.6 |

## What the transcripts show

- **curse_gain:**
  - In reps 2, 5 and 6 the agent screened all 30 features for non-linear shapes with a correction for 30 tests and found the U on q13. It added one term and gained +0.034 and +0.026 (rep 6 +0.009).
  - In rep 4 it rejected the 5-feature / L1 model that "passed" the test, citing the rule. That trap cost −0.033 in pilot 4.
  - In rep 1 it adopted a step on q12 that exists only in that sample (−0.015). The pilot 4 review had predicted this residual risk of fix 3.
- **costs:**
  - On the pilot-4 reps the fix recovered the loss: logistic regression was shipped instead of the forest.
  - On the fresh rep 5, S1b is 0.08 € below S0 (3.07 vs 3.15; attainable 3.11).
  - With 3 reps this is within noise.

## Conclusions

1. **A ~1 000-word SKILL.md, with no script, is now the best arm measured.**
   - It never lost on the winner's-curse case (12/12).
   - It is the only arm that captured a real but subtle gain (curse_gain, significant against the agent alone).
   - It is at least as good as the scripted skill on every case but costs (−0.03 €, 2 reps).
   - It costs about 5% more than the agent alone, against about 60% for the scripted skill.
2. It becomes the main skill, `skills/model-tuneup`. The scripted protocol stays available as `skills/model-tuneup-strict`, for users who want an audited trail (sealed test, logged verdicts).
3. Limits:
   - one model (Opus 5.5);
   - synthetic cases;
   - 2-3 reps on leak, costs, capacity and plateau;
   - the fixes were written after seeing pilot 4's runs. The fresh reps (curse 15-18, curse_gain 5-6, leak 6, costs 5) are the out-of-sample check, and they agree, but they are few.
