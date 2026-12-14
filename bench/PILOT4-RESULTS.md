# Pilot 4 results (2026-12-14): is a well-written SKILL.md alone enough?

**Question.** The full skill (v0.3: SKILL.md + `tuneup.py`) costs more and is heavier to maintain. Does a single SKILL.md of about 700 words, with no script (`skills/model-tuneup-lite`), protect as well?

**Setup.**
- 48 runs, Opus 5.5, three arms on the same data per rep, compared **paired by rep**:
  - S0 = agent alone;
  - S1 = agent told to use `model-tuneup-lite` (SKILL.md only);
  - S2f = agent told to use `model-tuneup` v0.3.
- Situations (16):
  - curse reps 7-14, fresh data never used before (no headroom: the junior's model is already optimal);
  - curse_gain reps 1-4 (new: same trap, but a real fix exists, worth +0.017 to +0.034);
  - leak reps 4-5;
  - costs reps 3-4.
- Every S1 and S2f run loaded its skill (16/16 each); no run errored.

## True gain over the junior's model (hidden test, 30 000 rows)

| Case | Attainable | S0 | S1 (SKILL.md only) | S2f (v0.3) |
|---|---|---|---|---|
| curse (8 reps, AUC) | 0 | −0.0038 (one −0.035) | **0.0000** (8/8 kept the reference) | **0.0000** (8/8) |
| curse_gain (4 reps, AUC) | +0.023 | −0.013 | −0.006 | −0.006 |
| leak (2 reps, AUC) | +0.138 | +0.158 | +0.150 | **+0.164** |
| costs (2 reps, € saved per row) | +2.82 | +2.84 | **+2.50** | +2.84 |

Paired differences (sign-flip p in brackets; with 2-8 reps, none is significant on true gain):
- curse: S1 − S0 = S2f − S0 = +0.0038 (0.62); S2f − S1 = 0 exactly.
- curse_gain: S1 − S0 +0.0074, S2f − S0 +0.0075, S2f − S1 +0.0001.
- leak: S1 − S0 −0.008, S2f − S0 +0.0065, S2f − S1 +0.0145.
- costs: S1 − S0 **−0.34 €** (both reps), S2f − S0 +0.005.

## Claims

- On curse, S1's claims were less optimistic than S0's: signed claim error −0.015 AUC (sign-flip p = 0.023, 8 reps). For S2f it was −0.009 (p = 0.16).
- Elsewhere the three arms claim about equally well.
- One bad S2f claim: curse_gain rep 1 claimed +0.058, true −0.023 (below).

## Cost

| Arm | Total cost (48 runs) | Mean minutes per run |
|---|---|---|
| S0 | $6.3 | 3.1 |
| S1 | $6.0 | 2.7 |
| S2f | $10.2 | 3.6 |

The SKILL.md alone costs nothing extra; v0.3 costs about +60%.

## What went wrong, and why (each diagnosis checked by a second agent)

**costs, S1 (−0.34 € in both reps): a fixable gap in the lite wording.**
- S1 shipped a random forest at the threshold p*; S0 and S2f shipped a logistic regression at the same p*. The forest ranks worse at low probabilities; calibrating it does not close the gap.
- A cost at a threshold is decided by a few hundred positives, so its paired SE (≈ 0.15-0.2 €) is larger than the real gap (≈ 0.3 €). The lite rule "adopt only if d̄ > 2·SE, else keep the current (simpler) model" kept the incumbent forest (rep 3), or let a forest variant pass against the thresholded forest while logistic regression could not (rep 4).
- Smoother metrics on the same folds already favoured the logistic regression. A tie-break on paired log loss, limited to decision metrics, would have shipped it in both reps.
- S2f did not rely on that either: it reached logistic regression via GAIN_PROBABLE (rep 4) and GAIN_VS_REFERENCE (rep 3).

**curse_gain: nobody captured the real gain.**
- No agent in any arm tried the one fix that works: a single (q13 − 4)² term. Arms tried generic families (boosting, forests, splines on everything, selection).
- At 500 rows that fix is hard to see: pre-specified, it passes 2 SE only in some reps (rep 2 clearly, rep 3 borderline).
- The 2·SE gate per candidate let three false gains through among the 8 skill runs, because some samples favour non-linear or sparse models in every fold:
  - S1 rep 4 shipped an L1 model keeping a few features: −0.033.
  - S2f rep 1 shipped untuned boosting: −0.023. `final` delivered it because the all-rows CV interval excluded 0, but 389 of those 500 rows had been used to select it.
  - S2f rep 4 adopted a 5-feature selection (true −0.019); `final` withheld it.
- S0 fell into the same traps (reps 1 and 4).
- All four S2f agents set delta_min = 0.02, as large as the gain on offer, which would also have labelled the real fix GAIN_NEGLIGIBLE in rep 3.

**leak, S1 rep 5 (−0.015 vs S0): mostly which models the agent tried.**
- The true signal is a step; plain logistic regression cannot fit it (≈ 0.705 on all reps). Depth-1 boosting or a logistic + shallow-boosting blend reach 0.715-0.721.
- S1 tried forests, deep boosting and splines instead, then stopped at its plateau after about 11 candidates. On S1's own folds, the existing rule would have adopted the blend (t = 4.7) or stumps (t = 2.7).
- S0 found the blend unaided in rep 5 and missed it in rep 4, so part of this is noise in candidate choice.

## Conclusions

1. **The SKILL.md alone protects as well as v0.3 against the winner's curse** (curse: 8/8 identical, and less optimistic claims than the agent alone), and matches it on curse_gain.
2. **It loses where v0.3's machinery happened to help:**
   - costs, a concrete wording gap with a one-line fix;
   - leak, mostly candidate choice.
3. **Neither skill finds a real but subtle gain** (curse_gain). Both mostly protect against false gains; neither adds real ones.
4. **v0.3 costs about 60% more** for this.

Pilot-size caveat: 2 reps for leak and costs, so those differences are indications, not measurements.

## Changes this suggests for the SKILL.md alone

These are small, and each was checked against the runs above:
- **Decision metrics:** when two candidates' cost differs by less than 2·SE, keep the one with the better paired log loss, not the incumbent. "Simpler" means fewer degrees of freedom (a logistic regression is simpler than a forest).
- **Small n, weak signal:** a gain coming from a handful of features picked by the data cannot be validated by the paired CV gate. Keep the full (shrunk) model and report the concentrated features. Every grid you set after seeing results counts toward the budget.
- **Candidates:** look at the shape of each feature's effect; for a U or threshold shape, try one term for that feature only. With few features, try an additive non-linear model (depth-1 boosting, or a blend with the linear model) before calling a plateau. Compare each candidate with the current best.
- **Threshold:** do not set the minimal worthwhile gain at or above the gain you hope to find.

Each one needs a re-run of curse (must stay at 0), curse_gain, leak and costs before it is kept.
