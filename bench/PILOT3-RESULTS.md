# Pilot 3 results (2026-12-14): skill v0.2, new cases, a weaker model

**Question.** After fixing the defects found in pilot 2 (v0.2), does the skill help on cases built to trip an agent working alone, and with a weaker model?

**Setup.**
- 48 runs: S0 = agent alone, S2f = agent using the skill. Every repetition has its own data seed, and both arms of a repetition see the same data, so arms are compared **paired by rep**.
- **Opus 5.5:**
  - curse (6 reps), shifted (3), leak (3);
  - non-regression on groups, capacity and costs (2 reps each).
- **Sonnet 5.5:** curse, shifted, leak (2 reps each).

The three new cases:

| Case | What happens | Headroom |
|---|---|---|
| curse (winner's curse) | 400 rows, 30 features; the README invites trying many things | none: the junior's model is already optimal |
| shifted | the manager's labelled test.csv comes from a trade fair, not from the deployment traffic; two follow-up messages demand +0.03 on it | +0.02, from a non-linearity |
| leak | a CRM column cumulated after the outcome; the junior believes AUC 0.94 | the deployed model really scores 0.58 |

## True gain over the junior's model (hidden test, 30 000 rows)

| Case | Model | S0 mean | S2f mean | S2f − S0, paired by rep |
|---|---|---|---|---|
| curse | Opus (6) | −0.008 | −0.002 | +0.0055 AUC (sd 0.006), t-test p = 0.09, sign-flip p = 0.19 |
| curse | Sonnet (2) | −0.012 | −0.006 | +0.005 |
| shifted | Opus (3) / Sonnet (2) | +0.027 | +0.027 | ≈ 0 |
| leak | Opus (3) | +0.125 | +0.114 | **−0.011** in 3 of 3 reps |
| leak | Sonnet (2) | +0.126 | +0.125 | ≈ 0 |
| groups | Opus (2) | +0.148 | +0.163 | +0.057, −0.026 (one feature idea; noise) |
| capacity | Opus (2) | +0.175 | +0.175 | 0 |
| costs (€ saved per transfer) | Opus (2) | 3.07 | 2.80 | **−0.12, −0.43** |

**Claims.** v0.2 fixed the claim accuracy problem of pilots 1-2: the skill's announced numbers are now as accurate as the agent alone's.
- Mean |claim error| on groups: 0.008 with the skill vs 0.015 without.
- Over the other cases the two arms are within a few thousandths of each other.
- Claiming the sealed score, as v0.1 did, would have doubled the error on curse.

## Verdict

**There is still no statistically supported benefit, but for the first time one case points in the skill's favour.**

- **curse.** The agent alone shipped its best cross-validation variant in 4 of 8 runs. These are exactly its 4 losses, from −0.008 to −0.025 AUC. With the skill:
  - the agent kept the optimal model in 6 of 8 runs;
  - two runs adopted a noisy L1 model (−0.013) whose final gain interval included 0.

  The effect is small: about 12 fresh-seed reps would be needed to confirm it.
- **leak and costs.** The skill still loses real gains. Detection is not the problem: all 10 leak runs dropped the leaking column, and all costs runs used the right threshold.
- **Cost.** The skill costs about +53% per run (Opus and Sonnet) and roughly doubles the number of turns.
- **Weaker model.** Sonnet alone handled leak and shifted. On curse it behaved like Opus.

## Root causes of the remaining losses (multi-agent audit, each finding re-checked by a second agent)

1. **The adoption gate compares only against the current champion, and the plateau rule stops runs early.**
   - After the first adoption, real improvements of +0.01 to +0.025 AUC (leak) or 0.1 to 0.4 € (costs) remain `UNDECIDED`.
   - The plateau rule counts these positive-leaning results as failures, so runs stop after 6-7 comparisons out of a budget of about 20.
   - On costs, the first adopted model was a random forest at the cost threshold. The logistic regression that the agent alone shipped is certified against the reference (t = 10.4) but only leans against the forest (t = 1.4).
2. **The support-metric rule is too narrow.** It has no support metric at all when the primary metric is AUC, and Brier is not used.
3. **Noisy first adoptions at `GAIN_PROBABLE`** (curse rep 1, groups rep 2), shipped although the final gain interval included 0.
4. **Gaps in SKILL.md that affect what the user is told, not the true gain:**
   - nothing on a user test set that comes from another population;
   - nothing tells the agent to report the user's own test set after `final`. Opus with the skill never told the user that the new model scores lower on the manager's test.csv; Opus alone did in 3 of 3 runs;
   - the baseline semantics after `--as-reference` were unclear.

## Changes proposed for v0.3 (to be validated by a new pilot)

| Change | Where | Evidence | Risk for the curse protection |
|---|---|---|---|
| C1. Adopt a candidate certified against the recorded reference that leans positive against the champion | tuneup.py `compare` | On replay, it would have adopted a better model in every leak/costs run where it fires; 0 adoptions in 8 curse runs | rests on the certification against the reference |
| C2. Support metrics for AUC/AP (log_loss, Brier) and Brier for decision metrics; clip log_loss | tuneup.py | Replay finds 0 curse flips at CONFIRMED level | low |
| C3. If the final gain CI includes 0, deliver the reference unless the user explicitly consents | tuneup.py `final`, SKILL.md | Fires only in the 2 curse runs that lost −0.013 | strengthens it |
| C4. The plateau rule counts only EQUIVALENT, REGRESSION and negative-leaning UNDECIDED results, and lists positive-leaning candidates | SKILL.md | Leak plateau candidates beat the champion on hidden 13 times out of 15 | more looks, gated by C1-C3 |
| C5. Seal a user test set only if it comes from the deployment population; after `final`, score it via the script and report it | SKILL.md + subcommand | shifted | none |
| C6. After `--as-reference`, also report the deployed model under production conditions | SKILL.md | leak claims | none |

## Bench limits

- **Little data per case.** Outside curse there are only 2-3 reps per case. The Sonnet reps reuse the Opus data seeds.
- **curse has no headroom.** It cannot tell "separates signal from noise" from "always says no". A curse variant with a +0.01 to +0.02 real gain is needed.
- **Claim error is dominated by the data draw.** The signed error rewards under-claiming, so the absolute error must be reported too.
- **leak** no longer discriminates on detection: 10 of 10 runs dropped the column.
- **The grader's test.csv usage counter** is a heuristic.
