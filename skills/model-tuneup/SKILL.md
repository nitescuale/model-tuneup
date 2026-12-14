---
name: model-tuneup
description: Evaluate and improve an already-trained tabular ML model (classification or regression) with honest measurement. Use when the user has a working model and asks to improve it, tune it, check whether its score is reliable, or choose a decision threshold, e.g. "améliore mon modèle", "is 0.82 AUC good?", "tune my XGBoost". Not for building a first model, deep learning or LLM fine-tuning.
---

# model-tuneup

You already know how to tune models. What goes wrong is **measurement**: the wrong metric, a validation that does not match deployment, gains that are noise, and a final number that is optimistic. Follow these rules; write your own code.

## 1. Understand before measuring
- Find the target, the features, the model, how the user validated it and the score they believe.
- **When is the prediction made, and on whom?** For each feature ask "is it known at that moment, with that value?". Columns updated after the event (cumulative counts "at extraction date", statuses, post-decision fields) leak: drop or rebuild them.
- **Do rows share an entity** (client, patient, machine) or a time order? Then a random split is optimistic.
- Report any validity problem first, with the corrected estimate of the user's current model.

## 2. Objective from the decision
Derive the metric from what the prediction drives; ask, or state your assumption in plain words.
- Known costs of a false alarm (C_FP) and a miss (C_FN) → expected cost per case, deciding at p* = C_FP / (C_FP + C_FN) on calibrated probabilities.
- A team that can only review X% of cases → share of positives caught in the top X% scores.
- Ranking → AUC. Rare positives without costs → average precision. Regression → RMSE or MAE.
- Never accuracy by default. The threshold is part of the model.

## 3. One validation scheme, matching deployment, for everything
- Grouped folds by entity, or time-ordered splits, if step 1 says so. All preprocessing is fitted inside the folds.
- Repeated K-fold (e.g. 5 folds × 3+ repeats) with **the same folds for every candidate**, including the user's original model reproduced faithfully: that is the honest baseline.
- A labelled test set given by the user is **never** used to choose anything. If it is not drawn from the population the model will serve, say so.

## 4. Improve without fooling yourself
- Levers, most likely first: decision layer (threshold/calibration), model family, legitimate features, a few key hyperparameters, regularisation.
- **Look at the shape of each feature's effect** (target rate by value or bin). If one or two show a U or a threshold too clear to be chance among all the features you looked at (e.g. likelihood-ratio p < 0.05 / number of features), try one term for those features only ((x−c)², a step, or a spline on that feature), never a transform of every feature: many terms drown one real effect at small n. With few features, try an additive non-linear model (depth-1 boosting, or a blend of the linear model and shallow boosting) before calling a plateau.
- Compare each candidate to **the current best** (not an earlier model), **paired on the same folds**: d = per-fold differences (n values, K folds per repeat), mean d̄, sd s. Corrected standard error SE = s·√(1/n + 1/(K−1)).
- **Adopt only if d̄ > 2·SE and the gain matters for the decision.** Otherwise keep the current model, even if the candidate's mean is higher. Decide what gain matters before looking, and not above what you can realistically hope for (e.g. 0.005-0.01 AUC), or a real fix gets rejected.
- **Costs or capacity at a threshold are noisy** (a few hundred positives decide them, so SE is large). When two candidates differ by less than 2·SE on such a metric, keep the one with the better paired log loss (for costs) or AUC (for capacity), not the incumbent.
- **Winner's curse:** the best of many variants looks better than it is, more so with small data. Do not ship the variant with the highest CV mean among many unless it passes the rule above against the original model. With few rows and many weak features, expect the original or a uniformly shrunk version of it (L2) to win. A gain that comes from keeping a handful of features chosen by the data (feature selection, strong L1) cannot be validated by this paired test, because the same lucky features help in every fold: in that regime keep all features and report the strong ones as a finding. Every grid or range set after seeing results counts toward the budget.
- Budget about 20 candidates. Stop at a plateau (about 5 in a row without an adopted gain), and say why you stopped.
- If the user pushes for a higher score on their own test set, explain that tuning on it would only inflate that number; do not do it.

## 5. Numbers you report
- Expected score on new data = the repeated-CV mean of the final model ± about 2·SE. Shade it down if you tried many variants and say so.
- Baseline = the model actually deployed today, measured the same way under production conditions (with any leaking feature as it will really be at prediction time).
- Refit the final model on all rows. If the user has their own test set, score both models on it once, at the end, and explain any difference.
- In plain language for the user: verdict in 3 lines, effect on their decision (e.g. per 1 000 cases), what was tried and rejected, validity problems found, what would be needed to go further. No clear gain is a valid outcome: say it.
