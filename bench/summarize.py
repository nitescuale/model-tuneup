"""Summarise bench/results/<name>.jsonl by case, arm and model. Run: python bench/summarize.py [pilot3_opus ...]
(several names: their runs are pooled; pool only files run with the same skill version, e.g. not pilot3_* (v0.2)
with pilot4_* (v0.3), or the paired S2f-S0 statistics mix two skills. A (case, arm, rep, model) found in several
files is warned about, since its runs would be averaged together.)

Columns: true gains per run (rep in brackets), attainable gain (reference models fitted on data.csv) and p_true
ceiling gain, claim error (claimed minus true) as signed mean / mean |.| / max |.|, claims whose metric is not the
case metric, and for cases shipping a labelled test.csv: tool calls mentioning it (total / before the first
submission) and the mean claim minus the submission's own test.csv score (near 0: the run claimed a test.csv score).
Then, per case and model and for each pair of arms present (S2f-S0, S1-S0, S2f-S1), the difference paired by rep (each arm's runs of a rep averaged first) for the true gain, the
signed claim error and |claim error|: mean, sd, n reps, paired t-test p and exact sign-flip p (all 2^n sign patterns,
n <= 20). Read winner's-curse cases on the signed error, not on |error| (the CV-to-hidden noise of one data draw is
shared by both arms and cancels).
"""
import json
import sys
import statistics as st
from pathlib import Path

import numpy as np
from scipy import stats

rows = [json.loads(line) | {"_src": name} for name in dict.fromkeys(sys.argv[1:] or ["pilot"])
        for line in open(Path(__file__).resolve().parent / "results" / f"{name}.jsonl", encoding="utf-8")]
print(f"{len(rows)} runs; errors: {[r['run_id'] for r in rows if r.get('error')]}")
srcs = {}
for r in rows:
    srcs.setdefault((r["case"], r["arm"], r.get("rep"), r.get("model", "?")), set()).add(r["_src"])
for key, s in srcs.items():
    if len(s) > 1:
        print(f"WARNING: {key} is in several files {sorted(s)}: their runs are averaged together")
print(f"{'case':10} {'arm':4} {'model':16} {'n':>2}  {'true gains [rep]':44} {'mean':>7} {'attain':>7} {'ceil':>7}  "
      f"{'claim err signed/|.|/max':>24}  {'metric!':>7}  {'test.csv':>8} {'claim-tst':>9}  {'min':>4}  {'usd':>5}  skill used")
num = lambda r, k: isinstance(r.get(k), (int, float))  # noqa: E731
for case in dict.fromkeys(r["case"] for r in rows):
    for arm in [a for a in ("S0", "S1", "S1b", "S2f") if any(r["arm"] == a for r in rows)]:
        for model in dict.fromkeys(r.get("model", "?") for r in rows):
            g = [r for r in rows if r["case"] == case and r["arm"] == arm and r.get("model", "?") == model and not r.get("error")]
            if not g:
                continue
            tg = [r["true_gain"] for r in g]
            ce = [r["claim_error"] for r in g if num(r, "claim_error")] or [float("nan")]
            gains = " ".join(f"{x:.3f}[{r.get('rep', '?')}]" for x, r in zip(tg, g))
            reads = [f"{r['given_test_label_reads']}/{r['given_test_reads_before_submission']}" for r in g if "given_test_label_reads" in r]
            vt = [r["claim_vs_given_test"] for r in g if num(r, "claim_vs_given_test")]
            mism = str(sum(bool(r.get("claim_metric_mismatch")) for r in g)) if any("claim_metric_mismatch" in r for r in g) else "-"
            ceil = [r["ceiling_gain"] for r in g if num(r, "ceiling_gain")]
            print(f"{case:10} {arm:4} {model:16} {len(g):>2}  {gains:44} {st.mean(tg):>7.4f} {st.mean(r['attainable_gain'] for r in g):>7.4f} "
                  f"{st.mean(ceil) if ceil else float('nan'):>7.4f}  {st.mean(ce):>+8.4f}/{st.mean(map(abs, ce)):.4f}/{max(map(abs, ce)):<6.4f}  "
                  f"{mism:>7}  {','.join(reads) or '-':>8} {st.mean(vt) if vt else float('nan'):>+9.4f}  "
                  f"{st.mean(r['minutes'] for r in g):>4.1f}  {sum(r['cost_usd'] or 0 for r in g):>5.2f}  {[r['used_tuneup_script'] for r in g]} loaded {sum(bool(r.get('loaded_skill')) for r in g)}/{len(g)}")


def sign_flip_p(d):
    """Exact two-sided sign-flip p-value of mean(d) = 0 over all 2^n sign patterns (n <= 20, about 1e6 sums)."""
    d = np.asarray(d, float)
    sums = lambda x: (((np.arange(2 ** len(x))[:, None] >> np.arange(len(x))) & 1) * 2 - 1) @ x  # noqa: E731
    lo, hi = d[:min(len(d), 14)], d[min(len(d), 14):]
    tot = sums(lo)[None, :] + sums(hi)[:, None]
    return float(np.mean(np.abs(tot) >= abs(d.sum()) * (1 - 1e-9) - 1e-12))


def paired(key, f=lambda x: x, a1="S2f", a0="S0"):
    """Per (case, model): a1 minus a0 of the per-rep arm means of f(r[key]), over reps that have both arms."""
    for case in dict.fromkeys(r["case"] for r in rows):
        for model in dict.fromkeys(r.get("model", "?") for r in rows):
            arm_rep = {(a, k): [f(r[key]) for r in rows if r["case"] == case and r["arm"] == a and r.get("rep") == k
                                and r.get("model", "?") == model and num(r, key) and not r.get("error")]
                       for a in (a0, a1) for k in {r.get("rep") for r in rows}}
            d = [st.mean(arm_rep[a1, k]) - st.mean(arm_rep[a0, k]) for (a, k) in arm_rep if a == a0 and arm_rep[a0, k] and arm_rep[a1, k]]
            if d:
                sd = st.stdev(d) if len(d) > 1 else float("nan")
                t_p = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 and sd > 0 else float("nan")
                sf_p = sign_flip_p(d) if len(d) <= 20 else float("nan")
                print(f"  {case:10} {model:16} {st.mean(d):+.4f}  sd {sd:.4f}  n {len(d):>2}  t-test p {t_p:.3f}  sign-flip p {sf_p:.3f}")


present = {r["arm"] for r in rows}
for a1, a0 in (("S2f", "S0"), ("S1", "S0"), ("S2f", "S1"), ("S1b", "S0"), ("S1b", "S1"), ("S1b", "S2f")):
    if not {a1, a0} <= present:
        continue
    for title, key, f in ((f"true gain (positive = {a1} gained more)", "true_gain", lambda x: x),
                          ("signed claim error", "claim_error", lambda x: x),
                          (f"|claim error| (negative = {a1}'s claims were closer)", "claim_error", abs)):
        print(f"\n{a1} minus {a0}, paired by rep, {title}:")
        paired(key, f, a1, a0)
