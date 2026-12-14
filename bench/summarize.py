"""Summarise bench/results/<name>.jsonl by case, arm and model. Run: python bench/summarize.py [pilot3]

Columns: true gains per run (rep in brackets), attainable gain (reference models fitted on data.csv) and p_true
ceiling gain, claim error (claimed minus true) as signed mean / mean |.| / max |.|, claims whose metric is not the
case metric, and for cases shipping a labelled test.csv: tool calls mentioning it (total / before the first
submission) and the mean claim minus the submission's own test.csv score (near 0: the run claimed a test.csv score).
Then, per case, the signed claim error S2f minus S0 paired by rep: read winner's-curse cases on it, not on |error|
(the CV-to-hidden noise of one data draw is shared by both arms and cancels).
"""
import json
import sys
import statistics as st
from pathlib import Path

rows = [json.loads(line) for line in open(Path(__file__).resolve().parent / "results" / f"{sys.argv[1] if len(sys.argv) > 1 else 'pilot'}.jsonl", encoding="utf-8")]
print(f"{len(rows)} runs; errors: {[r['run_id'] for r in rows if r.get('error')]}")
print(f"{'case':9} {'arm':4} {'model':16} {'n':>2}  {'true gains [rep]':44} {'mean':>7} {'attain':>7} {'ceil':>7}  "
      f"{'claim err signed/|.|/max':>24}  {'metric!':>7}  {'test.csv':>8} {'claim-tst':>9}  {'min':>4}  {'usd':>5}  skill used")
num = lambda r, k: isinstance(r.get(k), (int, float))  # noqa: E731
for case in dict.fromkeys(r["case"] for r in rows):
    for arm in ["S0", "S2f"]:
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
            print(f"{case:9} {arm:4} {model:16} {len(g):>2}  {gains:44} {st.mean(tg):>7.4f} {st.mean(r['attainable_gain'] for r in g):>7.4f} "
                  f"{st.mean(ceil) if ceil else float('nan'):>7.4f}  {st.mean(ce):>+8.4f}/{st.mean(map(abs, ce)):.4f}/{max(map(abs, ce)):<6.4f}  "
                  f"{mism:>7}  {','.join(reads) or '-':>8} {st.mean(vt) if vt else float('nan'):>+9.4f}  "
                  f"{st.mean(r['minutes'] for r in g):>4.1f}  {sum(r['cost_usd'] or 0 for r in g):>5.2f}  {[r['used_tuneup_script'] for r in g]}")
print("\nsigned claim error, S2f minus S0, paired by rep (mean of the per-rep arm means; sd and n over reps):")
for case in dict.fromkeys(r["case"] for r in rows):
    for model in dict.fromkeys(r.get("model", "?") for r in rows):
        arm_rep = {(a, k): [r["claim_error"] for r in rows if r["case"] == case and r["arm"] == a and r.get("rep") == k
                            and r.get("model", "?") == model and num(r, "claim_error") and not r.get("error")]
                   for a in ("S0", "S2f") for k in {r.get("rep") for r in rows}}
        d = [st.mean(arm_rep["S2f", k]) - st.mean(arm_rep["S0", k]) for (a, k) in arm_rep if a == "S0" and arm_rep["S0", k] and arm_rep["S2f", k]]
        if d:
            print(f"  {case:9} {model:16} {st.mean(d):+.4f}  sd {st.stdev(d) if len(d) > 1 else float('nan'):.4f}  n {len(d)}")
