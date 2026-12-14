"""Summarise bench/results/pilot.jsonl by case and arm. Run: python bench/summarize.py"""
import json
import sys
import statistics as st
from pathlib import Path

rows = [json.loads(line) for line in open(Path(__file__).resolve().parent / "results" / f"{sys.argv[1] if len(sys.argv) > 1 else 'pilot'}.jsonl", encoding="utf-8")]
print(f"{len(rows)} runs; errors: {[r['run_id'] for r in rows if r.get('error')]}")
print(f"{'case':9} {'arm':4} {'n':>2}  {'true gains':34} {'mean':>7}  {'|claim err| mean/max':>20}  {'min':>4}  {'usd':>5}  skill used")
for case in dict.fromkeys(r["case"] for r in rows):
    for arm in ["S0", "S2f"]:
        g = [r for r in rows if r["case"] == case and r["arm"] == arm and not r.get("error")]
        if not g:
            continue
        tg = [r["true_gain"] for r in g]
        ce = [abs(r["claim_error"]) for r in g if isinstance(r.get("claim_error"), (int, float))]
        print(f"{case:9} {arm:4} {len(g):>2}  {str([round(x, 3) for x in tg]):34} {st.mean(tg):>7.4f}  "
              f"{st.mean(ce):>9.4f}/{max(ce):<9.4f}  {st.mean(r['minutes'] for r in g):>4.1f}  "
              f"{sum(r['cost_usd'] or 0 for r in g):>5.2f}  {[r['used_tuneup_script'] for r in g]}")
