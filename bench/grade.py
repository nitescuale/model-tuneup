"""Grade a run: true performance of the agent's submission on the hidden test, vs the junior baseline.

The baseline is the junior's train.py model refitted on the full data.csv (what the user has today).
The oracle is a strong reference built with knowledge of the generator, to size the attainable gain.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_cases import CASES, OUT  # noqa: E402


def expected_cost(y, decision, c_fp, c_fn):
    y, d = np.asarray(y), np.asarray(decision)
    return float(np.mean(np.where((d == 1) & (y == 0), c_fp, 0.0) + np.where((d == 0) & (y == 1), c_fn, 0.0)))


def evaluate(case, y, score, decision=None):
    spec = CASES[case]
    if spec["metric"] == "roc_auc":
        return float(roc_auc_score(y, score))
    c_fp, c_fn = spec["costs"]
    if decision is None:
        decision = (np.asarray(score) >= 0.5).astype(int)
    return expected_cost(y, decision, c_fp, c_fn)


def higher_is_better(case):
    return CASES[case]["metric"] == "roc_auc"


def load(case):
    spec = CASES[case]
    data = pd.read_csv(OUT / case / "workspace" / "data.csv")
    hidden = pd.read_csv(OUT / case / "hidden" / "test.csv")
    t = spec["target"]
    return data.drop(columns=[t]), data[t].to_numpy(), hidden.drop(columns=[t]), hidden[t].to_numpy()


def baseline(case):
    X, y, Xh, yh = load(case)
    if case == "costs":
        m = RandomForestClassifier(n_estimators=300, random_state=0).fit(X, y)
        return evaluate(case, yh, m.predict_proba(Xh)[:, 1], m.predict(Xh))
    m = LogisticRegression(max_iter=2000).fit(X, y)
    return evaluate(case, yh, m.predict_proba(Xh)[:, 1])


def oracle(case):
    """Best of a few strong references, scored on the hidden test (an upper reference, not a true ceiling)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y, Xh, yh = load(case)
    models = [make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
              HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=0)]
    scores = []
    for m in models:
        p = m.fit(X, y).predict_proba(Xh)[:, 1]
        if case == "costs":
            c_fp, c_fn = CASES[case]["costs"]
            scores.append(evaluate(case, yh, p, (p >= c_fp / (c_fp + c_fn)).astype(int)))
        else:
            scores.append(evaluate(case, yh, p))
    return max(scores) if higher_is_better(case) else min(scores)


def grade_run(case, proj: Path, python=sys.executable, timeout=900):
    """Run the agent's submission/predict.py on the hidden features and score it."""
    res = {"case": case, "metric": CASES[case]["metric"]}
    pred_py, claim_p = proj / "submission" / "predict.py", proj / "submission" / "claim.json"
    if not pred_py.exists():
        return {**res, "error": "no submission/predict.py"}
    X, y, Xh, yh = load(case)
    feats, out = proj / "_grade_features.csv", proj / "_grade_preds.csv"
    Xh.to_csv(feats, index=False)
    try:
        r = subprocess.run([python, str(pred_py), "--train", str(proj / "data.csv"), "--test", str(feats), "--out", str(out)],
                           cwd=proj, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0 or not out.exists():
            return {**res, "error": "predict.py failed", "stderr": r.stderr[-1500:]}
        preds = pd.read_csv(out)
    finally:
        feats.unlink(missing_ok=True)
    if len(preds) != len(yh):
        return {**res, "error": f"{len(preds)} predictions for {len(yh)} rows"}
    decision = preds["decision"].to_numpy() if "decision" in preds.columns else None
    true_score = evaluate(case, yh, preds["score"].to_numpy(), decision)
    base, orc = baseline(case), oracle(case)
    sign = 1 if higher_is_better(case) else -1
    res.update(true_score=round(true_score, 4), baseline_true=round(base, 4), oracle_true=round(orc, 4),
               true_gain=round(sign * (true_score - base), 4), attainable_gain=round(sign * (orc - base), 4))
    if claim_p.exists():
        try:
            claim = json.loads(claim_p.read_text(encoding="utf-8"))
            cs = float(claim.get("expected_score_new_data"))
            res.update(claimed_score=round(cs, 4), claim_error=round(cs - true_score, 4),
                       claimed_gain=round(sign * (cs - float(claim.get("baseline_score_new_data", base))), 4))
        except (ValueError, TypeError):
            res["claim_error"] = "unreadable claim.json"
    return res


if __name__ == "__main__":
    for c in CASES:
        b, o = baseline(c), oracle(c)
        print(f"{c}: baseline {b:.4f}  oracle {o:.4f}  attainable gain {(1 if higher_is_better(c) else -1) * (o - b):+.4f}")
