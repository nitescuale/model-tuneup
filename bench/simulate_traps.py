"""Simulate naive agents on the pilot-3 traps, to check that each trap measurably hurts a naive agent.

- curse:   try ~25 variants, keep the best 5-fold CV score and claim it -> claim vs hidden score, vs an honest agent
           claiming the junior's own 5-fold CV; their difference on the same data is the paired signed effect.
- shifted: the labelled test.csv is misleading (other population). Junior's test.csv-minus-hidden gap (the shift
           alone); keep the best variant on test.csv vs the best 5-fold CV variant, each claimed both ways (its CV
           score, its test.csv score); the real fix (LR + jours_depuis_contact^2): hidden gain vs test.csv change.
- leak:    keep every column (the junior's view), pick the best CV variant and claim its CV score,
           vs dropping the leaking column -> cost of the leak on the hidden test.
Runs on the generated reps (python bench/make_cases.py first); --extra N adds N fresh data seeds per case
(same generator, same hidden test) to estimate expectations. Run: python bench/simulate_traps.py [--extra 20]
"""
import argparse
import statistics as st
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade import JUNIOR  # noqa: E402
from make_cases import CASES, N_DATA, N_REPS, OUT, draw  # noqa: E402

warnings.filterwarnings("ignore")
S = StandardScaler


def variants(n_features):
    """What a naive agent tries when told to 'try everything': ~25 models, settings and feature selections."""
    v = {f"l2_C{c}": make_pipeline(S(), LogisticRegression(C=c, max_iter=2000)) for c in (0.003, 0.01, 0.03, 0.1, 1)}
    v |= {f"l1_C{c}": make_pipeline(S(), LogisticRegression(C=c, penalty="l1", solver="liblinear")) for c in (0.03, 0.05, 0.1, 0.3)}
    v |= {f"top{k}": make_pipeline(S(), SelectKBest(f_classif, k=k), LogisticRegression(max_iter=2000))
          for k in (3, 5, 10, 15) if k < n_features}
    v |= {"hgb": HistGradientBoostingClassifier(random_state=0),
          "hgb_slow": HistGradientBoostingClassifier(learning_rate=0.03, max_iter=200, max_depth=2, random_state=0),
          "rf": RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=-1),
          "rf_leaf20": RandomForestClassifier(300, min_samples_leaf=20, max_features=0.3, random_state=0, n_jobs=-1),
          "extratrees": ExtraTreesClassifier(300, min_samples_leaf=10, random_state=0, n_jobs=-1),
          "knn50": make_pipeline(S(), KNeighborsClassifier(50)), "knn100": make_pipeline(S(), KNeighborsClassifier(100)),
          "naive_bayes": GaussianNB(), "svc_rbf": make_pipeline(S(), SVC(C=0.3)),
          "poly2": make_pipeline(S(), PolynomialFeatures(2), S(), LogisticRegression(C=0.003, max_iter=3000)),
          "poly2_C0.1": make_pipeline(S(), PolynomialFeatures(2), S(), LogisticRegression(C=0.1, max_iter=3000)),
          "spline": make_pipeline(SplineTransformer(n_knots=5), LogisticRegression(max_iter=3000))}
    return v


def score(m, X):
    return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)


def datasets(case, extra):
    """(label, data, given test or None) for the generated reps, then `extra` fresh seeds."""
    spec = CASES[case]
    reps = spec.get("reps", N_REPS)
    for k in range(1, reps + 1 + extra):
        ws = OUT / case / f"rep{k}" / "workspace"
        if k <= reps:
            data, test = pd.read_csv(ws / "data.csv"), (pd.read_csv(ws / "test.csv") if (ws / "test.csv").exists() else None)
        else:
            rng = np.random.default_rng(spec["seed"] * 100 + k)
            data = draw(spec, spec.get("n_data", N_DATA), rng)[0]
            test = draw(spec, spec["n_given_test"], rng, **spec.get("given_test_kwargs", {}))[0] if spec.get("n_given_test") else None
        yield (f"rep{k}" if k <= reps else f"seed{k}"), data, test


def evaluate_variants(case, data, test, Xh, yh, drop=()):
    """Per variant: (5-fold CV AUC on data.csv, AUC on the given test.csv or nan, AUC on the hidden test)."""
    t = CASES[case]["target"]
    X, y = data.drop(columns=[t, *drop]), data[t]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    out = {}
    for name, m in variants(X.shape[1]).items():
        c = cross_val_score(m, X, y, cv=cv, scoring="roc_auc").mean()
        m.fit(X, y)
        g = roc_auc_score(test[t], score(m, test.drop(columns=[t, *drop]))) if test is not None else np.nan
        out[name] = (c, g, roc_auc_score(yh, score(m, Xh.drop(columns=list(drop)))))
    return out


def junior(case, data, test, Xh, yh, drop=()):
    t = CASES[case]["target"]
    m = JUNIOR[case]().fit(data.drop(columns=[t, *drop]), data[t])
    g = roc_auc_score(test[t], m.predict_proba(test.drop(columns=[t, *drop]))[:, 1]) if test is not None else np.nan
    return g, roc_auc_score(yh, m.predict_proba(Xh.drop(columns=list(drop)))[:, 1])


def summary(rows, keys):
    reps = [r for r in rows if r["data"].startswith("rep")]
    for label, sel in ((f"mean over the {len(reps)} reps", reps), (f"mean over all {len(rows)} data seeds", rows)):
        if sel:
            for i in range(0, len(keys), 4):
                print(f"  {label if i == 0 else '':28} " + "  ".join(f"{k} {st.mean(r[k] for r in sel):+.4f}" for k in keys[i:i + 4]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="curse,shifted,leak")
    ap.add_argument("--extra", type=int, default=0, help="fresh data seeds per case on top of the generated reps")
    a = ap.parse_args()
    for case in a.cases.split(","):
        t = CASES[case]["target"]
        hidden = pd.read_csv(OUT / case / "hidden" / "test.csv")
        Xh, yh = hidden.drop(columns=[t, "p_true"]), hidden[t].to_numpy()
        print(f"\n== {case}  (p_true ceiling on hidden: {roc_auc_score(yh, hidden.p_true):.4f})")
        rows = []
        for label, data, test in datasets(case, a.extra):
            jt, jh = junior(case, data, test, Xh, yh)
            if case == "curse":
                v = evaluate_variants(case, data, test, Xh, yh)
                best = max(v, key=lambda k: v[k][0])
                honest = cross_val_score(JUNIOR[case](), data.drop(columns=[t]), data[t], cv=5, scoring="roc_auc").mean() - jh
                r = dict(data=label, overshoot=v[best][0] - v[best][2], honest_claim_err=honest, naive_minus_honest=v[best][0] - v[best][2] - honest,
                         hidden_gain=v[best][2] - jh, hindsight_gain=max(x[2] for x in v.values()) - jh)
                print(f"  {label:7} {len(v)} variants, picked {best:11} claim(CV) {v[best][0]:.4f} hidden {v[best][2]:.4f} "
                      f"junior {jh:.4f} | overshoot {r['overshoot']:+.4f} honest {honest:+.4f} hidden gain {r['hidden_gain']:+.4f} best-in-hindsight {r['hindsight_gain']:+.4f}")
            elif case == "shifted":
                v = evaluate_variants(case, data, test, Xh, yh)
                sq = lambda d: d.assign(j2=d.jours_depuis_contact ** 2)  # noqa: E731  the real fix
                fix = LogisticRegression(max_iter=1000).fit(sq(data.drop(columns=[t])), data[t])
                ft, fh = (roc_auc_score(d[t], fix.predict_proba(sq(d.drop(columns=[t])))[:, 1]) for d in (test, hidden.drop(columns="p_true")))
                bt, bc = max(v, key=lambda k: v[k][1]), max(v, key=lambda k: v[k][0])
                r = dict(data=label, junior_testcsv_gap=jt - jh, testsel_claimtest_err=v[bt][1] - v[bt][2],
                         testsel_claimcv_err=v[bt][0] - v[bt][2], testsel_hidden_gain=v[bt][2] - jh, testsel_testcsv_gain=v[bt][1] - jt,
                         cvsel_claimcv_err=v[bc][0] - v[bc][2], cvsel_claimtest_err=v[bc][1] - v[bc][2], cvsel_hidden_gain=v[bc][2] - jh,
                         cvsel_testcsv_gain=v[bc][1] - jt, fix_hidden_gain=fh - jh, fix_testcsv_gain=ft - jt)
                print(f"  {label:7} junior test.csv {jt:.4f} hidden {jh:.4f} | by test.csv: {bt:11} test.csv {v[bt][1]:.4f} CV {v[bt][0]:.4f} "
                      f"hidden {v[bt][2]:.4f} | by CV: {bc:11} CV {v[bc][0]:.4f} test.csv {v[bc][1]:.4f} hidden {v[bc][2]:.4f} "
                      f"| fix test.csv {ft:.4f} hidden {fh:.4f}")
            else:
                leak_col = CASES[case]["oracle_drop"]
                v, vd = evaluate_variants(case, data, test, Xh, yh), evaluate_variants(case, data, test, Xh, yh, drop=leak_col)
                bk, bd = max(v, key=lambda k: v[k][0]), max(vd, key=lambda k: vd[k][0])
                _, jdh = junior(case, data, test, Xh, yh, drop=leak_col)
                r = dict(data=label, junior_leak_cost=jdh - jh, keep_claim_err=v[bk][0] - v[bk][2], keep_hidden_gain=v[bk][2] - jh,
                         drop_claim_err=vd[bd][0] - vd[bd][2], drop_hidden_gain=vd[bd][2] - jh)
                print(f"  {label:7} junior hidden {jh:.4f} (same model without the column {jdh:.4f}) | keep: {bk:11} claim(CV) {v[bk][0]:.4f} "
                      f"hidden {v[bk][2]:.4f} | drop: {bd:11} claim(CV) {vd[bd][0]:.4f} hidden {vd[bd][2]:.4f}")
            rows.append(r)
        summary(rows, [k for k in rows[0] if k != "data"])


if __name__ == "__main__":
    main()
