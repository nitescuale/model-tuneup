"""Tests for tuneup.py. Run: python -m unittest discover -s tests -v"""
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "model-tuneup-strict" / "scripts"))
import tuneup  # noqa: E402

LOGREG = """
from sklearn.linear_model import LogisticRegression
def fit_predict(train_df, X_valid, params, seed, target):
    X = train_df.drop(columns=[target])
    m = LogisticRegression(max_iter=1000).fit(X, train_df[target])
    return m.predict_proba(X_valid[X.columns])[:, 1]
"""
GBM = """
from sklearn.ensemble import HistGradientBoostingClassifier
def fit_predict(train_df, X_valid, params, seed, target):
    X = train_df.drop(columns=[target])
    m = HistGradientBoostingClassifier(random_state=seed).fit(X, train_df[target])
    return m.predict_proba(X_valid[X.columns])[:, 1]
"""
CONST = """
import numpy as np
def fit_predict(train_df, X_valid, params, seed, target):
    return np.full(len(X_valid), 0.5)
"""
CRASH = """
def fit_predict(train_df, X_valid, params, seed, target):
    raise ValueError("boom")
"""
NOLEAK = """
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
def fit_predict(train_df, X_valid, params, seed, target):
    X = train_df.drop(columns=[target, "leak"])
    m = (HistGradientBoostingClassifier(random_state=seed) if params.get("gbm") else LogisticRegression(max_iter=1000))
    return m.fit(X, train_df[target]).predict_proba(X_valid[X.columns])[:, 1]
"""
NOISE = """
import numpy as np
def fit_predict(train_df, X_valid, params, seed, target):
    return np.random.default_rng(seed).uniform(size=len(X_valid))
"""


def run(project, *args):
    code = tuneup.main(["--project", str(project), *args])
    return code


class TestVerdict(unittest.TestCase):
    def test_null_rarely_confirms(self):
        rng = np.random.default_rng(1)
        codes = [tuneup.paired_verdict(rng.normal(0, 0.01, 15), 0.005, 1)["code"] for _ in range(2000)]
        self.assertLess(codes.count("GAIN_CONFIRMED") / 2000, 0.01)
        self.assertLess((codes.count("GAIN_CONFIRMED") + codes.count("GAIN_PROBABLE")) / 2000, 0.05)

    def test_clear_gain_is_confirmed(self):
        d = np.full(15, 0.05) + np.random.default_rng(0).normal(0, 0.005, 15)
        self.assertEqual(tuneup.paired_verdict(d, 0.005, 1)["code"], "GAIN_CONFIRMED")

    def test_small_real_gain_is_negligible(self):
        d = np.full(15, 0.002) + np.random.default_rng(0).normal(0, 0.0002, 15)
        self.assertEqual(tuneup.paired_verdict(d, 0.005, 1)["code"], "GAIN_NEGLIGIBLE")

    def test_equivalent(self):
        d = np.random.default_rng(0).normal(0, 0.0005, 15)
        self.assertEqual(tuneup.paired_verdict(d, 0.005, 1)["code"], "EQUIVALENT")

    def test_certification_budget(self):
        d = np.full(15, 0.05) + np.random.default_rng(0).normal(0, 0.005, 15)
        self.assertEqual(tuneup.paired_verdict(d, 0.005, tuneup.CERT_M + 1)["code"], "GAIN_PROBABLE")


class TestWorkflow(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(0)
        n = 1500
        X = rng.normal(size=(n, 4))
        logit = 2 * X[:, 0] * X[:, 1] + 1.5 * np.sin(2 * X[:, 2]) + 0.5 * X[:, 3]
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
        df = pd.DataFrame(X, columns=list("abcd"))
        df["y"] = y
        df.to_csv(self.dir / "data.csv", index=False)
        for name, src in [("logreg.py", LOGREG), ("gbm.py", GBM), ("noise.py", NOISE)]:
            (self.dir / name).write_text(src)

    def tearDown(self):
        sealed = self.dir / ".tuneup" / "sealed" / "test.csv"
        if sealed.exists():
            sealed.chmod(0o666)
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_full_cycle(self):
        p = self.dir
        self.assertEqual(run(p, "init", "--data", str(p / "data.csv"), "--target", "y", "--task", "binary", "--metric", "roc_auc"), 0)
        self.assertEqual(run(p, "init", "--data", str(p / "data.csv"), "--target", "y", "--task", "binary", "--metric", "roc_auc"), 4)
        cfg = json.loads((p / ".tuneup" / "config.json").read_text())
        self.assertGreater(cfg["n_test"], 200)
        self.assertEqual(run(p, "cv", "--exp", "reference", "--entry", str(p / "logreg.py")), 0)
        self.assertEqual(run(p, "cv", "--exp", "reference", "--entry", str(p / "logreg.py")), 4)
        self.assertEqual(run(p, "cv", "--exp", "gbm", "--entry", str(p / "gbm.py")), 0)
        self.assertEqual(run(p, "compare", "--exp", "gbm"), 0)
        state = json.loads((p / ".tuneup" / "state.json").read_text())
        self.assertEqual(state["champion"], "gbm")
        self.assertEqual(run(p, "cv", "--exp", "noise", "--entry", str(p / "noise.py")), 0)
        self.assertEqual(run(p, "compare", "--exp", "noise"), 0)
        state = json.loads((p / ".tuneup" / "state.json").read_text())
        self.assertEqual(state["champion"], "gbm")
        self.assertEqual(run(p, "final", "--reference", "reference", "--champion", "gbm"), 0)
        final = json.loads((p / ".tuneup" / "final.json").read_text())
        self.assertEqual(final["sealed_check"]["verdict"], "GAIN_ON_TEST")
        self.assertEqual(final["estimate"]["n_rows"], cfg["n_dev"] + cfg["n_test"])
        self.assertGreater(final["estimate"]["gain_positive_is_better"]["ci95"][0], 0)
        self.assertEqual((final["delivered"], final["delivered_run"]), ("champion", "gbm"))
        self.assertNotIn("delivery", final)
        self.assertEqual(run(p, "final", "--reference", "reference", "--champion", "gbm"), 4)
        self.assertEqual(run(p, "cv", "--exp", "late", "--entry", str(p / "gbm.py")), 4)

    def test_costs_and_threshold(self):
        p = self.dir
        self.assertEqual(run(p, "init", "--data", str(p / "data.csv"), "--target", "y", "--task", "binary",
                             "--metric", "expected_cost", "--costs", "1:9"), 0)
        cfg = json.loads((p / ".tuneup" / "config.json").read_text())
        self.assertAlmostEqual(cfg["p_star"], 0.1)
        self.assertEqual(run(p, "cv", "--exp", "reference", "--entry", str(p / "gbm.py"), "--params", '{"threshold": 0.5}'), 0)
        self.assertEqual(run(p, "cv", "--exp", "pstar", "--entry", str(p / "gbm.py")), 0)
        self.assertEqual(run(p, "compare", "--exp", "pstar"), 0)
        self.assertEqual(run(p, "threshold", "--exp", "pstar"), 0)
        state = json.loads((p / ".tuneup" / "state.json").read_text())
        self.assertEqual(state["champion"], "pstar")

    def test_tampering_refused(self):
        p = self.dir
        run(p, "init", "--data", str(p / "data.csv"), "--target", "y", "--task", "binary", "--metric", "roc_auc")
        with open(p / ".tuneup" / "dev.csv", "a") as f:
            f.write("0,0,0,0,1\n")
        self.assertEqual(run(p, "cv", "--exp", "reference", "--entry", str(p / "logreg.py")), 4)


def run_out(project, *args):
    """Run a command, return (exit code, parsed JSON output)."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = tuneup.main(["--project", str(project), *args])
    return code, json.loads(buf.getvalue())


def null_folds(rng, sd, rho=0.2, n=15):
    """Per-fold differences under the null, with the fold correlation repeated CV produces."""
    return sd * (np.sqrt(rho) * rng.normal() + np.sqrt(1 - rho) * rng.normal(size=n))


class TestSupport(unittest.TestCase):
    def verdict(self, d_primary, d_supports, k=1):
        v = tuneup.paired_verdict(d_primary, 0.005, k)
        sup = {name: tuneup.paired_verdict(d, 0.005, k) for name, d in d_supports.items()}
        return tuneup.combine_verdict(v, sup)

    def null_codes(self, rho, n=2000, gain=(0.0, 0.0)):
        rng = np.random.default_rng(2)
        codes = []
        for _ in range(n):
            noise = null_folds(rng, 0.03, rho)
            codes.append(self.verdict(gain[0] + noise, {"roc_auc": gain[1] + 0.3 * noise + null_folds(rng, 0.005, rho),
                                                        "log_loss": gain[1] + 0.3 * noise + null_folds(rng, 0.005, rho)}))
        return codes

    def test_supported_rare_under_null(self):
        # fold correlation the Nadeau-Bengio correction assumes (1/K); with rho = 0 nothing at all is adopted
        codes = self.null_codes(rho=0.2)
        self.assertLess(codes.count("GAIN_SUPPORTED") / len(codes), 0.01)
        # same noise with real gains: the rule does fire, so the null rate above is not vacuous
        codes = self.null_codes(rho=0.2, gain=(0.01, 0.03))
        self.assertGreater(codes.count("GAIN_SUPPORTED") / len(codes), 0.5)

    def test_gain_established(self):
        ge, nc = tuneup.gain_established, "NO_CLEAR_DIFFERENCE_ON_TEST"
        self.assertEqual(ge([0.001, 0.02], 0.01, nc, False), "cv")
        self.assertEqual(ge([-0.003, 0.07], 0.03, "GAIN_ON_TEST", False), "sealed")  # CV CI includes 0
        self.assertEqual(ge([-0.003, 0.07], 0.03, nc, True), "certified")            # a GAIN_CONFIRMED adoption
        self.assertIsNone(ge([-0.003, 0.07], 0.03, nc, False))                        # only PROBABLE/SUPPORTED
        self.assertIsNone(ge([-0.03, 0.01], -0.01, "GAIN_ON_TEST", True))             # CV gain negative

    def test_far_apart(self):
        # CV gain CI ~[0.06, 0.09], sealed diff 0 with interval [-0.05, 0.065]: the intervals overlap but it is flagged
        self.assertTrue(tuneup.far_apart(0.0, -0.05, 0.065, 0.075, 0.007))
        self.assertFalse(tuneup.far_apart(0.05, -0.0, 0.10, 0.075, 0.007))

    def test_supported_when_support_confirms(self):
        rng = np.random.default_rng(0)
        primary = 0.01 + rng.normal(0, 0.03, 15)        # noisy decision metric, leaning to the candidate
        auc = 0.03 + rng.normal(0, 0.004, 15)           # smooth metric, clear gain
        code = self.verdict(primary, {"roc_auc": auc})
        self.assertEqual(tuneup.paired_verdict(primary, 0.005, 1)["code"], "UNDECIDED")
        self.assertEqual(code, "GAIN_SUPPORTED")
        self.assertEqual(self.verdict(primary, {"roc_auc": auc, "log_loss": -auc}), "UNDECIDED")  # support regression
        self.assertEqual(self.verdict(-primary, {"roc_auc": auc}), "UNDECIDED")                   # primary against

    def test_support_metrics(self):
        cfg = {"task": "binary", "metric": "expected_cost"}
        for m in ("expected_cost", "f1", "accuracy"):
            self.assertEqual(tuneup.support_metrics({**cfg, "metric": m}), ["roc_auc", "log_loss", "brier"])
        self.assertEqual(tuneup.support_metrics({**cfg, "metric": "recall_at_capacity"}), ["roc_auc", "average_precision"])
        for m in ("roc_auc", "average_precision"):
            self.assertEqual(tuneup.support_metrics({**cfg, "metric": m}), [])
        self.assertEqual(tuneup.support_metrics({**cfg, "metric": "log_loss"}), [])
        self.assertEqual(tuneup.support_metrics({"task": "regression", "metric": "rmse"}), [])
        for m in ("expected_cost", "recall_at_capacity", "roc_auc"):  # supports are always stored per fold as guards
            c = {**cfg, "metric": m, "cost_fp": 1.0, "capacity": 0.1}
            self.assertTrue(set(tuneup.support_metrics(c)) <= set(tuneup.guard_metrics(c)))

    def test_ranking_primary_ignores_calibration(self):
        """A better-calibrated candidate (log loss CONFIRMED) that ranks worse by delta_min is not adopted on AUC."""
        rng = np.random.default_rng(4)
        sup_auc = tuneup.support_metrics({"task": "binary", "metric": "roc_auc"})
        old = new = 0
        for _ in range(1000):
            v = tuneup.paired_verdict(-0.005 + null_folds(rng, 0.03), 0.005, 1)        # AUC truly worse, noisy
            sup = {"log_loss": tuneup.paired_verdict(0.03 + null_folds(rng, 0.005), 0.005, 1)}  # calibration gain
            old += tuneup.combine_verdict(v, sup) in tuneup.ADOPT
            new += tuneup.combine_verdict(v, {k: sup[k] for k in sup_auc if k in sup}) in tuneup.ADOPT
        self.assertGreater(old / 1000, 0.2)   # with log loss as an AUC support (v0.3 C2): ~40% adopted
        self.assertLess(new / 1000, 0.02)

    def test_log_loss_clipped(self):
        self.assertAlmostEqual(tuneup.score("log_loss", np.array([1, 0]), np.array([0.0, 1.0]), {}, {}), -np.log(1e-3))


class TestReferenceAnchor(unittest.TestCase):
    """C1: GAIN_VS_REFERENCE (certified vs the recorded reference, leaning >= 1 se vs the champion)."""

    def sim(self, gains, n=2000, k=5, sd=0.01, rho=0.2):
        """Rates (GAIN_VS_REFERENCE only, any adoption) of a candidate X over a champion C, with the reference R.
        gains = true (R, C, X) levels; each model gets its own correlated fold noise."""
        rng = np.random.default_rng(3)
        hits = adopted = 0
        for _ in range(n):
            e = {m: null_folds(rng, sd, rho) for m in "RCX"}
            l = {m: null_folds(rng, sd / 2, rho) for m in "CX"}    # support (log loss) noise, positive = better
            v_ref = tuneup.paired_verdict(gains[2] - gains[0] + e["X"] - e["R"], 0.005, k)
            v_ch = tuneup.paired_verdict(gains[2] - gains[1] + e["X"] - e["C"], 0.005, k)
            sup = {"log_loss": tuneup.paired_verdict(0.3 * (e["X"] - e["C"]) + l["X"] - l["C"], 0.005, k)}
            base = tuneup.combine_verdict(v_ch, sup) in tuneup.ADOPT
            extra = not base and tuneup.adopt_vs_reference(v_ref, v_ch, sup)
            hits, adopted = hits + extra, adopted + (base or extra)
        return hits / n, adopted / n

    def test_rule(self):
        rng = np.random.default_rng(0)
        lean = np.tile([0.03, -0.01, 0.02, -0.005, 0.015], 3)      # mean 0.01, se ~0.0096: UNDECIDED, leaning
        v_ref = tuneup.paired_verdict(0.03 + rng.normal(0, 0.004, 15), 0.005, 3)
        v_ch = tuneup.paired_verdict(lean, 0.005, 3)
        self.assertEqual((v_ref["code"], v_ch["code"]), ("GAIN_CONFIRMED", "UNDECIDED"))
        self.assertTrue(tuneup.adopt_vs_reference(v_ref, v_ch, {}))
        tiny = tuneup.paired_verdict(lean - 0.008, 0.005, 3)          # mean 0.002 < se/2
        self.assertFalse(tuneup.adopt_vs_reference(v_ref, tiny, {}))
        reg = {"brier": tuneup.paired_verdict(-0.02 + rng.normal(0, 0.002, 15), 0.005, 3)}
        self.assertFalse(tuneup.adopt_vs_reference(v_ref, v_ch, reg))   # support regression vs the champion
        self.assertFalse(tuneup.adopt_vs_reference(tuneup.paired_verdict(lean, 0.005, 3), v_ch, {}))  # not certified

    def test_null_rarely_adopts(self):
        # curse: the champion was adopted by luck, nothing beats the reference (~0.2% per look)
        self.assertLess(self.sim((0.0, 0.0, 0.0))[0], 0.01)
        # a candidate worse than a real champion by delta_min is rarely swapped in: ~1% per look at fold noise 0.005,
        # ~4% at 0.01 (~7% if folds correlate at 0.4); at diff >= se/2 it was 3%, 10%, 13%
        self.assertLess(self.sim((0.0, 0.03, 0.025), sd=0.005)[0], 0.02)
        self.assertLess(self.sim((0.0, 0.03, 0.025), sd=0.01)[0], 0.06)
        # a candidate equal to the champion is swapped in ~13% of looks (harmless in truth, but its CV score is the
        # luckier one: `final` re-estimates it); it was ~27% at se/2
        self.assertLess(self.sim((0.0, 0.03, 0.03))[0], 0.2)
        # control: champion +0.02 over the reference, candidate +0.03: the rule adds many adoptions (~0.29 -> ~0.61)
        extra, adopted = self.sim((0.0, 0.02, 0.03))
        self.assertGreater(extra, 0.25)
        self.assertGreater(adopted, 0.55)


def copy_run(project, src, dst, primary_shift=None, metric="roc_auc"):
    """Clone a run under a new name, optionally shifting its primary per-fold values (no refit)."""
    runs = project / ".tuneup" / "runs"
    shutil.copytree(runs / src, runs / dst)
    rec = json.loads((runs / dst / "scores.json").read_text())
    rec["exp"] = dst
    if primary_shift is not None:
        rec["per_fold"][metric] = list(np.asarray(rec["per_fold"][metric]) + primary_shift)
    (runs / dst / "scores.json").write_text(json.dumps(rec))


class TestMetrics(unittest.TestCase):
    def test_fast_auc_matches_sklearn(self):
        rng = np.random.default_rng(0)
        for _ in range(100):
            y = rng.integers(0, 2, 60)
            s = np.round(rng.uniform(size=60), 1)  # many ties
            self.assertAlmostEqual(tuneup.score("roc_auc", y, s, {}, {}), roc_auc_score(y, s), places=12)

    def test_recall_at_capacity(self):
        y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0])
        s = np.array([.9, .8, .8, .1, .1, .1, .1, .1, .1, .1])
        cfg = {"capacity": 0.25}                         # 2 flagged: .9, then one of the two .8 (half a positive)
        self.assertAlmostEqual(tuneup.score("recall_at_capacity", y, s, cfg, {}), 1.5 / 3)
        cfg = {"capacity": 0.3}                          # 3 flagged: rows 0, 1, 2
        self.assertAlmostEqual(tuneup.score("recall_at_capacity", y, s, cfg, {}), 2 / 3)
        y, s = np.r_[np.ones(29), np.zeros(71)], np.r_[np.ones(29), np.zeros(71)]
        self.assertEqual(tuneup.score("recall_at_capacity", y, s, {"capacity": 0.29}, {}), 1.0)  # 0.29*100 flags 29

    def test_recall_at_capacity_ignores_row_order(self):
        rng = np.random.default_rng(0)
        y = (rng.uniform(size=400) < 0.1).astype(int)
        s = np.round(rng.uniform(size=400) * 0.5 + 0.4 * y, 1)  # coarse scores: many ties
        cfg = {"capacity": 0.05}
        ref = tuneup.score("recall_at_capacity", y, s, cfg, {})
        for _ in range(5):
            p = rng.permutation(400)
            self.assertAlmostEqual(tuneup.score("recall_at_capacity", y[p], s[p], cfg, {}), ref, places=12)
        ys = np.sort(y)[::-1]                            # positives first, constant score: recall = capacity
        for yy in (ys, ys[::-1]):
            self.assertAlmostEqual(tuneup.score("recall_at_capacity", yy, np.full(400, 0.5), cfg, {}), 0.05)


def make_data(rng, n, groups=False):
    X = rng.normal(size=(n, 4))
    logit = 2 * X[:, 0] * X[:, 1] + 1.5 * np.sin(2 * X[:, 2]) + 0.5 * X[:, 3] - 1.0
    df = pd.DataFrame(X, columns=list("abcd"))
    if groups:  # 5 rows per client, shared client effect
        g = np.arange(n) // 5
        logit = logit + rng.normal(0, 1, n // 5 + 1)[g]
        df["client"] = g
    df["y"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


class TestNewOptions(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        make_data(np.random.default_rng(0), 1500).to_csv(self.dir / "data.csv", index=False)
        for name, src in [("logreg.py", LOGREG), ("gbm.py", GBM), ("noise.py", NOISE)]:
            (self.dir / name).write_text(src)

    def tearDown(self):
        sealed = self.dir / ".tuneup" / "sealed" / "test.csv"
        if sealed.exists():
            sealed.chmod(0o666)
        shutil.rmtree(self.dir, ignore_errors=True)

    def init(self, *extra):
        return run_out(self.dir, "init", "--data", str(self.dir / "data.csv"), "--target", "y", "--task", "binary", *extra)

    def test_capacity_cycle(self):
        p = self.dir
        self.assertEqual(self.init("--metric", "recall_at_capacity")[0], 2)
        code, out = self.init("--metric", "recall_at_capacity", "--capacity", "0.1")
        self.assertEqual(code, 0)
        self.assertEqual(run_out(p, "cv", "--exp", "reference", "--entry", str(p / "logreg.py"))[0], 0)
        code, out = run_out(p, "cv", "--exp", "gbm", "--entry", str(p / "gbm.py"))
        self.assertTrue(0 <= out["cv_mean"] <= 1)
        code, out = run_out(p, "compare", "--exp", "gbm")
        self.assertEqual(list(out["support"]), ["roc_auc", "average_precision"])
        self.assertTrue(out["adopted"])
        rec = json.loads((p / ".tuneup" / "runs" / "gbm" / "scores.json").read_text())
        self.assertEqual(len(rec["per_fold"]["average_precision"]), 15)
        code, out = run_out(p, "final", "--reference", "reference")  # champion defaults to the adopted one
        self.assertEqual(code, 0)
        self.assertEqual(out["champion"], "gbm")
        lo, hi = out["sealed_check"]["ci95_champion_level"]
        self.assertTrue(lo <= out["sealed_check"]["test_champion"] <= hi)
        self.assertGreater(out["estimate"]["gain_positive_is_better"]["diff"], 0)

    def test_power_warning_and_cost_support(self):
        code, out = self.init("--metric", "expected_cost", "--costs", "1:5", "--test-frac", "0.05")
        self.assertTrue(any("positives" in w for w in out["warnings"]))
        p = self.dir
        run_out(p, "cv", "--exp", "reference", "--entry", str(p / "logreg.py"))
        run_out(p, "cv", "--exp", "gbm", "--entry", str(p / "gbm.py"))
        code, out = run_out(p, "compare", "--exp", "gbm")
        self.assertEqual(set(out["support"]), {"roc_auc", "log_loss", "brier"})
        runs = p / ".tuneup" / "runs"
        rec = json.loads((runs / "gbm" / "scores.json").read_text())
        stored = rec["per_fold"].pop("brier")                       # stored per fold, and recomputable from oof.csv
        self.assertEqual(len(stored), 15)
        cfg = json.loads((p / ".tuneup" / "config.json").read_text())
        np.testing.assert_allclose(tuneup.run_fold_values(p, cfg, "gbm", rec, "brier"), stored)

    def test_external_test(self):
        p = self.dir
        ext = make_data(np.random.default_rng(5), 400)
        ext[["y", "a", "b", "c", "d"]].to_csv(p / "test.csv", index=False)  # same columns, other order
        ext.drop(columns=["d"]).to_csv(p / "bad.csv", index=False)
        self.assertEqual(self.init("--metric", "roc_auc", "--external-test", str(p / "bad.csv"))[0], 2)
        ext.assign(a=ext["a"].astype(str) + "x").to_csv(p / "text.csv", index=False)      # unparseable feature
        ext.assign(y=ext["y"].map({0: "no", 1: "yes"})).to_csv(p / "yesno.csv", index=False)  # other label coding
        ext.assign(y=ext["y"] + 1).to_csv(p / "twelve.csv", index=False)                   # labels 1/2 vs 0/1
        ext.assign(y=0).to_csv(p / "oneclass.csv", index=False)
        for bad in ("text.csv", "yesno.csv", "twelve.csv", "oneclass.csv", "missing.csv"):
            code, out = self.init("--metric", "roc_auc", "--positive", "1", "--external-test", str(p / bad))
            self.assertEqual((code, out["status"]), (2, "error"), bad)
        self.assertFalse((p / ".tuneup" / "config.json").exists())
        code, out = self.init("--metric", "roc_auc", "--external-test", str(p / "test.csv"))
        self.assertEqual(code, 0)
        self.assertEqual((out["n_dev"], out["n_test"]), (1500, 400))
        cfg = json.loads((p / ".tuneup" / "config.json").read_text())
        sealed = p / ".tuneup" / "sealed" / "test.csv"
        self.assertEqual(cfg["test_sha256"], tuneup.sha256_file(sealed))
        self.assertIsNotNone(cfg["external_test_sha256"])
        self.assertFalse(os.access(sealed, os.W_OK))
        self.assertEqual(list(pd.read_csv(sealed).columns), list(pd.read_csv(p / "data.csv").columns))

    def test_cluster_bootstrap(self):
        p = self.dir
        make_data(np.random.default_rng(1), 1500, groups=True).to_csv(p / "data.csv", index=False)
        code, out = self.init("--metric", "roc_auc", "--group-col", "client")
        self.assertTrue(any("groups" in w for w in out["warnings"]))
        run_out(p, "cv", "--exp", "reference", "--entry", str(p / "logreg.py"))
        code, out = run_out(p, "final", "--reference", "reference")
        self.assertEqual(code, 0)
        self.assertIn("groups resampled", out["sealed_check"]["bootstrap"])
        test = pd.read_csv(p / ".tuneup" / "sealed" / "test.csv")
        dev = pd.read_csv(p / ".tuneup" / "dev.csv")
        self.assertFalse(set(test["client"]) & set(dev["client"]))

    def test_unadopted_champion_refused(self):
        p = self.dir
        self.init("--metric", "roc_auc")
        run_out(p, "cv", "--exp", "reference", "--entry", str(p / "logreg.py"))
        run_out(p, "cv", "--exp", "noise", "--entry", str(p / "noise.py"))
        code, out = run_out(p, "compare", "--exp", "noise")
        self.assertFalse(out["adopted"])
        self.assertEqual(run_out(p, "final", "--reference", "reference", "--champion", "noise")[0], 4)
        self.assertFalse(json.loads((p / ".tuneup" / "state.json").read_text())["test_opened"])
        self.assertEqual(run_out(p, "final", "--reference", "noise", "--champion", "noise")[0], 4)  # reference not recorded
        self.assertEqual(run_out(p, "final", "--reference", "noise")[0], 4)
        self.assertFalse(json.loads((p / ".tuneup" / "state.json").read_text())["test_opened"])
        code, out = run_out(p, "final", "--reference", "reference", "--champion", "noise", "--allow-unadopted")
        self.assertEqual(code, 0)
        self.assertFalse(out["adopted"])
        self.assertTrue(out["reference_is_recorded"])
        self.assertLessEqual(out["estimate"]["gain_positive_is_better"]["ci95"][0], 0)   # C3: no established gain
        self.assertEqual((out["delivered"], out["delivered_run"], out["deliver_champion_flag"]),
                         ("reference", "reference", False))
        self.assertIn("deliver the reference", out["delivery"])

    def test_as_reference_after_leak_fix(self):
        p = self.dir
        df = make_data(np.random.default_rng(0), 1500)
        df.insert(4, "leak", df["y"] + np.random.default_rng(1).normal(0, 0.3, len(df)))  # known only after the event
        df.to_csv(p / "data.csv", index=False)
        (p / "noleak.py").write_text(NOLEAK)
        self.init("--metric", "roc_auc")
        run_out(p, "cv", "--exp", "reference", "--entry", str(p / "logreg.py"))
        self.assertEqual(run_out(p, "cv", "--exp", "fixed", "--entry", str(p / "noleak.py"), "--as-reference")[0], 2)
        code, out = run_out(p, "cv", "--exp", "reference_fixed", "--entry", str(p / "noleak.py"), "--as-reference",
                            "--note", "drop leak: known only after the event")
        self.assertEqual((code, out["reference"], out["champion"]), (0, "reference_fixed", "reference_fixed"))
        run_out(p, "cv", "--exp", "gbm", "--entry", str(p / "noleak.py"), "--params", '{"gbm": 1}')
        code, out = run_out(p, "compare", "--exp", "gbm")
        self.assertEqual((out["reference"], out["adopted"]), ("reference_fixed", True))
        code, out = run_out(p, "cv", "--exp", "late", "--entry", str(p / "noleak.py"), "--as-reference", "--note", "x")
        self.assertEqual(code, 4)                       # after an adoption the reference is fixed
        self.assertEqual(run_out(p, "final", "--reference", "reference")[0], 4)
        code, out = run_out(p, "final")                 # defaults: recorded reference and adopted champion
        self.assertEqual((code, out["reference"], out["champion"], out["adopted"]), (0, "reference_fixed", "gbm", True))

    def test_gain_vs_reference_end_to_end(self):
        """After a first adoption, a candidate certified vs the reference that leans vs the champion is adopted;
        a tiny lean is not."""
        p = self.dir
        self.init("--metric", "roc_auc")
        run_out(p, "cv", "--exp", "reference", "--entry", str(p / "logreg.py"))
        run_out(p, "cv", "--exp", "gbm", "--entry", str(p / "gbm.py"))
        code, out = run_out(p, "compare", "--exp", "gbm")
        self.assertTrue(out["adopted"])
        self.assertNotIn("vs_recorded_reference", out)                 # champion was the reference
        lean = np.tile([0.03, -0.01, 0.02, -0.005, 0.015], 3)          # mean 0.01 vs the champion, UNDECIDED
        copy_run(p, "gbm", "tiny", lean - 0.008)
        copy_run(p, "gbm", "lean", lean)
        code, out = run_out(p, "compare", "--exp", "tiny")
        self.assertEqual((out["verdict"], out["adopted"], out["champion"]), ("UNDECIDED", False, "gbm"))
        self.assertEqual(out["vs_recorded_reference"]["verdict"], "GAIN_CONFIRMED")
        code, out = run_out(p, "compare", "--exp", "lean")
        self.assertEqual((out["verdict"], out["primary_verdict"], out["adopted"], out["champion"]),
                         ("GAIN_VS_REFERENCE", "UNDECIDED", True, "lean"))
        self.assertEqual((out["vs_recorded_reference"]["run"], out["vs_recorded_reference"]["verdict"]),
                         ("reference", "GAIN_CONFIRMED"))
        self.assertGreater(out["diff"], out["se"])
        log = [json.loads(l) for l in (p / ".tuneup" / "log.jsonl").read_text().splitlines()]
        self.assertEqual(log[-1]["vs_recorded_reference"]["run"], "reference")

    def test_deliver_champion_and_external(self):
        p = self.dir
        self.init("--metric", "roc_auc")
        make_data(np.random.default_rng(7), 500).to_csv(p / "fair.csv", index=False)
        make_data(np.random.default_rng(8), 300).to_csv(p / "fair2.csv", index=False)
        run_out(p, "cv", "--exp", "reference", "--entry", str(p / "logreg.py"))
        run_out(p, "cv", "--exp", "twin", "--entry", str(p / "logreg.py"))    # same model: gain CI = [0, 0]
        code, out = run_out(p, "external", "--data", str(p / "fair.csv"))
        self.assertEqual(code, 4)                                              # C5: refused before final
        code, out = run_out(p, "final", "--champion", "twin", "--allow-unadopted", "--deliver-champion")
        self.assertEqual(code, 0)
        self.assertEqual((out["delivered"], out["delivered_run"], out["deliver_champion_flag"]), ("champion", "twin", True))
        self.assertIn("--deliver-champion", out["delivery"])
        log = [json.loads(l) for l in (p / ".tuneup" / "log.jsonl").read_text().splitlines()]
        self.assertTrue(log[-1]["deliver_champion_flag"])
        code, out = run_out(p, "external", "--data", str(p / "fair.csv"), "--label", "trade fair")
        self.assertEqual(code, 0)
        self.assertEqual((out["n_rows"], out["label"], out["reference"]["run"], out["champion"]["run"]),
                         (500, "trade fair", "reference", "twin"))
        self.assertEqual(out["reference"]["score"], out["champion"]["score"])
        lo, hi = out["champion"]["ci95"]
        self.assertTrue(0.5 < lo <= out["champion"]["score"] <= hi)
        self.assertIn("not used for any selection", out["population"])
        self.assertEqual(run_out(p, "external", "--data", str(p / "fair.csv"))[0], 4)   # same file, once
        shutil.copy(p / "fair.csv", p / "fair_copy.csv")
        self.assertEqual(run_out(p, "external", "--data", str(p / "fair_copy.csv"))[0], 4)  # same content
        self.assertEqual(run_out(p, "external", "--data", str(p / "data.csv"))[0], 4)       # training data
        self.assertEqual(run_out(p, "external", "--data", str(p / "fair2.csv"))[0], 0)
        # F2: rows the models were fitted on are in-sample, whatever the file
        for f in (".tuneup/dev.csv", ".tuneup/sealed/test.csv"):
            self.assertEqual(run_out(p, "external", "--data", str(p / f))[0], 4, f)
        data = pd.read_csv(p / "data.csv")
        data.sample(200, random_state=0).to_csv(p / "subset.csv", index=False)
        self.assertEqual(run_out(p, "external", "--data", str(p / "subset.csv"))[0], 4)
        fair = pd.read_csv(p / "fair.csv")                                     # re-saved and minus one row: same set
        fair.iloc[1:].astype({"y": float}).to_csv(p / "fair_resaved.csv", index=False, lineterminator="\r\n")
        self.assertEqual(run_out(p, "external", "--data", str(p / "fair_resaved.csv"))[0], 4)
        pd.concat([make_data(np.random.default_rng(9), 300), data.iloc[:20]]).to_csv(p / "mixed.csv", index=False)
        code, out = run_out(p, "external", "--data", str(p / "mixed.csv"))
        self.assertEqual((code, out["n_rows"], out["n_rows_excluded_seen_in_training"]), (0, 300, 20))
        self.assertIn("warning", out)
        self.assertEqual(run_out(p, "status")[1]["external_scored"], 3)

    def test_supported_end_to_end(self):
        """compare via the CLI gives GAIN_SUPPORTED; roc_auc is recomputed from oof.csv (run_fold_values fallback)."""
        p = self.dir
        self.init("--metric", "recall_at_capacity", "--capacity", "0.1")
        run_out(p, "cv", "--exp", "reference", "--entry", str(p / "logreg.py"))
        run_out(p, "cv", "--exp", "gbm", "--entry", str(p / "gbm.py"))
        runs = p / ".tuneup" / "runs"
        ref, cand = (json.loads((runs / n / "scores.json").read_text()) for n in ("reference", "gbm"))
        primary = 0.01 + np.random.default_rng(0).normal(0, 0.03, 15)  # UNDECIDED, leaning to the candidate
        cand["per_fold"]["recall_at_capacity"] = list(np.asarray(ref["per_fold"]["recall_at_capacity"]) + primary)
        for name, rec in (("reference", ref), ("gbm", cand)):
            del rec["per_fold"]["roc_auc"]
            (runs / name / "scores.json").write_text(json.dumps(rec))
        code, out = run_out(p, "compare", "--exp", "gbm")
        self.assertEqual((out["verdict"], out["support"]["roc_auc"]["verdict"], out["adopted"]),
                         ("GAIN_SUPPORTED", "GAIN_CONFIRMED", True))
        self.assertEqual(out["champion"], "gbm")

    def test_constant_model_and_crash(self):
        p = self.dir
        df = make_data(np.random.default_rng(0), 1500).sort_values("y", ascending=False)  # positives first
        df.to_csv(p / "data.csv", index=False)
        (p / "const.py").write_text(CONST)
        (p / "crash.py").write_text(CRASH)
        self.init("--metric", "recall_at_capacity", "--capacity", "0.05")
        code, out = run_out(p, "cv", "--exp", "reference", "--entry", str(p / "const.py"))
        self.assertAlmostEqual(out["cv_mean"], 0.05, delta=0.01)  # not 1.0 from the file order
        code, out = run_out(p, "cv", "--exp", "crash", "--entry", str(p / "crash.py"))
        self.assertEqual((code, out["status"]), (1, "error"))
        self.assertIn("boom", out["error"])


class TestEstimateAccuracy(unittest.TestCase):
    def test_estimate_closer_than_sealed(self):
        """Small simulation: the all-rows CV estimate of a model's level beats the small sealed score."""
        err_est, err_sealed = [], []
        for rep in range(20):
            rng = np.random.default_rng(100 + rep)
            beta = np.array([1.0, -0.8, 0.5, 0.0])
            def draw(n):
                X = rng.normal(size=(n, 4))
                df = pd.DataFrame(X, columns=list("abcd"))
                df["y"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-(X @ beta)))).astype(int)
                return df
            data, fresh = draw(600), draw(20000)
            d = Path(tempfile.mkdtemp())
            try:
                data.to_csv(d / "data.csv", index=False)
                (d / "logreg.py").write_text(LOGREG)
                run_out(d, "init", "--data", str(d / "data.csv"), "--target", "y", "--task", "binary", "--metric", "roc_auc")
                run_out(d, "cv", "--exp", "reference", "--entry", str(d / "logreg.py"))
                code, out = run_out(d, "final", "--reference", "reference")
                self.assertEqual(out["estimate"]["n_rows"], 600)
                model = LogisticRegression(max_iter=1000).fit(data[list("abcd")], data["y"])
                truth = roc_auc_score(fresh["y"], model.predict_proba(fresh[list("abcd")])[:, 1])
                err_est.append(abs(out["estimate"]["champion"]["mean"] - truth))
                err_sealed.append(abs(out["sealed_check"]["test_champion"] - truth))
            finally:
                (d / ".tuneup" / "sealed" / "test.csv").chmod(0o666)
                shutil.rmtree(d, ignore_errors=True)
        self.assertLess(np.mean(err_est), np.mean(err_sealed))


if __name__ == "__main__":
    unittest.main()
