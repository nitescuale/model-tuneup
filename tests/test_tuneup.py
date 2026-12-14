"""Tests for tuneup.py. Run: python -m unittest discover -s tests -v"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "model-tuneup" / "scripts"))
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
        self.assertEqual(final["verdict"], "GAIN_ON_TEST")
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


if __name__ == "__main__":
    unittest.main()
