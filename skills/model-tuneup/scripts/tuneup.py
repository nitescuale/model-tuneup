#!/usr/bin/env python3
"""model-tuneup: honest measurement for improving an already-trained model.

One script, five commands. Every number the agent reports must come from here.

  init     freeze the objective, seal a test set, freeze the CV folds
  cv       run an entry file (fit_predict) on the frozen folds, log the scores
  compare  paired verdict between two runs (corrected for CV overlap)
  threshold  cost-based decision threshold from a run's out-of-fold predictions
  final    open the sealed test ONCE: reference vs champion, paired bootstrap CI
  status   list runs, comparisons made, test state

Requires numpy, pandas, scipy, scikit-learn. No network, no pickle loading.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import stat
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from scipy import stats as sps
    from sklearn import metrics as skm
    from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
except ImportError as exc:  # pragma: no cover
    print(json.dumps({"status": "error", "error": f"missing dependency: {exc.name}",
                      "fix": "install numpy pandas scipy scikit-learn in the project environment"}))
    sys.exit(3)

WORKDIR = ".tuneup"
REPEATS, FOLDS = 3, 5           # repeated 5-fold CV, 3 repeats (G4 §5.3: PETIT regime)
CERT_M, CERT_ALPHA = 20, 0.10   # certification budget: alpha 0.10 shared by 20 looks (G4 §6.1)
BOOT = 2000

HIGHER_IS_BETTER = {"roc_auc": True, "average_precision": True, "accuracy": True, "f1": True,
                    "log_loss": False, "brier": False, "expected_cost": False,
                    "rmse": False, "mae": False, "r2": True}
BOUNDED = {"roc_auc", "average_precision", "accuracy", "f1"}
BINARY_METRICS = {"roc_auc", "average_precision", "accuracy", "f1", "log_loss", "brier", "expected_cost"}
REGRESSION_METRICS = {"rmse", "mae", "r2"}


# ----------------------------------------------------------------------------- utils
class Refusal(Exception):
    """A protocol rule forbids the action (exit code 4)."""


class BadInput(Exception):
    """The arguments are wrong (exit code 2)."""


def wd(project: Path) -> Path:
    return project / WORKDIR


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def log_event(project: Path, event: dict) -> None:
    event = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **event}
    with open(wd(project) / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False, default=float) + "\n")


def load_config(project: Path) -> dict:
    p = wd(project) / "config.json"
    if not p.exists():
        raise BadInput("no .tuneup/config.json: run `tuneup.py init` first")
    return load_json(p)


def load_state(project: Path) -> dict:
    return load_json(wd(project) / "state.json")


def save_state(project: Path, state: dict) -> None:
    save_json(wd(project) / "state.json", state)


def r4(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


# ----------------------------------------------------------------------------- metrics
def to_binary(y, positive):
    y = pd.Series(y)
    if positive is not None:
        return (y.astype(str) == str(positive)).astype(int).to_numpy()
    vals = set(pd.unique(y.dropna()))
    if vals <= {0, 1, True, False}:
        return y.astype(int).to_numpy()
    raise BadInput(f"binary target has values {sorted(map(str, vals))[:5]}: pass --positive")


def decisions(score, cfg, params):
    thr = params.get("threshold")
    if thr is None:
        thr = cfg["p_star"] if cfg["metric"] == "expected_cost" else 0.5
    return (np.asarray(score) >= float(thr)).astype(int), float(thr)


def row_losses(metric, y, s, cfg, params):
    """Per-row contribution for decomposable metrics (used by bootstrap), else None."""
    if metric == "expected_cost":
        d, _ = decisions(s, cfg, params)
        return np.where((d == 1) & (y == 0), cfg["cost_fp"], 0.0) + np.where((d == 0) & (y == 1), cfg["cost_fn"], 0.0)
    if metric == "brier":
        return (np.asarray(s) - y) ** 2
    if metric == "log_loss":
        p = np.clip(np.asarray(s, float), 1e-15, 1 - 1e-15)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    if metric == "mae":
        return np.abs(np.asarray(s) - y)
    return None


def score(metric, y, s, cfg, params):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if metric == "roc_auc":
        return skm.roc_auc_score(y, s)
    if metric == "average_precision":
        return skm.average_precision_score(y, s)
    if metric in ("accuracy", "f1"):
        d, _ = decisions(s, cfg, params)
        return skm.accuracy_score(y, d) if metric == "accuracy" else skm.f1_score(y, d, zero_division=0)
    if metric == "rmse":
        return float(np.sqrt(np.mean((s - y) ** 2)))
    if metric == "r2":
        return skm.r2_score(y, s)
    return float(np.mean(row_losses(metric, y, s, cfg, params)))


def guard_metrics(cfg):
    if cfg["task"] == "binary":
        g = ["roc_auc", "log_loss", "brier"]
        if cfg.get("cost_fp") is not None:
            g.append("expected_cost")
    else:
        g = ["rmse", "mae"]
    return [m for m in g if m != cfg["metric"]]


# ----------------------------------------------------------------------------- init
def split_key(df, id_col, group_col):
    if group_col:
        return df[group_col].astype(str)
    if id_col:
        return df[id_col].astype(str)
    return pd.util.hash_pandas_object(df, index=False).astype(str)


def make_folds(dev, y, task, groups):
    rows = []
    for r in range(REPEATS):
        if groups is not None:
            if task == "binary":
                splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=r).split(dev, y, groups)
            else:
                try:
                    splitter = GroupKFold(FOLDS, shuffle=True, random_state=r).split(dev, y, groups)
                except TypeError:  # scikit-learn < 1.6
                    splitter = GroupKFold(FOLDS).split(dev, y, groups)
        elif task == "binary":
            splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=r).split(dev, y)
        else:
            splitter = KFold(FOLDS, shuffle=True, random_state=r).split(dev)
        fold_of = np.empty(len(dev), dtype=int)
        for k, (_, va) in enumerate(splitter):
            fold_of[va] = k
        rows.append(pd.DataFrame({"row": np.arange(len(dev)), "repeat": r, "fold": fold_of}))
    return pd.concat(rows, ignore_index=True)


def cmd_init(a):
    project = Path(a.project).resolve()
    if (wd(project) / "config.json").exists():
        raise Refusal("protocol already frozen (.tuneup/config.json exists). It cannot be redone: "
                      "the sealed test would be re-drawn after you have seen CV results.")
    data_path = Path(a.data).resolve()
    df = pd.read_csv(data_path)
    if a.target not in df.columns:
        raise BadInput(f"target '{a.target}' not in columns")
    if a.metric not in (BINARY_METRICS if a.task == "binary" else REGRESSION_METRICS):
        raise BadInput(f"metric '{a.metric}' not valid for task '{a.task}'")
    cost_fp = cost_fn = p_star = None
    if a.costs:
        cost_fp, cost_fn = (float(x) for x in a.costs.split(":"))
        p_star = cost_fp / (cost_fp + cost_fn)  # Bayes threshold on calibrated probabilities (K1 §4.1)
    if a.metric == "expected_cost" and p_star is None:
        raise BadInput("metric expected_cost needs --costs FP:FN (cost of a false positive : cost of a false negative)")
    df = df[df[a.target].notna()].reset_index(drop=True)
    y_all = to_binary(df[a.target], a.positive) if a.task == "binary" else df[a.target].to_numpy(float)

    bucket = split_key(df, a.id_col, a.group_col).map(lambda k: int(hashlib.sha256(k.encode()).hexdigest(), 16) % 1000)
    is_test = (bucket < int(round(a.test_frac * 1000))).to_numpy()
    dev, test = df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
    y_dev = y_all[~is_test]
    groups = dev[a.group_col].to_numpy() if a.group_col else None
    folds = make_folds(dev, y_dev, a.task, groups)

    w = wd(project)
    (w / "sealed").mkdir(parents=True, exist_ok=True)
    (w / "runs").mkdir(exist_ok=True)
    dev.to_csv(w / "dev.csv", index=False)
    test_path = w / "sealed" / "test.csv"
    test.to_csv(test_path, index=False)
    os.chmod(test_path, stat.S_IREAD)
    folds.to_csv(w / "folds.csv", index=False)

    cfg = {
        "task": a.task, "target": a.target, "metric": a.metric, "positive": a.positive,
        "higher_is_better": HIGHER_IS_BETTER[a.metric], "cost_fp": cost_fp, "cost_fn": cost_fn, "p_star": p_star,
        "delta_min": a.delta_min, "id_col": a.id_col, "group_col": a.group_col, "test_frac": a.test_frac,
        "repeats": REPEATS, "folds": FOLDS, "data": str(data_path), "data_sha256": sha256_file(data_path),
        "dev_sha256": sha256_file(w / "dev.csv"), "test_sha256": sha256_file(test_path),
        "n_dev": len(dev), "n_test": len(test), "notes": a.notes,
    }
    save_json(w / "config.json", cfg)
    save_state(project, {"compares": 0, "champion": None, "test_opened": False})
    log_event(project, {"event": "init", "config": cfg})
    out = {"status": "ok", "n_dev": len(dev), "n_test": len(test), "metric": a.metric,
           "higher_is_better": cfg["higher_is_better"], "p_star": r4(p_star),
           "next": "write an entry file from templates/entry_template.py, then run `cv --exp reference`"}
    if a.task == "binary":
        out["prevalence_dev"] = r4(y_dev.mean())
    if not (a.id_col or a.group_col):
        out["warning"] = "split by row hash: if several rows belong to the same entity (client, patient...), re-init is impossible; pass --group-col next time"
    return out


# ----------------------------------------------------------------------------- cv
def load_entry(path: Path):
    spec = importlib.util.spec_from_file_location(f"tuneup_entry_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    if not hasattr(mod, "fit_predict"):
        raise BadInput(f"{path} has no fit_predict(train_df, X_valid, params, seed, target)")
    return mod.fit_predict


def check_integrity(project, cfg):
    w = wd(project)
    if sha256_file(w / "dev.csv") != cfg["dev_sha256"]:
        raise Refusal("dev.csv changed since init: results are no longer comparable")
    if sha256_file(w / "sealed" / "test.csv") != cfg["test_sha256"]:
        raise Refusal("sealed test changed since init")


def run_entry(project, cfg, fit_predict, params, train, X_pred, seed):
    pred = np.asarray(fit_predict(train, X_pred, params, seed, cfg["target"]), dtype=float).reshape(-1)
    if len(pred) != len(X_pred):
        raise BadInput(f"fit_predict returned {len(pred)} values for {len(X_pred)} rows")
    if cfg["task"] == "binary" and (pred.min() < 0 or pred.max() > 1):
        raise BadInput("binary task: fit_predict must return the probability of the positive class")
    return pred


def target_array(cfg, df):
    return to_binary(df[cfg["target"]], cfg["positive"]) if cfg["task"] == "binary" else df[cfg["target"]].to_numpy(float)


def cmd_cv(a):
    project = Path(a.project).resolve()
    cfg = load_config(project)
    state = load_state(project)
    if state["test_opened"]:
        raise Refusal("the sealed test has been opened: no new experiment can be compared honestly")
    check_integrity(project, cfg)
    run_dir = wd(project) / "runs" / a.exp
    if run_dir.exists():
        raise Refusal(f"run '{a.exp}' already exists: use a new name (every run is kept)")
    entry = Path(a.entry).resolve()
    params = json.loads(a.params) if a.params else {}
    run_dir.mkdir(parents=True)
    shutil.copy2(entry, run_dir / "entry.py")
    save_json(run_dir / "params.json", params)

    fit_predict = load_entry(run_dir / "entry.py")
    dev = pd.read_csv(wd(project) / "dev.csv")
    folds = pd.read_csv(wd(project) / "folds.csv")
    y = target_array(cfg, dev)
    X = dev.drop(columns=[cfg["target"]])
    t0 = time.time()
    oof = []
    for (r, k), part in folds.groupby(["repeat", "fold"]):
        va = part["row"].to_numpy()
        tr = folds[(folds["repeat"] == r) & (folds["fold"] != k)]["row"].to_numpy()
        pred = run_entry(project, cfg, fit_predict, params, dev.iloc[tr].reset_index(drop=True),
                         X.iloc[va].reset_index(drop=True), seed=int(r))
        oof.append(pd.DataFrame({"row": va, "repeat": r, "fold": k, "y": y[va], "pred": pred}))
    oof = pd.concat(oof, ignore_index=True)
    oof.to_csv(run_dir / "oof.csv", index=False)

    metrics = [cfg["metric"]] + guard_metrics(cfg)
    per_fold = {m: [score(m, g["y"].to_numpy(), g["pred"].to_numpy(), cfg, params)
                    for _, g in oof.groupby(["repeat", "fold"])] for m in metrics}
    summary = {m: {"mean": r4(np.mean(v)), "sd": r4(np.std(v, ddof=1))} for m, v in per_fold.items()}
    rec = {"exp": a.exp, "note": a.note, "params": params, "per_fold": per_fold, "summary": summary,
           "runtime_s": round(time.time() - t0, 1)}
    save_json(run_dir / "scores.json", rec)
    log_event(project, {"event": "cv", **rec})
    if state["champion"] is None:
        state["champion"] = a.exp
        save_state(project, state)
    out = {"status": "ok", "exp": a.exp, "metric": cfg["metric"], **{"cv_" + k: v for k, v in summary[cfg["metric"]].items()},
           "guards": {m: summary[m] for m in metrics[1:]}, "runtime_s": rec["runtime_s"], "champion": state["champion"],
           "reminder": "a CV mean is not a gain: run `compare` against the champion before claiming anything"}
    if a.claimed is not None:
        sd = summary[cfg["metric"]]["sd"] or 0.0
        diff = summary[cfg["metric"]]["mean"] - a.claimed
        out["claimed"] = a.claimed
        out["reproduced"] = bool(abs(diff) <= max(2 * sd, 1e-9))
        if not out["reproduced"]:
            out["warning"] = f"claimed {a.claimed} vs measured {summary[cfg['metric']]['mean']} (gap {r4(diff)}, > 2 fold-SD): find why before tuning"
    return out


# ----------------------------------------------------------------------------- compare
def resolve_delta(cfg, ref_mean):
    if cfg.get("delta_min") is not None:
        return float(cfg["delta_min"])
    if cfg["metric"] in BOUNDED:
        return 0.005
    return 0.01 * abs(ref_mean) if ref_mean else 1e-9


def paired_verdict(d, delta, k_used, n_folds=FOLDS):
    """Nadeau-Bengio corrected paired test on per-fold differences (d > 0 = candidate better)."""
    d = np.asarray(d, float)
    n = len(d)
    mean = float(d.mean())
    s2 = float(d.var(ddof=1)) if n > 1 else 0.0
    se = math.sqrt(s2 * (1.0 / n + 1.0 / (n_folds - 1)))  # n_test/n_train = 1/(K-1)
    df = n - 1
    q_cert = float(sps.t.ppf(1 - CERT_ALPHA / CERT_M, df))
    t975, t95 = float(sps.t.ppf(0.975, df)), float(sps.t.ppf(0.95, df))
    lo, hi = mean - t975 * se, mean + t975 * se
    if se == 0:
        code = "EQUIVALENT" if abs(mean) < delta else ("GAIN_CONFIRMED" if mean > 0 else "REGRESSION")
    elif mean + t975 * se < 0:
        code = "REGRESSION"
    elif mean - q_cert * se > 0 and mean >= delta and k_used <= CERT_M:
        code = "GAIN_CONFIRMED"
    elif mean - 2 * se > 0 and mean >= delta:
        code = "GAIN_PROBABLE"
    elif mean - 2 * se > 0:
        code = "GAIN_NEGLIGIBLE"
    elif -delta <= mean - t95 * se and mean + t95 * se <= delta:
        code = "EQUIVALENT"
    else:
        code = "UNDECIDED"
    return {"code": code, "diff": mean, "se": se, "ci95": [lo, hi], "df": df, "delta_min": delta,
            "cert_quantile": q_cert}


SENTENCES = {
    "GAIN_CONFIRMED": "Real gain, certified for {k} comparisons so far.",
    "GAIN_PROBABLE": "Probable gain, not certified: keep it, but it will be re-checked on the sealed test.",
    "GAIN_NEGLIGIBLE": "Real but smaller than delta_min: not worth it unless free.",
    "EQUIVALENT": "Equivalent: keep the simpler of the two.",
    "UNDECIDED": "Cannot tell with this data: do not adopt.",
    "REGRESSION": "Worse: reject.",
}


def cmd_compare(a):
    project = Path(a.project).resolve()
    cfg = load_config(project)
    state = load_state(project)
    ref_name = a.vs or state["champion"]
    if ref_name is None or ref_name == a.exp:
        raise BadInput("nothing to compare against: pass --vs")
    A = load_json(wd(project) / "runs" / ref_name / "scores.json")
    B = load_json(wd(project) / "runs" / a.exp / "scores.json")
    m = cfg["metric"]
    sign = 1.0 if cfg["higher_is_better"] else -1.0
    d = sign * (np.asarray(B["per_fold"][m]) - np.asarray(A["per_fold"][m]))
    state["compares"] += 1
    k = state["compares"]
    v = paired_verdict(d, resolve_delta(cfg, A["summary"][m]["mean"]), k)
    adopted = v["code"] in ("GAIN_CONFIRMED", "GAIN_PROBABLE") and ref_name == state["champion"]
    if adopted:
        state["champion"] = a.exp
    save_state(project, state)
    guards = {}
    for g in guard_metrics(cfg):
        if g in B["summary"] and g in A["summary"]:
            gs = 1.0 if HIGHER_IS_BETTER[g] else -1.0
            guards[g] = r4(gs * (B["summary"][g]["mean"] - A["summary"][g]["mean"]))
    rec = {"candidate": a.exp, "reference": ref_name, "verdict": v, "adopted": adopted, "compares_so_far": k}
    log_event(project, {"event": "compare", **rec})
    out = {"status": "ok", "candidate": a.exp, "reference": ref_name, "metric": m, "verdict": v["code"],
           "diff": r4(v["diff"]), "se": r4(v["se"]), "ci95": [r4(x) for x in v["ci95"]],
           "delta_min": r4(v["delta_min"]), "sentence": SENTENCES[v["code"]].format(k=k),
           "guards_diff_positive_is_better": guards, "champion": state["champion"], "compares_so_far": k}
    if k > CERT_M:
        out["warning"] = f"{k} comparisons > {CERT_M}: certification budget spent, gains can only be 'probable'"
    return out


# ----------------------------------------------------------------------------- threshold
def cmd_threshold(a):
    project = Path(a.project).resolve()
    cfg = load_config(project)
    if cfg["task"] != "binary" or cfg.get("cost_fp") is None:
        raise BadInput("threshold needs a binary task initialised with --costs")
    oof = pd.read_csv(wd(project) / "runs" / a.exp / "oof.csv")
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    curves = []
    for _, g in oof.groupby("repeat"):
        y, p = g["y"].to_numpy(), g["pred"].to_numpy()
        curves.append([np.mean(row_losses("expected_cost", y, p, cfg, {"threshold": t})) for t in grid])
    curve = np.mean(curves, axis=0)
    best = float(grid[int(np.argmin(curve))])
    at = lambda t: r4(curve[int(np.argmin(np.abs(grid - t)))])
    y, p = oof["y"].to_numpy(), oof["pred"].to_numpy()
    bins = pd.qcut(p, 10, duplicates="drop")
    calib = pd.DataFrame({"y": y, "p": p, "b": bins}).groupby("b", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    ece = float(np.sum(calib["n"] * np.abs(calib["p"] - calib["y"])) / len(y))
    out = {"status": "ok", "exp": a.exp, "p_star": r4(cfg["p_star"]), "cost_at_p_star": at(cfg["p_star"]),
           "cost_at_0_5": at(0.5), "oof_best_threshold": best, "cost_at_oof_best": at(best), "ece": r4(ece),
           "advice": ("Use p_star if probabilities are calibrated (ECE small). The OOF-best threshold is fitted on the "
                      "same data: if you use it, pass it as params {\"threshold\": t} in a NEW cv run and compare.")}
    log_event(project, {"event": "threshold", **out})
    return out


# ----------------------------------------------------------------------------- final
def cmd_final(a):
    project = Path(a.project).resolve()
    cfg = load_config(project)
    state = load_state(project)
    if state["test_opened"]:
        raise Refusal("the sealed test has already been opened once; opening it again would make it a validation set")
    check_integrity(project, cfg)
    w = wd(project)
    dev = pd.read_csv(w / "dev.csv")
    test = pd.read_csv(w / "sealed" / "test.csv")
    y_test = target_array(cfg, test)
    X_test = test.drop(columns=[cfg["target"]])
    state["test_opened"] = True  # set before running: a crash still counts as an opening
    save_state(project, state)
    with open(w / "test_access_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "reference": a.reference, "champion": a.champion}) + "\n")

    preds, params = {}, {}
    for name in (a.reference, a.champion):
        run_dir = w / "runs" / name
        params[name] = load_json(run_dir / "params.json")
        preds[name] = run_entry(project, cfg, load_entry(run_dir / "entry.py"), params[name], dev, X_test, seed=0)
    m = cfg["metric"]
    sign = 1.0 if cfg["higher_is_better"] else -1.0
    s_ref = score(m, y_test, preds[a.reference], cfg, params[a.reference])
    s_ch = score(m, y_test, preds[a.champion], cfg, params[a.champion])
    rng = np.random.default_rng(0)
    n = len(y_test)
    diffs = []
    for _ in range(BOOT):
        i = rng.integers(0, n, n)
        if cfg["task"] == "binary" and m in ("roc_auc", "average_precision") and len(np.unique(y_test[i])) < 2:
            continue
        diffs.append(sign * (score(m, y_test[i], preds[a.champion][i], cfg, params[a.champion])
                             - score(m, y_test[i], preds[a.reference][i], cfg, params[a.reference])))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    diff = sign * (s_ch - s_ref)
    if lo > 0:
        verdict = "GAIN_ON_TEST"
    elif hi < 0:
        verdict = "WORSE_ON_TEST"
    else:
        verdict = "NO_CLEAR_DIFFERENCE_ON_TEST"
    guards = {g: {"reference": r4(score(g, y_test, preds[a.reference], cfg, params[a.reference])),
                  "champion": r4(score(g, y_test, preds[a.champion], cfg, params[a.champion]))} for g in guard_metrics(cfg)}
    res = {"status": "ok", "metric": m, "n_test": n, "reference": a.reference, "champion": a.champion,
           "test_reference": r4(s_ref), "test_champion": r4(s_ch), "diff_positive_is_better": r4(diff),
           "ci95_bootstrap": [r4(lo), r4(hi)], "verdict": verdict, "guards": guards,
           "note": "These are the only numbers to report as performance on new data. The test is now spent."}
    save_json(w / "final.json", res)
    log_event(project, {"event": "final", **res})
    return res


# ----------------------------------------------------------------------------- status
def cmd_status(a):
    project = Path(a.project).resolve()
    cfg = load_config(project)
    state = load_state(project)
    runs = []
    for d in sorted((wd(project) / "runs").iterdir()):
        sc = d / "scores.json"
        if sc.exists():
            s = load_json(sc)
            runs.append({"exp": s["exp"], "cv_mean": s["summary"][cfg["metric"]]["mean"],
                         "cv_sd": s["summary"][cfg["metric"]]["sd"], "note": s.get("note")})
    return {"status": "ok", "metric": cfg["metric"], "higher_is_better": cfg["higher_is_better"],
            "champion": state["champion"], "compares_so_far": state["compares"],
            "certification_budget": CERT_M, "test_opened": state["test_opened"], "runs": runs}


# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(prog="tuneup.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default=".", help="project root (where .tuneup/ lives)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="freeze objective, seal test, freeze folds")
    s.add_argument("--data", required=True)
    s.add_argument("--target", required=True)
    s.add_argument("--task", choices=["binary", "regression"], required=True)
    s.add_argument("--metric", required=True, help="binary: " + ", ".join(sorted(BINARY_METRICS)) + " | regression: " + ", ".join(sorted(REGRESSION_METRICS)))
    s.add_argument("--costs", help="FP:FN, e.g. 1:10 when a missed positive costs 10x a false alarm")
    s.add_argument("--positive", help="label of the positive class if not 0/1")
    s.add_argument("--id-col")
    s.add_argument("--group-col", help="rows sharing this value stay on the same side of every split")
    s.add_argument("--test-frac", type=float, default=0.2)
    s.add_argument("--delta-min", type=float, help="smallest gain that matters for the business (metric units)")
    s.add_argument("--notes", default="", help="objective in the user's words")

    s = sub.add_parser("cv", help="run an entry on the frozen folds")
    s.add_argument("--exp", required=True)
    s.add_argument("--entry", required=True)
    s.add_argument("--params", help="JSON dict passed to fit_predict")
    s.add_argument("--note", default="", help="hypothesis: what changes and why")
    s.add_argument("--claimed", type=float, help="score the project claims (reproduction check)")

    s = sub.add_parser("compare", help="paired verdict candidate vs reference")
    s.add_argument("--exp", required=True)
    s.add_argument("--vs", help="reference run (default: current champion)")

    s = sub.add_parser("threshold", help="cost-based threshold from out-of-fold predictions")
    s.add_argument("--exp", required=True)

    s = sub.add_parser("final", help="open the sealed test once")
    s.add_argument("--reference", required=True)
    s.add_argument("--champion", required=True)

    sub.add_parser("status")
    a = p.parse_args(argv)
    try:
        out = {"init": cmd_init, "cv": cmd_cv, "compare": cmd_compare, "threshold": cmd_threshold,
               "final": cmd_final, "status": cmd_status}[a.cmd](a)
        code = 0
    except Refusal as e:
        out, code = {"status": "refused", "reason": str(e)}, 4
    except BadInput as e:
        out, code = {"status": "error", "error": str(e)}, 2
    print(json.dumps(out, ensure_ascii=False, default=float))
    return code


if __name__ == "__main__":
    sys.exit(main())
