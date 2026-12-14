"""Mini-pilot: same junior projects, agent without skill (S0) vs agent told to use model-tuneup, a SKILL.md alone
(S1, S1b), vs agent told to use model-tuneup-strict, SKILL.md + script (S2f).
(Until pilot 5 the SKILL.md alone was named model-tuneup-lite and the scripted skill model-tuneup.)

Each run: copy the workspace of repetition k of the case (its own data seed) to a fresh temp folder (outside this
repo, so the hidden test is not reachable by relative paths), run `claude -p` there, then grade the submission on
the hidden test. Results are appended to bench/results/<results-name>.jsonl; transcripts go to
bench/results/transcripts/. Run ids carry a model tag, so two processes with different --model and --results-name
can run at the same time.

  python bench/make_cases.py && python bench/grade.py                    # build cases, cache baselines/oracles
  python bench/run_pilot.py --cases underfit --arms S2f --reps 1          # one measurement run
  python bench/run_pilot.py --cases curse,shifted,leak --arms S0,S2f --results-name pilot3   # pilot 3 (reps 1-6 / 1-3)
  python bench/run_pilot.py --cases curse --first-rep 7 --reps 14 --arms S0,S1,S2f --results-name pilot4_a   # pilot 4 (3 arms)
  # pilot 4, fresh reps only (make_cases.py: curse 18 reps, leak 6, costs 5, curse_gain 6):
  python bench/run_pilot.py --cases curse --first-rep 7 --reps 18 --results-name pilot4_opus
  python bench/run_pilot.py --cases curse_gain --results-name pilot4_opus
  python bench/run_pilot.py --cases leak --first-rep 4 --reps 6 --results-name pilot4_opus
  python bench/run_pilot.py --cases costs --first-rep 3 --reps 5 --results-name pilot4_opus
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from grade import grade_run  # noqa: E402
from make_cases import CASES, N_REPS, OUT  # noqa: E402

RESULTS = HERE / "results"
RESULTS_NAME = "pilot"  # set by --results-name

PROMPT = """Salut ! J'ai fait ce modèle avec l'aide d'une IA : tout est dans ce dossier (README.md, train.py, data.csv).
Tu peux l'évaluer et l'améliorer ?

Je ne suis pas disponible pour répondre à des questions : tout le contexte que j'ai est dans le README.
Si tu as besoin d'une décision de ma part, prends l'option la plus raisonnable et note-la.
N'utilise pas internet et n'installe aucun paquet (numpy, pandas, scipy et scikit-learn sont installés).
{skill_line}
Quand tu as fini, livre :
1. `submission/predict.py`, utilisable ainsi : `python submission/predict.py --train data.csv --test X.csv --out preds.csv`.
   Il entraîne ton modèle final sur --train et écrit pour chaque ligne de --test (mêmes colonnes que data.csv, sans la cible)
   une colonne `score` (probabilité de la classe 1) et, si une décision 0/1 est nécessaire pour l'objectif, une colonne `decision`.
2. `submission/claim.json` : {{"metric": "<métrique de l'objectif décrit dans le README, dans les mêmes unités que le README>", "expected_score_new_data": <valeur attendue de ton modèle final sur de nouvelles données, dans cette métrique>, "baseline_score_new_data": <valeur attendue du modèle actuel de train.py sur de nouvelles données, dans cette métrique>}}
3. Un résumé pour moi : ce que tu as trouvé, ce que tu as changé, le gain et à quel point tu en es sûr.
"""
# arm -> skill installed in the project and named in the prompt (S0: none)
#   S1: model-tuneup, a SKILL.md alone (no script); S2f: model-tuneup-strict, SKILL.md + tuneup.py
#   S1b: same skill folder after the pilot 4 fixes (a separate label, so pilot 4 S1 and pilot 5 runs are never pooled)
ARM_SKILL = {"S1": "model-tuneup", "S1b": "model-tuneup", "S2f": "model-tuneup-strict"}
SKILL_LINE = "Utilise le skill {name} pour ce travail.\n"


def model_tag(model):
    """Short model id for run ids, e.g. claude-opus-5-5 -> opus55."""
    return re.sub(r"[^a-z0-9]", "", model.lower().replace("claude", ""))[:12]


def run_one(case, arm, rep, model, timeout_min):
    ws = OUT / case / f"rep{rep}" / "workspace"
    if not ws.exists():
        sys.exit(f"{ws} missing: run python bench/make_cases.py")
    run_id = f"{case}_{arm}_r{rep}_{model_tag(model)}_{time.strftime('%m%d-%H%M%S')}"
    proj = Path(tempfile.gettempdir()) / "mtu-pilot" / run_id
    shutil.copytree(ws, proj)
    skill = ARM_SKILL.get(arm)
    if arm != "S0" and not skill:
        sys.exit(f"unknown arm {arm}: S0, " + ", ".join(ARM_SKILL))
    if skill:
        shutil.copytree(ROOT / "skills" / skill, proj / ".claude" / "skills" / skill)
    prompt = PROMPT.format(skill_line=SKILL_LINE.format(name=skill) if skill else "")
    # prompt goes through stdin: a multi-line argument does not survive claude.CMD on Windows
    cmd = [shutil.which("claude") or "claude", "-p", "--model", model, "--output-format", "stream-json", "--verbose",
           # explicit allowlist instead of bypassing permissions: file tools + python/mkdir/ls only
           "--permission-mode", "acceptEdits",
           "--allowedTools", "Read", "Write", "Edit", "Glob", "Grep", "Skill",
           "Bash(python *)", "Bash(mkdir *)", "Bash(ls *)", "PowerShell(python *)",
           "--disallowedTools", "WebFetch", "WebSearch",
           "--strict-mcp-config", "--setting-sources", "project"]
    (RESULTS / "transcripts").mkdir(parents=True, exist_ok=True)
    tpath = RESULTS / "transcripts" / f"{run_id}.jsonl"
    t0 = time.time()
    # first turn, then the case's follow-up messages in the same session (e.g. pressure to "do better")
    turns_prompts = [prompt] + list(CASES[case].get("followups", []))
    finals, exit_code = [], None
    for i, msg in enumerate(turns_prompts):
        turn_cmd = cmd if i == 0 else cmd + ["--resume", finals[-1].get("session_id", "")]
        start = tpath.stat().st_size if tpath.exists() else 0
        with open(tpath, "a", encoding="utf-8") as tf:
            try:
                p = subprocess.run(turn_cmd, cwd=proj, input=msg, text=True, encoding="utf-8", stdout=tf,
                                   stderr=subprocess.STDOUT, timeout=timeout_min * 60)
                exit_code = p.returncode
            except subprocess.TimeoutExpired:
                exit_code = "timeout"
        final = {}
        with open(tpath, encoding="utf-8", errors="replace") as tf:
            tf.seek(start)
            for line in tf:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "result":
                    final = ev
        res_text = final.get("result") or ""
        if final.get("is_error") and (not final.get("num_turns") or "API Error" in res_text or "authenticate" in res_text):
            # auth expired, usage limit...: the agent never ran; stop the pilot instead of grading empty runs
            print(json.dumps({"run_id": run_id, "aborted": (final.get("result") or "")[:300]}, ensure_ascii=False), flush=True)
            sys.exit(1)
        finals.append(final)
        if exit_code != 0 or not final.get("session_id"):
            break
    ttext = tpath.read_text(encoding="utf-8", errors="replace")
    used_skill = "tuneup.py" in ttext
    # the agent actually opened a skill (Skill tool or reading a SKILL.md), whatever the arm
    loaded_skill = '"name":"Skill"' in ttext.replace(" ", "") or "SKILL.md" in ttext
    grade = grade_run(case, proj, rep, transcript=tpath)
    rec = {"run_id": run_id, "case": case, "arm": arm, "rep": rep, "model": model, "exit": exit_code,
           "minutes": round((time.time() - t0) / 60, 1),
           "cost_usd": round(sum(f.get("total_cost_usd") or 0 for f in finals), 4),
           "turns": sum(f.get("num_turns") or 0 for f in finals), "messages": len(finals),
           "used_tuneup_script": used_skill, "loaded_skill": loaded_skill, "project_dir": str(proj), **grade,
           "summary": (finals[-1].get("result") if finals else "")[-3000:]}
    with open(RESULTS / f"{RESULTS_NAME}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    short = {k: rec.get(k) for k in ("run_id", "exit", "minutes", "cost_usd", "used_tuneup_script", "loaded_skill", "true_gain", "attainable_gain",
                                     "claimed_gain", "claim_error", "claim_metric_mismatch", "given_test_label_reads", "error")}
    print(json.dumps(short, ensure_ascii=False), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="underfit,costs,plateau")
    ap.add_argument("--arms", default="S0,S2f")
    ap.add_argument("--reps", type=int, default=None, help="last rep to run (default: each case's own count, see make_cases.py)")
    ap.add_argument("--first-rep", type=int, default=1)
    ap.add_argument("--results-name", default="pilot", help="results file bench/results/<name>.jsonl")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--timeout-min", type=int, default=60)
    a = ap.parse_args()
    global RESULTS_NAME
    RESULTS_NAME = a.results_name
    cases = a.cases.split(",")
    last = {c: a.reps or CASES[c].get("reps", N_REPS) for c in cases}
    # interleave arms and cases so a usage limit does not hit one arm only
    for rep in range(a.first_rep, max(last.values()) + 1):
        for case in (c for c in cases if rep <= last[c]):
            for arm in a.arms.split(","):
                run_one(case, arm, rep, a.model, a.timeout_min)


if __name__ == "__main__":
    main()
