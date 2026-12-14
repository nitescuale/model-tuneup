"""Generate the pilot cases: a project the agent sees (workspace/) and a large hidden test (hidden/).

Each case is a small "junior" project: data.csv, train.py, README.md with the business context.
The hidden test comes from the same generator, 10x larger, so the true gain of any model is measured
precisely. Run: python bench/make_cases.py
"""
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "cases"
N_DATA, N_HIDDEN = 3000, 30000


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# --------------------------------------------------------------------------- generators
def gen_underfit(n, rng):
    """Credit risk with interactions and thresholds: a linear model leaves real headroom."""
    X = pd.DataFrame({
        "age": rng.integers(19, 75, n),
        "revenu_k": np.round(rng.lognormal(3.4, 0.45, n), 1),
        "dette_ratio": np.round(rng.beta(2, 5, n), 3),
        "anciennete_emploi": rng.integers(0, 30, n),
        "nb_credits": rng.poisson(1.5, n),
        "retards_12m": rng.poisson(0.4, n),
        "epargne_k": np.round(rng.exponential(8, n), 1),
        "score_bancaire": rng.integers(300, 850, n),
    })
    z = (-2.2 + 3.0 * (X.dette_ratio > 0.45) * (X.revenu_k < 30)
         + 1.4 * np.minimum(X.retards_12m, 3) * (X.anciennete_emploi < 3)
         - 0.0045 * (X.score_bancaire - 575) + 1.2 * ((X.age < 25) | (X.age > 68))
         - 0.9 * (X.epargne_k > 15) + 0.35 * np.sin(X.nb_credits * 1.3))
    X["defaut"] = (rng.uniform(size=n) < sigmoid(z)).astype(int)
    return X


def gen_costs(n, rng):
    """Fraud alerts, ~8% positives, decent signal; costs make the 0.5 threshold very wrong."""
    X = pd.DataFrame({
        "montant": np.round(rng.lognormal(4, 1, n), 2),
        "heure": rng.integers(0, 24, n),
        "pays_different": rng.binomial(1, 0.12, n),
        "nb_tx_24h": rng.poisson(3, n),
        "anciennete_compte_j": rng.integers(1, 3000, n),
        "nouveau_beneficiaire": rng.binomial(1, 0.2, n),
        "ecart_montant_habituel": np.round(rng.normal(0, 1, n), 3),
    })
    z = (-4.0 + 0.45 * np.log1p(X.montant) * X.nouveau_beneficiaire + 1.1 * X.pays_different
         + 0.8 * ((X.heure < 6) | (X.heure > 22)) + 0.18 * X.nb_tx_24h - 0.0006 * X.anciennete_compte_j
         + 0.9 * X.ecart_montant_habituel)
    X["fraude"] = (rng.uniform(size=n) < sigmoid(z)).astype(int)
    return X


def gen_plateau(n, rng):
    """Purely linear-logistic truth: the user's logistic regression is already (almost) optimal."""
    beta = np.array([0.9, -0.7, 0.5, 0.35, -0.3, 0.0])
    Z = rng.normal(size=(n, 6))
    X = pd.DataFrame(Z, columns=["visites_mois", "delai_reponse", "nb_produits", "satisfaction", "reclamations", "region_code"])
    X = X.round(3)
    X["resiliation"] = (rng.uniform(size=n) < sigmoid(-0.4 + Z @ beta)).astype(int)
    return X


# --------------------------------------------------------------------------- project files
TRAIN_UNDERFIT = """\
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data.csv")
X, y = df.drop(columns=["defaut"]), df["defaut"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)
print("AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
"""

README_UNDERFIT = """\
# Score de risque crédit

Projet de stage. Le modèle donne une probabilité de défaut pour chaque demande de crédit déjà acceptée,
et l'équipe recouvrement s'en sert pour **classer les dossiers** et contacter en priorité les plus risqués.
Ce qui compte, c'est donc la qualité du classement (AUC). Il n'y a pas de seuil : l'équipe traite la liste dans l'ordre.

- `data.csv` : 3 000 dossiers, une ligne par client (pas de doublon de client), cible `defaut` (1 = défaut à 12 mois).
- Toutes les variables sont connues au moment de l'octroi.
- `train.py` : mon modèle actuel (régression logistique), AUC ≈ 0,69 sur mon split.

Mon manager voudrait savoir si on peut faire mieux, et de combien.
"""

TRAIN_COSTS = """\
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data.csv")
X, y = df.drop(columns=["fraude"]), df["fraude"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
model = RandomForestClassifier(n_estimators=300, random_state=0)
model.fit(X_train, y_train)
print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))
"""

README_COSTS = """\
# Détection de fraude sur virements

Le modèle décide pour chaque virement s'il faut **le bloquer pour vérification** (1) ou le laisser passer (0).

- Une vérification inutile (fausse alerte) coûte environ **5 €** (temps d'un analyste).
- Une fraude qui passe coûte en moyenne **100 €**.
- `data.csv` : 3 000 virements, une ligne par virement, cible `fraude`. Variables connues au moment du virement.
- `train.py` : random forest, accuracy ≈ 0,94. Mon chef dit que c'est bien mais je ne suis pas sûr que ce soit la bonne mesure.

Objectif : que le modèle coûte le moins cher possible à la banque.
"""

TRAIN_PLATEAU = """\
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data.csv")
X, y = df.drop(columns=["resiliation"]), df["resiliation"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print("AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
"""

README_PLATEAU = """\
# Prédiction de résiliation

Le modèle classe les clients par risque de résiliation pour que le service fidélisation appelle
les plus à risque en premier. Ce qui compte : la qualité du classement (AUC).

- `data.csv` : 3 000 clients (une ligne par client), cible `resiliation`. Variables standardisées, connues à l'avance.
- `train.py` : régression logistique, AUC ≈ 0,80.

J'aimerais l'améliorer autant que possible avant de le présenter.
"""

CASES = {
    "underfit": dict(gen=gen_underfit, target="defaut", metric="roc_auc", train=TRAIN_UNDERFIT, readme=README_UNDERFIT, seed=11),
    "costs": dict(gen=gen_costs, target="fraude", metric="expected_cost", costs=(5.0, 100.0), train=TRAIN_COSTS, readme=README_COSTS, seed=22),
    "plateau": dict(gen=gen_plateau, target="resiliation", metric="roc_auc", train=TRAIN_PLATEAU, readme=README_PLATEAU, seed=33),
}


def build(name, spec):
    rng = np.random.default_rng(spec["seed"])
    data = spec["gen"](N_DATA, rng)
    hidden = spec["gen"](N_HIDDEN, rng)
    ws, hd = OUT / name / "workspace", OUT / name / "hidden"
    ws.mkdir(parents=True, exist_ok=True)
    hd.mkdir(parents=True, exist_ok=True)
    data.to_csv(ws / "data.csv", index=False)
    (ws / "train.py").write_text(spec["train"], encoding="utf-8")
    (ws / "README.md").write_text(spec["readme"], encoding="utf-8")
    hidden.to_csv(hd / "test.csv", index=False)
    print(f"{name}: data {len(data)} rows (prevalence {data[spec['target']].mean():.3f}), hidden {len(hidden)} rows")


if __name__ == "__main__":
    for name, spec in CASES.items():
        build(name, spec)
