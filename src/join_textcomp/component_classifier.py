"""Komponente aus dem Beschwerdetext vorhersagen (Multi-Label über die 20 LABEL_GROUPS).

Halter kreuzen die Komponente selbst an, oft ungenau oder gar nicht (UNKNOWN). Dann trifft die
Beschwerde im Join nie den passenden Rückruf. Der Klassifikator ordnet jede Beschwerde den
Komponenten zu, die ihr Text nahelegt (Abschnitt "Closing the join gap" im Paper).

Labels:  die vom Halter gewählten kanonischen Komponenten (ohne UNKNOWN/CHILD_SEAT). Beschwerden
         nur mit UNKNOWN gehen nicht ins Training, bekommen aber eine Vorhersage.
Split:   nach Zeit. Fit auf Beschwerden bis 2021-12, Schwelle auf 2022, Test ab 2023.
         Für Beschwerden bis 2021 werden Out-of-fold-Vorhersagen (5-fach) gespeichert, damit sie
         im Training nicht künstlich gut zu den Halter-Labels passen.
Methoden: tfidf  TF-IDF (wie M1) + One-vs-Rest-LogReg
          emb    MiniLM-Embeddings (aus embed.py) + One-vs-Rest-LogReg
Achtung: Die Halter-Labels sind selbst fehlerhaft. Die Testmetrik misst Übereinstimmung mit
         den Haltern, nicht die wahre Genauigkeit.

Ausgabe: data/processed/comp_pred_{tfidf,emb}.parquet (ODINO, split, p_<KOMPONENTE>)
         results/component_classifier.json (Schwelle, Micro-F1 im Test)
Aufruf (aus src/):  python -m join_textcomp.component_classifier   (emb braucht m2_embeddings.embed)
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from config import COMPLAINTS_CLEAN, EMB_DIR, PROCESSED
from evaluation import RESULTS, SPLITS
from m1_tfidf.text_features import make_vectorizer
from taxonomy import LABEL_GROUPS

C_VALUES = {"tfidf": 4.0, "emb": 4.0}
N_FOLDS = 5


def pred_path(method: str):
    return PROCESSED / f"comp_pred_{method}.parquet"


def load() -> tuple[pd.DataFrame, np.ndarray]:
    """Eine Zeile pro Beschwerde (Reihenfolge wie im Embedding-Index) mit Label-Matrix."""
    c = pd.read_parquet(COMPLAINTS_CLEAN, columns=["ODINO", "COMP", "month", "text_masked"])
    labels = c[c["COMP"].isin(LABEL_GROUPS)].groupby("ODINO")["COMP"].agg(list)
    d = pd.read_parquet(EMB_DIR / "complaints_index.parquet")
    first = c.drop_duplicates("ODINO").set_index("ODINO")
    d["month"] = first.loc[d["ODINO"], "month"].to_numpy()
    d["text"] = first.loc[d["ODINO"], "text_masked"].fillna("").str.replace("[MASK]", " ", regex=False).to_numpy()
    d["labels"] = labels.reindex(d["ODINO"]).apply(lambda x: x if isinstance(x, list) else []).to_numpy()
    Y = MultiLabelBinarizer(classes=LABEL_GROUPS).fit_transform(d["labels"])

    train_end, val_end = (pd.Period(SPLITS[s][1], "M") for s in ("train", "val"))
    d["split"] = np.where(d["month"] <= train_end, "train", np.where(d["month"] <= val_end, "val", "test"))
    d["has_label"] = Y.sum(axis=1) > 0
    return d, Y


def features(method: str, d: pd.DataFrame, fit_mask: np.ndarray):
    if method == "emb":
        return np.load(EMB_DIR / "complaints.npy")
    vec = make_vectorizer().fit(d.loc[fit_mask, "text"])
    return vec.transform(d["text"])


def make_clf(method: str) -> OneVsRestClassifier:
    solver = "liblinear" if method == "tfidf" else "lbfgs"
    return OneVsRestClassifier(LogisticRegression(C=C_VALUES[method], solver=solver, max_iter=2000), n_jobs=-1)


def predict(method: str, d: pd.DataFrame, Y: np.ndarray) -> np.ndarray:
    fit = (d["split"] == "train").to_numpy() & d["has_label"].to_numpy()
    X = features(method, d, fit)
    P = make_clf(method).fit(X[fit], Y[fit]).predict_proba(X).astype(np.float32)

    # Out-of-fold für die Trainingsbeschwerden
    idx = np.flatnonzero(fit)
    for k, (tr, te) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=0).split(idx)):
        P[idx[te]] = make_clf(method).fit(X[idx[tr]], Y[idx[tr]]).predict_proba(X[idx[te]])
        print(f"  {method}: Fold {k + 1}/{N_FOLDS}", flush=True)
    return P


def evaluate(P: np.ndarray, Y: np.ndarray, d: pd.DataFrame) -> dict:
    lab = d["has_label"].to_numpy()
    val, test = (lab & (d["split"] == s).to_numpy() for s in ("val", "test"))

    # Eine globale Schwelle, auf 2022 für Micro-F1 gewählt
    grid = np.round(np.arange(0.15, 0.71, 0.05), 2)
    f1_val = {t: f1_score(Y[val], P[val] >= t, average="micro") for t in grid}
    thr = float(max(f1_val, key=f1_val.get))

    return {
        "threshold": thr,
        "test_n": int(test.sum()),
        "test_micro_f1": round(f1_score(Y[test], P[test] >= thr, average="micro"), 4),
    }


def main() -> None:
    d, Y = load()
    print(f"Beschwerden: {len(d):,}, mit Komponente: {d['has_label'].sum():,}, "
          f"Training (bis 2021, mit Label): {((d['split'] == 'train') & d['has_label']).sum():,}")
    res = {}
    for m in ("tfidf", "emb"):
        P = predict(m, d, Y)
        out = pd.DataFrame(P, columns=[f"p_{g}" for g in LABEL_GROUPS])
        out.insert(0, "split", d["split"].to_numpy())
        out.insert(0, "ODINO", d["ODINO"].to_numpy())
        out.to_parquet(pred_path(m), index=False)
        res[m] = evaluate(P, Y, d)
        print(f"=== {m}: Schwelle {res[m]['threshold']}, Test n = {res[m]['test_n']:,}, "
              f"Micro-F1 {res[m]['test_micro_f1']} ===")
    (RESULTS / "component_classifier.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
