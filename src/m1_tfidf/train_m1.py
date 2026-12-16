"""M1: M0-Features + TF-IDF des (maskierten) Beschwerdetexts der letzten 6 Monate.

Gleicher Klassifikator (logistische Regression), gleiche Splits und Metriken wie M0,
damit Unterschiede von der Text-Repräsentation kommen (H2). Speichert zusätzlich die Terme
mit den größten Gewichten.

Aufruf (aus src/):  python -m m1_tfidf.train_m1   (vorher: m1_tfidf.text_features)
"""
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from config import HORIZONS, PANEL_PARQUET
from evaluation import RESULTS, evaluate_test, save_predictions, split_masks
from m0_baseline.train_m0 import m0_features, make_model
from m1_tfidf.text_features import load

C_GRID = (0.03, 0.3, 3.0)


def design(ct, X: pd.DataFrame, T: sp.csr_matrix, mask: np.ndarray) -> sp.csr_matrix:
    return sp.hstack([sp.csr_matrix(ct.transform(X[mask]), dtype=np.float32), T[mask]], format="csr")


def fit(panel, X, T, y, train_mask, C):
    ct = make_model(1.0, X)[0].fit(X[train_mask])   # nur der ColumnTransformer von M0
    Z = design(ct, X, T, train_mask.to_numpy())
    lr = LogisticRegression(C=C, max_iter=3000).fit(Z, y[train_mask])
    return ct, lr


def run(panel, X, T, vocab, h) -> dict:
    label = f"label_h{h}"
    y = panel[label]

    s = split_masks(panel, h)
    val_scores = {}
    for C in C_GRID:
        ct, lr = fit(panel, X, T, y, s["train"], C)
        val_scores[C] = average_precision_score(y[s["val"]], lr.predict_proba(design(ct, X, T, s["val"].to_numpy()))[:, 1])
        print(f"  H={h} m1_tfidf C={C}: val PR-AUC {val_scores[C]:.4f}", flush=True)
    best_C = max(val_scores, key=val_scores.get)

    s = split_masks(panel, h, refit=True)
    ct, lr = fit(panel, X, T, y, s["train"], best_C)
    test = s["test"]
    score = lr.predict_proba(design(ct, X, T, test.to_numpy()))[:, 1]
    save_predictions(panel, test, score, "m1_tfidf", h)
    res = {"horizon": h, "best_C": best_C, "val_pr_auc": val_scores,
           "test": evaluate_test(panel, test, score, label)}

    # Wörter mit den größten Gewichten (Textblock = die letzten len(vocab) Koeffizienten)
    w = pd.Series(lr.coef_[0][-len(vocab):], index=vocab).sort_values()
    res["top_positive_terms"] = w.tail(40)[::-1].round(3).to_dict()
    res["top_negative_terms"] = w.head(40).round(3).to_dict()
    print("  Top-Terme (+):", ", ".join(list(res["top_positive_terms"])[:25]))
    print("  Top-Terme (−):", ", ".join(list(res["top_negative_terms"])[:15]))
    return res


def main() -> None:
    panel = pd.read_parquet(PANEL_PARQUET)
    X = m0_features(panel)
    T, vocab = load()
    # Text nur, wo es Beschwerden im Fenster gibt
    assert not ((np.diff(T.indptr) > 0) & (panel["n_6m"] == 0).to_numpy()).any(), "Text ohne Beschwerden im Fenster"
    for h in HORIZONS:
        res = run(panel, X, T, vocab, h)
        (RESULTS / f"m1_tfidf_h{h}.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
