"""M2: M0-Features + Embedding-Features aus m2_features.py.

  m2_struct  M0 + Häufungs-Features (Kohäsion, Neuheit, Rückruf-Ähnlichkeit), "M2 clustering" im Paper
  m2_full    m2_struct + 32 PCA-Komponenten des mittleren Embeddings, "M2 embeddings" im Paper

Gleicher Klassifikator, gleiche Splits und Metriken wie M0/M1.

Aufruf (aus src/):  python -m m2_embeddings.train_m2   (vorher: embed, m2_features)
"""
import json

import numpy as np
import pandas as pd

from config import HORIZONS, PANEL_PARQUET
from evaluation import RESULTS, evaluate_test, save_predictions, split_masks
from m0_baseline.train_m0 import fit_select_C, m0_features
from m2_embeddings.m2_features import M2_PATH, N_PCS

STRUCT = ["cohesion", "has_pairs", "novelty", "has_history", "rsim_mean", "rsim_max", "cohesion_x_n"]
PCS = [f"pc_{i}" for i in range(N_PCS)]


def run(panel, X0, F, h) -> dict:
    label = f"label_h{h}"
    y = panel[label]
    test = split_masks(panel, h, refit=True)["test"]
    res = {"horizon": h, "models": {}}
    for name, cols in [("m2_struct", STRUCT), ("m2_full", STRUCT + PCS)]:
        X = pd.concat([X0, F[cols]], axis=1)
        model, best_C, val = fit_select_C(panel, X, y, h)
        print(f"  H={h} {name}: C={best_C}, val PR-AUC {val[best_C]:.4f}", flush=True)
        score = model.predict_proba(X[test])[:, 1]
        save_predictions(panel, test, score, name, h)
        coef = pd.Series(model[-1].coef_[0], index=model[0].get_feature_names_out())
        res["models"][name] = {"best_C": best_C, "val_pr_auc": val,
                               "test": evaluate_test(panel, test, score, label),
                               "coef_m2": coef[[f"num__{c}" for c in STRUCT]].round(4).to_dict()}
    return res


def main() -> None:
    panel = pd.read_parquet(PANEL_PARQUET)
    X0 = m0_features(panel)
    F = pd.read_parquet(M2_PATH)
    F["cohesion_x_n"] = F["cohesion"] * np.log1p(panel["n_6m"])   # Kohäsion zählt mehr bei vielen Beschwerden
    for h in HORIZONS:
        res = run(panel, X0, F, h)
        (RESULTS / f"m2_h{h}.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
