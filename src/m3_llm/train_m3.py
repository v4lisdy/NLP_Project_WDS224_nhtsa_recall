"""M3: M0-Features + LLM-Features aus m3_features.py.

  m3_llm   M0 + Anteil sicherheitsrelevant, mittlere Schwere, Anteil known_issue,
           log-Anzahlen (sicherheitsrelevant, Schwere 4, Schwere 5, known_issue),
           Kohäsion der failure_mode-Phrasen (auch x log n_6m, wie in M2)

Gleicher Klassifikator, gleiche Splits und Metriken wie M0–M2.

Aufruf (aus src/):  python -m m3_llm.train_m3   (vorher: llm_extract --parse, m3_features)
"""
import json

import numpy as np
import pandas as pd

from config import HORIZONS, PANEL_PARQUET
from evaluation import RESULTS, evaluate_test, save_predictions, split_masks
from m0_baseline.train_m0 import fit_select_C, m0_features
from m3_llm.m3_features import M3_PATH

NAME = "m3_llm"


def m3_block(F: pd.DataFrame) -> pd.DataFrame:
    n = F["n_llm_6m"].replace(0, np.nan)
    X = pd.DataFrame(index=F.index)
    X["safety_share"] = (F["n_safety_6m"] / n).fillna(0)
    X["sev_mean"] = (F["sev_sum_6m"] / n).fillna(0)
    X["known_share"] = (F["n_known_6m"] / n).fillna(0)
    for c in ["n_safety_6m", "n_sev4_6m", "n_sev5_6m", "n_known_6m"]:
        X[f"log_{c}"] = np.log1p(F[c])
    X["fm_cohesion"] = F["fm_cohesion"]
    X["fm_cohesion_x_n"] = F["fm_cohesion"] * np.log1p(F["n_llm_6m"])   # Kohäsion zählt mehr bei vielen Beschwerden
    return X


def run(panel, X, cols, h) -> dict:
    label = f"label_h{h}"
    y = panel[label]
    test = split_masks(panel, h, refit=True)["test"]
    model, best_C, val = fit_select_C(panel, X, y, h)
    print(f"  H={h} {NAME}: C={best_C}, val PR-AUC {val[best_C]:.4f}", flush=True)
    score = model.predict_proba(X[test])[:, 1]
    save_predictions(panel, test, score, NAME, h)
    coef = pd.Series(model[-1].coef_[0], index=model[0].get_feature_names_out())
    res = {"horizon": h, "best_C": best_C, "val_pr_auc": val, "test": evaluate_test(panel, test, score, label),
           "coef_m3": coef[[f"num__{c}" for c in cols]].round(4).to_dict()}
    print("  Koeffizienten:", res["coef_m3"])
    return res


def main() -> None:
    panel = pd.read_parquet(PANEL_PARQUET)
    B = m3_block(pd.read_parquet(M3_PATH))
    X = pd.concat([m0_features(panel), B], axis=1)
    for h in HORIZONS:
        res = run(panel, X, list(B.columns), h)
        (RESULTS / f"{NAME}_h{h}.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
