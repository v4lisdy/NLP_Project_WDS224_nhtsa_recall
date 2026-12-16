"""M0 + Text-Komponente: Beschwerden zählen auch dort, wo der Text (nicht der Halter) die
Komponente nahelegt (textcomp_features.py).

  m0_textcomp   M0-Features + log(nt_3m/6m/12m, nx_6m, psum_6m) + Anteil am Fahrzeug

Gleicher Klassifikator, gleiche Splits und Metriken wie M0.

Aufruf (aus src/):  python -m join_textcomp.train_textcomp   (vorher: component_classifier, textcomp_features)
"""
import json

import numpy as np
import pandas as pd

from config import HORIZONS, PANEL_PARQUET
from evaluation import RESULTS, evaluate_test, save_predictions, split_masks
from join_textcomp.textcomp_features import FEATURES, FEATURE_PATH
from m0_baseline.train_m0 import fit_select_C, m0_features

NAME = "m0_textcomp"


def textcomp_block(panel: pd.DataFrame, F: pd.DataFrame) -> pd.DataFrame:
    X = np.log1p(F[FEATURES]).add_prefix("log_")
    X["tc_share_6m"] = (F["nt_6m"] / panel["veh_n_6m"].replace(0, np.nan)).fillna(0).clip(upper=1)
    return X


def run(panel, X, h) -> dict:
    label = f"label_h{h}"
    y = panel[label]
    test = split_masks(panel, h, refit=True)["test"]
    model, best_C, val = fit_select_C(panel, X, y, h)
    print(f"  H={h} {NAME}: C={best_C}, val PR-AUC {val[best_C]:.4f}", flush=True)
    score = model.predict_proba(X[test])[:, 1]
    save_predictions(panel, test, score, NAME, h)
    coef = pd.Series(model[-1].coef_[0], index=model[0].get_feature_names_out())
    return {"horizon": h, "best_C": best_C, "val_pr_auc": val, "test": evaluate_test(panel, test, score, label),
            "coef_textcomp": coef[[c for c in coef.index if "log_n" in c or "tc_share" in c or "psum" in c]].round(4).to_dict()}


def main() -> None:
    panel = pd.read_parquet(PANEL_PARQUET)
    F = pd.read_parquet(FEATURE_PATH)
    X = pd.concat([m0_features(panel), textcomp_block(panel, F)], axis=1)
    for h in HORIZONS:
        res = run(panel, X, h)
        (RESULTS / f"{NAME}_h{h}.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
