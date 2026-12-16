"""M0: Baseline ohne Text. Nur Beschwerde-Anzahlen, Schwere-Flags, Rückruf-Historie
und Metadaten (Komponente, Marke, Fahrzeugalter).

  m0_meta    nur Metadaten (Komponente, Marke, Fahrzeugalter, Rückruf-Historie)
  m0_logreg  m0_meta + Beschwerde-Anzahlen ("M0 counts" im Paper)

m0_logreg vs. m0_meta beantwortet H1, m0_logreg ist die Messlatte für die Textmodelle M1–M3 (H2).

Aufruf (aus src/):  python -m m0_baseline.train_m0
"""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import HORIZONS, PANEL_PARQUET
from evaluation import RESULTS, evaluate_test, save_predictions, split_masks

COUNT_COLS = ["n_1m", "n_3m", "n_6m", "n_12m", "n_total_before", "n_crash_6m",
              "n_fire_6m", "n_injury_6m", "veh_n_6m", "n_prior_recalls"]
CAT_COLS = ["COMP", "MAKETXT"]


def m0_features(p: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=p.index)
    for c in COUNT_COLS:
        X[f"log_{c}"] = np.log1p(p[c])
    # Trend: letzte 3 Monate vs. die 3 Monate davor
    X["growth_3m"] = np.log1p(p["n_3m"]) - np.log1p(p["n_6m"] - p["n_3m"])
    # Anteil der Komponente an allen Beschwerden des Fahrzeugs
    X["comp_share_6m"] = (p["n_6m"] / p["veh_n_6m"].replace(0, np.nan)).fillna(0)
    X["had_recall"] = p["months_since_recall"].notna().astype(float)
    X["log_months_since_recall"] = np.log1p(p["months_since_recall"].fillna(240))
    X["vehicle_age_y"] = p["vehicle_age_m"] / 12
    for c in CAT_COLS:
        X[c] = p[c].astype(str)
    return X


def make_model(C: float, X: pd.DataFrame):
    num = [c for c in X.columns if c not in CAT_COLS]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=200), CAT_COLS),
    ])
    return make_pipeline(pre, LogisticRegression(C=C, max_iter=2000))


# Ablation für H1: "m0_meta" kennt nur Metadaten und Rückruf-Historie, keine
# Beschwerde-Anzahlen. Erst wenn m0_logreg besser ist, tragen Beschwerden etwas bei.
META_FEATURES = ["had_recall", "log_months_since_recall", "log_n_prior_recalls", "vehicle_age_y", *CAT_COLS]


def fit_select_C(panel, X, y, h):
    """C auf dem Validierungsjahr wählen, dann auf train+val neu fitten."""
    s = split_masks(panel, h)
    val_scores = {}
    for C in (0.01, 0.1, 1.0):
        model = make_model(C, X).fit(X[s["train"]], y[s["train"]])
        val_scores[C] = average_precision_score(y[s["val"]], model.predict_proba(X[s["val"]])[:, 1])
    best_C = max(val_scores, key=val_scores.get)
    s = split_masks(panel, h, refit=True)
    model = make_model(best_C, X).fit(X[s["train"]], y[s["train"]])
    return model, best_C, val_scores


def run(panel: pd.DataFrame, X: pd.DataFrame, h: int) -> dict:
    label = f"label_h{h}"
    y = panel[label]
    test = split_masks(panel, h, refit=True)["test"]
    res = {"horizon": h, "models": {}}
    for name, Xs in {"m0_meta": X[META_FEATURES], "m0_logreg": X}.items():
        model, best_C, val_scores = fit_select_C(panel, Xs, y, h)
        print(f"  H={h} {name}: C={best_C}, val PR-AUC {val_scores[best_C]:.4f}")
        score = model.predict_proba(Xs[test])[:, 1]
        save_predictions(panel, test, score, name, h)
        coef = pd.Series(model[-1].coef_[0], index=model[0].get_feature_names_out()).sort_values()
        res["models"][name] = {"best_C": best_C, "val_pr_auc": val_scores,
                               "test": evaluate_test(panel, test, score, label),
                               "coefficients": coef.round(4).to_dict()}
    return res


def main() -> None:
    panel = pd.read_parquet(PANEL_PARQUET)
    X = m0_features(panel)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for h in HORIZONS:
        res = run(panel, X, h)
        (RESULTS / f"m0_h{h}.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
