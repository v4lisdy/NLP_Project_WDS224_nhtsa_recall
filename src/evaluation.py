"""Gemeinsamer zeitlicher Split, Populationen und Metriken für alle Modelle (M0–M3).

Alle Modelle laufen über diese Funktionen, damit die Ergebnisse vergleichbar sind.
Die Vergleiche zwischen den Modellen (gepaarter Bootstrap) rechnet paper_results/model_overview.py
aus den gespeicherten Test-Vorhersagen.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from config import ROOT

RESULTS = ROOT / "results"
PRED_DIR = RESULTS / "preds"

KEYS = ["MAKETXT", "MODEL_KEY", "YEARTXT", "COMP", "month"]

# Zeitliche Splits über den Vorhersagemonat t (inklusive Grenzen)
SPLITS = {
    "train": ("2014-07", "2021-12"),
    "val": ("2022-01", "2022-12"),
    "test": ("2023-01", "2025-12"),
}


def split_masks(panel: pd.DataFrame, h: int, refit: bool = False) -> dict[str, pd.Series]:
    """Masken für train/val/test. Das Label-Fenster eines Trainingsmonats darf
    nicht in den folgenden Split hineinreichen, deshalb fallen die letzten H-1
    Monate vor jeder Grenze weg (Purge).

    refit=True: train umfasst train+val (für das finale Modell vor dem Test).
    """
    m = panel["month"]
    labeled = panel[f"label_h{h}"].notna()

    def between(a, b):
        return (m >= pd.Period(a, "M")) & (m <= pd.Period(b, "M"))

    train_end = SPLITS["val"][1] if refit else SPLITS["train"][1]
    next_start = pd.Period(SPLITS["test"][0] if refit else SPLITS["val"][0], "M")
    purge_end = next_start - h  # letzter Monat, dessen Fenster t..t+H-1 vor next_start endet
    train = between(SPLITS["train"][0], min(pd.Period(train_end, "M"), purge_end).strftime("%Y-%m"))

    val_purge_end = pd.Period(SPLITS["test"][0], "M") - h
    val = between(SPLITS["val"][0], min(pd.Period(SPLITS["val"][1], "M"), val_purge_end).strftime("%Y-%m"))
    test = between(*SPLITS["test"])
    return {"train": train & labeled, "val": val & labeled, "test": test & labeled}


def populations(panel: pd.DataFrame) -> dict[str, pd.Series]:
    """all = alle Zellen; active = mind. eine Beschwerde in den 12 Monaten vor t
    (nur dort kann Text überhaupt etwas beitragen)."""
    return {"all": pd.Series(True, index=panel.index), "active": panel["n_12m"] > 0}


def precision_at_k(y: np.ndarray, score: np.ndarray, month: np.ndarray, k: int) -> float:
    """Pro Monat die k Zellen mit dem höchsten Score: Anteil echter Rückrufe,
    gemittelt über die Monate (Sicht einer Behörde mit begrenzter Kapazität)."""
    df = pd.DataFrame({"y": y, "s": score, "m": month})
    top = df.sort_values("s", ascending=False).groupby("m", sort=False).head(k)
    return float(top.groupby("m")["y"].mean().mean())


def metrics(y, score, month) -> dict:
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    return {
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "p_at_100": precision_at_k(y, score, month, 100),
    }


def evaluate_test(panel: pd.DataFrame, test: pd.Series, score: np.ndarray, label: str) -> dict:
    """Metriken im Testzeitraum je Population. score gehört zu den Zeilen panel[test]."""
    month = panel.loc[test, "month"].astype(str).to_numpy()
    y = panel.loc[test, label].to_numpy()
    out = {}
    for pop, pm in populations(panel).items():
        sel = pm[test].to_numpy()
        out[pop] = metrics(y[sel], score[sel], month[sel])
        print(f"    [{pop}] PR-AUC {out[pop]['pr_auc']:.4f}, ROC-AUC {out[pop]['roc_auc']:.3f}, "
              f"p@100 {out[pop]['p_at_100']:.3f} (Basisrate {out[pop]['base_rate']:.2%})")
    return out


def save_predictions(panel: pd.DataFrame, mask: pd.Series, score: np.ndarray, model: str, h: int) -> None:
    """Speichert Test-Vorhersagen pro Modell, damit spätere Modelle (M1–M3) und die
    Fehleranalyse dieselben Zeilen vergleichen können."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = panel.loc[mask, KEYS + [f"label_h{h}", "n_12m"]].copy()
    out["score"] = score
    out.to_parquet(PRED_DIR / f"{model}_h{h}.parquet", index=False)
