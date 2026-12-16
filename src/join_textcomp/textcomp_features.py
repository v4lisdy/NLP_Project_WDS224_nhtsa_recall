"""Panel-Features aus der Text-Komponente (component_classifier.py).

Eine Beschwerde zählt für Komponente c, wenn der Halter c angegeben hat ODER der Text-
Klassifikator (TF-IDF, die bessere Variante) p_c >= Schwelle liefert (Schwelle aus
results/component_classifier.json).
Pro Panelzeile (Zelle, t), nur aus Monaten < t:
  nt_3m/6m/12m   Beschwerden der Zelle nach erweiterter Zuordnung (Halter oder Text)
  nx_6m          davon nur über den Text zugeordnet (Halter hat c nicht angegeben)
  psum_6m        Summe von p_c über alle Beschwerden des Fahrzeugs (weiche Zählung,
                 inkl. Beschwerden ohne Komponente)

Zusätzlich wird gemessen, wie stark sich die Join-Lücke schließt: Anteil der Rückruf-
Ereignisse ohne Beschwerde in den 12 Monaten davor, mit Halter- vs. erweiterter Zuordnung.

Ausgabe: data/processed/textcomp_features_tfidf.parquet (Zeilen = Reihenfolge von panel.parquet),
         Join-Lücke in results/component_classifier.json
Aufruf (aus src/):  python -m join_textcomp.textcomp_features   (nach component_classifier)
"""
import json

import numpy as np
import pandas as pd

from config import COMPLAINTS_CLEAN, EVENTS_PARQUET, PANEL_PARQUET, PROCESSED
from data_prep.build_panel import lagged_window
from evaluation import RESULTS
from join_textcomp.component_classifier import pred_path
from taxonomy import LABEL_GROUPS

VEHICLE = ["MAKETXT", "MODEL_KEY", "YEARTXT"]
CELL = VEHICLE + ["COMP"]
FEATURES = ["nt_3m", "nt_6m", "nt_12m", "nx_6m", "psum_6m"]
METHOD = "tfidf"
FEATURE_PATH = PROCESSED / f"textcomp_features_{METHOD}.parquet"


def assignments(method: str) -> pd.DataFrame:
    """Lange Tabelle Beschwerde x Komponente mit owner/text-Flag und p."""
    thr = json.loads((RESULTS / "component_classifier.json").read_text())[method]["threshold"]
    P = pd.read_parquet(pred_path(method))
    c = pd.read_parquet(COMPLAINTS_CLEAN, columns=VEHICLE + ["ODINO", "COMP", "month"])
    owner = c[c["COMP"].isin(LABEL_GROUPS)][["ODINO", "COMP"]].drop_duplicates().assign(owner=True)
    long = P.melt(id_vars="ODINO", value_vars=[f"p_{g}" for g in LABEL_GROUPS], var_name="COMP", value_name="p")
    long["COMP"] = long["COMP"].str[2:]
    long = long.merge(owner, on=["ODINO", "COMP"], how="left")
    long["owner"] = long["owner"].fillna(False).astype(bool)
    long["text"] = long["p"] >= thr
    meta = c.drop_duplicates("ODINO")[VEHICLE + ["ODINO", "month"]]
    print(f"Schwelle {thr}: Zuordnungen Halter {long['owner'].sum():,}, Text {long['text'].sum():,}, "
          f"nur Text {(long['text'] & ~long['owner']).sum():,}")
    return long.merge(meta, on="ODINO")


def build(method: str) -> pd.DataFrame:
    a = assignments(method)
    a["n_t"] = (a["owner"] | a["text"]).astype(np.int32)
    a["n_x"] = (a["text"] & ~a["owner"]).astype(np.int32)
    monthly = a.groupby(CELL + ["month"])[["n_t", "n_x", "p"]].sum().reset_index()

    p = pd.read_parquet(PANEL_PARQUET, columns=CELL + ["month", "n_12m"])
    p = p.merge(monthly, on=CELL + ["month"], how="left")
    p[["n_t", "n_x", "p"]] = p[["n_t", "n_x", "p"]].fillna(0)
    p["_cell"] = p.groupby(CELL, sort=False).ngroup()
    assert (p["_cell"].diff().fillna(0) >= 0).all() and \
        (p.groupby("_cell")["month"].diff().dropna().apply(lambda d: d.n) == 1).all(), "Panel nicht nach Zelle/Monat sortiert"

    for k in (3, 6, 12):
        p[f"nt_{k}m"] = lagged_window(p, "n_t", k)
    p["nx_6m"] = lagged_window(p, "n_x", 6)
    p["psum_6m"] = lagged_window(p, "p", 6)
    assert (p["nt_12m"] >= p["n_12m"]).all(), "erweiterte Zählung kleiner als Halter-Zählung"
    return p


def join_gap(p: pd.DataFrame) -> dict:
    """Rückruf-Ereignisse: Beschwerden in R-12..R-1 (= Panelzeile im Monat R)."""
    e = pd.read_parquet(EVENTS_PARQUET, columns=CELL + ["campaign", "month"])
    e = e.merge(p[CELL + ["month", "n_12m", "nt_12m"]], on=CELL + ["month"])
    out = {}
    for name, sub in [("alle", e), ("test_2023_06_bis_2025_12", e[(e["month"] >= pd.Period("2023-06", "M"))
                                                                  & (e["month"] <= pd.Period("2025-12", "M"))])]:
        bins = [-1, 0, 4, 19, np.inf]
        lab = ["0", "1-4", "5-19", "20+"]
        out[name] = {
            "n": len(sub),
            "halter": pd.cut(sub["n_12m"], bins, labels=lab).value_counts(normalize=True).reindex(lab).round(3).to_dict(),
            "erweitert": pd.cut(sub["nt_12m"], bins, labels=lab).value_counts(normalize=True).reindex(lab).round(3).to_dict(),
            "aus_0_wird_mind_1": round(float(((sub["n_12m"] == 0) & (sub["nt_12m"] > 0)).sum() / max((sub["n_12m"] == 0).sum(), 1)), 3),
        }
    return out


def main() -> None:
    p = build(METHOD)
    p[FEATURES].astype(np.float32).to_parquet(FEATURE_PATH, index=False)
    gap = join_gap(p)
    res_path = RESULTS / "component_classifier.json"
    res = json.loads(res_path.read_text())
    res[METHOD]["join_gap"] = gap
    res_path.write_text(json.dumps(res, indent=2))
    for name, g in gap.items():
        print(f"\n[{name}] n = {g['n']:,} Ereignisse, Beschwerden in den 12 Monaten davor")
        print(pd.DataFrame({"Halter": g["halter"], "Halter oder Text": g["erweitert"]}).T.to_string())
        print(f"Ereignisse mit 0 -> mindestens 1 Beschwerde: {g['aus_0_wird_mind_1']:.1%}")


if __name__ == "__main__":
    main()
