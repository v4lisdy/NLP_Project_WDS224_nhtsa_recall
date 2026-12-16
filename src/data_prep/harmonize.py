"""Harmonisiert Modellnamen zwischen Beschwerden und Rückrufen.

Problem: Für manche Varianten (F-150 HYBRID, FUSION HYBRID, SILVERADO, ...)
liefert die Recall-API unter dem Beschwerde-Namen nichts, weil NHTSA die
Rückrufe unter dem Basismodell führt (F-150, FUSION, SILVERADO 1500, ...).

Vorgehen: Für jedes Fahrzeug im Umfang ohne Rückruf werden Kandidatennamen
nach festen Regeln erzeugt und bei der API angefragt (gecacht). Liefert ein
Kandidat Rückrufe, wird die Variante auf dieses Basismodell abgebildet
(Beschwerden werden dort zusammengeführt). Ergebnis: model_aliases.csv.

Aufruf (aus src/):  python -m data_prep.harmonize
"""
import re

import pandas as pd

from config import ALIASES_CSV, RECALLS_PARQUET, VEHICLES_PARQUET
from data_prep.fetch_recalls import fetch

SUFFIXES = [" PLUG-IN HYBRID", " HYBRID", " ENERGI", " SI", " HEV"]
# Pickups, deren Rückrufe unter der 1500er-Bezeichnung laufen
APPEND_1500 = {"SILVERADO", "SIERRA"}


def candidates(model: str) -> list[str]:
    out = []
    base = model
    for s in SUFFIXES:
        if base.endswith(s):
            base = base[: -len(s)]
    base = re.sub(r" DENALI\b", "", base).strip()
    if base != model:
        out.append(base)
    if base in APPEND_1500:
        out.append(f"{base} 1500")
    return out


def main() -> None:
    vehicles = pd.read_parquet(VEHICLES_PARQUET).query("in_scope")
    recalls = pd.read_parquet(RECALLS_PARQUET)
    has_recall = set(map(tuple, recalls[["MAKETXT", "MODELTXT", "YEARTXT"]].drop_duplicates().values))

    rows = []
    for v in vehicles.itertuples():
        if (v.MAKETXT, v.MODELTXT, v.YEARTXT) in has_recall:
            continue
        for cand in candidates(v.MODELTXT):
            data = fetch(v.MAKETXT, cand, v.YEARTXT)
            if data.get("Count", 0) > 0:
                rows.append({"MAKETXT": v.MAKETXT, "MODELTXT": v.MODELTXT, "YEARTXT": v.YEARTXT,
                             "MODEL_KEY": cand, "n_recalls_alias": data["Count"]})
                break
        else:
            rows.append({"MAKETXT": v.MAKETXT, "MODELTXT": v.MODELTXT, "YEARTXT": v.YEARTXT,
                         "MODEL_KEY": None, "n_recalls_alias": 0})

    df = pd.DataFrame(rows)
    df.to_csv(ALIASES_CSV, index=False)
    found = df["MODEL_KEY"].notna()
    print(f"{len(df)} Fahrzeuge ohne Rückruf, {found.sum()} über Alias aufgelöst -> {ALIASES_CSV}")
    print(df[found].to_string(index=False))


if __name__ == "__main__":
    main()
