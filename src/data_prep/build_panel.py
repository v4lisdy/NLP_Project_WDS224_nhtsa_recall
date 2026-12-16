"""Baut aus Beschwerden + Rückrufen das monatliche Panel mit Labels.

Analyseeinheit: (Fahrzeug, kanonische Komponente, Monat t)
  Fahrzeug  = (MAKETXT, MODEL_KEY, YEARTXT), MODEL_KEY nach Alias-Harmonisierung
  Features  = nur Beschwerden aus Monaten < t (Stand: Monatsanfang von t)
  label_hH  = 1, wenn ein Fahrzeug-Rückruf (Kampagne mit "V") dieser Komponente
              in den Monaten t .. t+H-1 angekündigt wird; NaN, wenn das Fenster
              über DATA_CUTOFF hinausgeht.

Ausgaben (data/processed/):
  complaints_clean.parquet  eine Zeile pro Beschwerde x Komponente, mit maskiertem Text
  recall_events.parquet     eine Zeile pro Fahrzeug x Komponente x Kampagne
  panel.parquet             das Panel

Aufruf (aus src/):  python -m data_prep.build_panel   (vorher load_complaints, fetch_recalls, harmonize)
"""
import re

import numpy as np
import pandas as pd

from config import (
    ALIASES_CSV, COMPLAINTS_CLEAN, COMPLAINTS_PARQUET, DATA_CUTOFF, EVENTS_PARQUET,
    HORIZONS, PANEL_PARQUET, PROCESSED, RECALLS_PARQUET, VEHICLES_PARQUET,
)
from data_prep.fetch_recalls import fetch, to_frame
from taxonomy import LABEL_GROUPS, to_canonical

VEHICLE = ["MAKETXT", "MODEL_KEY", "YEARTXT"]
CELL = VEHICLE + ["COMP"]

# Begriffe, die einen (früheren) Rückruf verraten. Werden durch [MASK] ersetzt.
MASK_PATTERNS = [
    r"\brecall(?:s|ed|ing)?\b",
    r"\b\d{2}\s?[VEC]-?\d{3}(?:-?000)?\b",              # NHTSA-Kampagnennummer, z. B. 20V314000
    r"\b(?:PE|EA|DP|RQ|AQ)\s?\d{2}-?\d{3}\b",            # NHTSA-Untersuchungen
    r"\b(?:technical\s+)?service\s+bulletins?\b",
    r"\bTSBs?\b",
    r"\b\d{2}[A-QS-Z]\d{2}\b",                            # Hersteller-Codes, z. B. Ford 21S16 (ohne R: 10R80 = Getriebe)
    r"\bcampaign(?:s)?\b",
]
MASK_RE = re.compile("|".join(MASK_PATTERNS), flags=re.IGNORECASE)


def mask_text(s: pd.Series) -> pd.Series:
    return s.fillna("").str.replace(MASK_RE, "[MASK]", regex=True)


def load_aliases() -> dict:
    a = pd.read_csv(ALIASES_CSV).dropna(subset=["MODEL_KEY"])
    return {(r.MAKETXT, r.MODELTXT, r.YEARTXT): r.MODEL_KEY for r in a.itertuples()}


def apply_alias(df: pd.DataFrame, aliases: dict) -> pd.Series:
    keys = list(zip(df["MAKETXT"], df["MODELTXT"], df["YEARTXT"]))
    return pd.Series([aliases.get(k, m) for k, m in zip(keys, df["MODELTXT"])], index=df.index)


def build_complaints(aliases: dict) -> pd.DataFrame:
    vehicles = pd.read_parquet(VEHICLES_PARQUET).query("in_scope")
    c = pd.read_parquet(COMPLAINTS_PARQUET)
    c = c.merge(vehicles[["MAKETXT", "MODELTXT", "YEARTXT"]], on=["MAKETXT", "MODELTXT", "YEARTXT"])
    c["MODEL_KEY"] = apply_alias(c, aliases)
    c["COMP"] = to_canonical(c["COMPONENT_GROUP"])
    c["month"] = c["LDATE"].dt.to_period("M")
    c["text_masked"] = mask_text(c["CDESCR"])
    c["n_masked"] = c["text_masked"].str.count(r"\[MASK\]")
    c["injury"] = c["INJURED"].fillna(0).gt(0) | c["DEATHS"].fillna(0).gt(0)
    c = c.drop_duplicates(["ODINO", "COMP"])
    # Beschwerden vor Panelbeginn (Juli MY-1) sind unplausibel (Fahrzeug noch nicht
    # auf dem Markt, vermutlich falsches Model Year) -> raus (89 Stück)
    start = pd.PeriodIndex([pd.Period(f"{y - 1}-07", "M") for y in c["YEARTXT"]])
    c = c[c["month"] >= start]
    return c[["ODINO", *VEHICLE, "MODELTXT", "COMP", "COMPDESC", "LDATE", "month",
              "CRASH", "FIRE", "injury", "CDESCR", "text_masked", "n_masked"]]


def build_events(aliases: dict) -> pd.DataFrame:
    r = pd.read_parquet(RECALLS_PARQUET)
    # Rückrufe der Alias-Basismodelle (aus dem API-Cache) ergänzen
    extra = [fetch(make, model_key, year) for (make, _, year), model_key in aliases.items()]
    r = pd.concat([r, to_frame(extra)], ignore_index=True)
    r = r[r["campaign"].str.contains("V", na=False)].dropna(subset=["report_date"])
    r = r.rename(columns={"MODELTXT": "MODEL_KEY"})
    r["COMP"] = to_canonical(r["COMPONENT_GROUP"])
    r["month"] = r["report_date"].dt.to_period("M")
    return r.drop_duplicates(CELL + ["campaign"])[CELL + ["campaign", "report_date", "month", "component", "summary"]]


def monthly_counts(c: pd.DataFrame) -> pd.DataFrame:
    return c.groupby(CELL + ["month"]).agg(
        n=("ODINO", "nunique"), n_crash=("CRASH", "sum"), n_fire=("FIRE", "sum"),
        n_injury=("injury", "sum"),
    ).reset_index()


def build_grid(c: pd.DataFrame) -> pd.DataFrame:
    """Alle Monate von Juli (MY-1) bis DATA_CUTOFF für jedes Fahrzeug x LABEL_GROUPS."""
    vehicles = c[VEHICLE].drop_duplicates()
    end = pd.Period(DATA_CUTOFF, "M")
    parts = []
    for year, vs in vehicles.groupby("YEARTXT"):
        months = pd.period_range(pd.Period(f"{year - 1}-07", "M"), end, freq="M")
        idx = pd.MultiIndex.from_product(
            [vs.index, LABEL_GROUPS, months], names=["_v", "COMP", "month"]
        ).to_frame(index=False)
        parts.append(idx.merge(vs, left_on="_v", right_index=True).drop(columns="_v"))
    return pd.concat(parts, ignore_index=True)


def lagged_window(g, col: str, k: int) -> pd.Series:
    """Summe von col über die k Monate VOR t (t selbst nicht enthalten)."""
    cum = g.groupby("_cell")[col].cumsum()
    return cum.groupby(g["_cell"]).shift(1).fillna(0) - cum.groupby(g["_cell"]).shift(k + 1).fillna(0)


def build_panel(c: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    p = build_grid(c)
    p = p.merge(monthly_counts(c), on=CELL + ["month"], how="left")
    for col in ["n", "n_crash", "n_fire", "n_injury"]:
        p[col] = p[col].fillna(0).astype(np.int32)

    rec = events.groupby(CELL + ["month"]).size().rename("n_recalls").reset_index()
    p = p.merge(rec, on=CELL + ["month"], how="left")
    p["n_recalls"] = p["n_recalls"].fillna(0).astype(np.int16)

    p = p.sort_values(CELL + ["month"]).reset_index(drop=True)
    p["_cell"] = p.groupby(CELL, sort=False).ngroup()

    # Features: nur Vergangenheit
    for k in (1, 3, 6, 12):
        p[f"n_{k}m"] = lagged_window(p, "n", k)
    for col in ["n_crash", "n_fire", "n_injury"]:
        p[f"{col}_6m"] = lagged_window(p, col, 6)
    p["n_total_before"] = p.groupby("_cell")["n"].cumsum() - p["n"]

    # Alle Komponenten des Fahrzeugs (Volumen-Kontrolle)
    veh = p.groupby(VEHICLE + ["month"])["n"].sum().rename("veh_n").reset_index()
    veh = veh.sort_values(VEHICLE + ["month"])
    veh["_cell"] = veh.groupby(VEHICLE, sort=False).ngroup()
    veh["veh_n_6m"] = lagged_window(veh, "veh_n", 6)
    p = p.merge(veh[VEHICLE + ["month", "veh_n_6m"]], on=VEHICLE + ["month"], how="left")
    p = p.sort_values(["_cell", "month"]).reset_index(drop=True)

    # Frühere Rückrufe derselben Komponente (vor t)
    rc = p.groupby("_cell")["n_recalls"].cumsum()
    p["n_prior_recalls"] = (rc - p["n_recalls"]).astype(np.int16)
    last = p["month"].where(p["n_recalls"] > 0)
    last = last.groupby(p["_cell"]).shift(1).groupby(p["_cell"]).ffill()
    p["months_since_recall"] = [
        (m - l).n if isinstance(l, pd.Period) else np.nan for m, l in zip(p["month"], last)
    ]
    p["vehicle_age_m"] = [(m - pd.Period(f"{y}-01", "M")).n for m, y in zip(p["month"], p["YEARTXT"])]

    # Labels: Rückruf in t .. t+H-1. Am Ende des Panels unvollständig -> NaN
    for h in HORIZONS:
        fut = rc.groupby(p["_cell"]).shift(-(h - 1)) - (rc - p["n_recalls"])
        p[f"label_h{h}"] = (fut > 0).astype("float32").where(fut.notna())

    return p.drop(columns=["_cell"])


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    aliases = load_aliases()

    c = build_complaints(aliases)
    c.to_parquet(COMPLAINTS_CLEAN, index=False)
    print(f"Beschwerden (Beschwerde x Komponente): {len(c):,}, Fahrzeuge: {c[VEHICLE].drop_duplicates().shape[0]:,}")
    print(f"  mit mind. einem [MASK]: {(c['n_masked'] > 0).mean():.1%}")

    events = build_events(aliases)
    events = events.merge(c[VEHICLE].drop_duplicates(), on=VEHICLE)
    events.to_parquet(EVENTS_PARQUET, index=False)
    print(f"Rückruf-Ereignisse (Fahrzeug x Komponente x Kampagne): {len(events):,}, "
          f"davon in LABEL_GROUPS: {events['COMP'].isin(LABEL_GROUPS).mean():.1%}")

    panel = build_panel(c, events)
    panel.to_parquet(PANEL_PARQUET, index=False)
    print(f"Panel: {len(panel):,} Zeilen")
    for h in HORIZONS:
        col = f"label_h{h}"
        print(f"  {col}: Basisrate {panel[col].mean():.2%}, gelabelte Zeilen {panel[col].notna().sum():,}")


if __name__ == "__main__":
    main()
