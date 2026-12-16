"""M3-Features aus der LLM-Extraktion (llm_extract.py, Prompt v2, Nemotron Super).

Pro Panelzeile (Zelle, t), Beschwerden im Fenster t-6 .. t-1 (wie n_6m):
  n_llm_6m       Beschwerden mit LLM-Ergebnis (Nenner für die Anteile)
  n_safety_6m    davon sicherheitsrelevant (safety_risk)
  sev_sum_6m     Summe der Schwere 1-5 (-> mittlere Schwere)
  n_sev4_6m      Schwere 4: akute Gefahr beim Fahren ohne Unfall, Feuer oder Verletzung.
                 Dafür gibt es kein Kästchen im Formular; n_crash/fire/injury decken nur Schwere 5 ab.
  n_sev5_6m      Schwere 5: Unfall, Feuer oder Verletzung laut Text
  n_known_6m     known_issue: Rückruf/Bulletin erwähnt, Hersteller bestätigt das Problem
                 oder dieselbe Reparatur war schon einmal nötig
  fm_cohesion    mittlere paarweise Kosinus-Ähnlichkeit der failure_mode-Phrasen (MiniLM, wie M2),
                 "beschreiben die Halter dasselbe Fehlerbild?"; 0 bei weniger als 2 Beschwerden
Zeilen ohne Beschwerden: alles 0.

Ausgabe: data/processed/m3_features.parquet (Zeilen = Reihenfolge von panel.parquet)
Aufruf (aus src/):  python -m m3_llm.m3_features   (nach llm_extract --parse)
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from data_prep.build_panel import lagged_window
from config import COMPLAINTS_CLEAN, EMB_DIR, PANEL_PARQUET, PROCESSED
from m3_llm.llm_extract import MODEL, features_path
from taxonomy import LABEL_GROUPS

WINDOW = 6
CELL = ["MAKETXT", "MODEL_KEY", "YEARTXT", "COMP"]
COUNTS = ["n_llm", "n_safety", "sev_sum", "n_sev4", "n_sev5", "n_known"]
FEATURES = [f"{c}_6m" for c in COUNTS] + ["fm_cohesion"]
M3_PATH = PROCESSED / "m3_features.parquet"
FM_EMB = EMB_DIR / "failure_mode.npy"
FM_INDEX = EMB_DIR / "failure_mode_index.parquet"


def failure_mode_vectors(phrases: pd.Series) -> np.ndarray:
    """L2-normierter MiniLM-Vektor je Beschwerde; jede Phrase wird nur einmal eingebettet (Cache)."""
    if FM_INDEX.exists() and phrases.isin(pd.read_parquet(FM_INDEX)["phrase"]).all():
        idx, E = pd.read_parquet(FM_INDEX)["phrase"], np.load(FM_EMB)
    else:
        from embed import encode, load_model   # lädt torch nur, wenn wirklich eingebettet wird
        idx = pd.Series(phrases.unique(), name="phrase")
        print(f"bette {len(idx):,} failure_mode-Phrasen ein ...", flush=True)
        E = encode(load_model(), idx.tolist())
        np.save(FM_EMB, E)
        idx.to_frame().to_parquet(FM_INDEX, index=False)
    pos = pd.Series(np.arange(len(idx)), index=idx.to_numpy())
    return E[pos.loc[phrases.to_numpy()].to_numpy()]


def load_complaints() -> pd.DataFrame:
    """Beschwerde x Zelle mit LLM-Feldern (eine Beschwerde kann mehrere Komponenten haben)."""
    c = pd.read_parquet(COMPLAINTS_CLEAN, columns=CELL + ["ODINO", "month"])
    c = c[c["COMP"].isin(LABEL_GROUPS)].drop_duplicates(CELL + ["ODINO"])
    f = pd.read_parquet(features_path(MODEL))
    c = c.merge(f, on="ODINO", how="left")
    missing = c["severity"].isna().mean()
    print(f"{len(c):,} Beschwerde-Zellen, ohne LLM-Ergebnis: {missing:.2%}")
    c = c[c["severity"].notna()].reset_index(drop=True)
    c["n_llm"] = 1
    c["n_safety"] = c["safety_risk"].astype(int)
    c["sev_sum"] = c["severity"].astype(int)
    c["n_sev4"] = (c["severity"] == 4).astype(int)
    c["n_sev5"] = (c["severity"] == 5).astype(int)
    c["n_known"] = c["known_issue"].astype(int)
    c["phrase"] = c["failure_mode"].str.lower().str.strip()
    c["m"] = c["month"].apply(lambda p: p.year * 12 + p.month - 1)
    return c


def windowed_counts(c: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    monthly = c.groupby(CELL + ["month"])[COUNTS].sum().reset_index()
    p = p.merge(monthly, on=CELL + ["month"], how="left")
    p[COUNTS] = p[COUNTS].fillna(0)
    p["_cell"] = p.groupby(CELL, sort=False).ngroup()
    assert (p["_cell"].diff().fillna(0) >= 0).all() and \
        (p.groupby("_cell")["month"].diff().dropna().apply(lambda d: d.n) == 1).all(), "Panel nicht nach Zelle/Monat sortiert"
    out = pd.DataFrame({f"{col}_6m": lagged_window(p, col, WINDOW) for col in COUNTS})
    assert (out["n_llm_6m"] <= p["n_6m"] + 1e-6).all(), "mehr LLM-Beschwerden als n_6m"
    return out


def cohesion(c: pd.DataFrame, p: pd.DataFrame) -> np.ndarray:
    """Wie M2: Summe normierter Vektoren S im Fenster, Kohäsion = (|S|² - n) / (n (n-1))."""
    V = failure_mode_vectors(c["phrase"])
    c = c.assign(cm_id=c.groupby(CELL + ["m"], sort=True).ngroup())
    cm = c.groupby("cm_id")[CELL + ["m"]].first().reset_index()
    G = sp.csr_matrix((np.ones(len(c), np.float32), (c["cm_id"], np.arange(len(c)))), shape=(len(cm), len(c)))
    cm_sum = np.asarray(G @ V, dtype=np.float32)
    cm_n = np.asarray(G.sum(axis=1)).ravel().astype(np.float32)

    q = p[CELL + ["month"]].copy()
    q["m"] = q["month"].apply(lambda x: x.year * 12 + x.month - 1)
    q["row"] = np.arange(len(q))
    contrib = pd.concat([cm[CELL + ["m", "cm_id"]].assign(m=cm["m"] + k) for k in range(1, WINDOW + 1)])
    contrib = contrib.merge(q[CELL + ["m", "row"]], on=CELL + ["m"])
    A = sp.csr_matrix((np.ones(len(contrib), np.float32), (contrib["row"], contrib["cm_id"])), shape=(len(q), len(cm)))
    n_w = np.asarray(A @ cm_n).ravel()
    out = np.zeros(len(q), dtype=np.float32)
    rows = np.where(n_w >= 2)[0]
    for s in range(0, len(rows), 200_000):          # Blöcke, damit S nicht den Speicher sprengt
        r = rows[s:s + 200_000]
        S = A[r] @ cm_sum
        out[r] = ((S * S).sum(axis=1) - n_w[r]) / (n_w[r] * (n_w[r] - 1))
    return out


def main() -> None:
    c = load_complaints()
    p = pd.read_parquet(PANEL_PARQUET, columns=CELL + ["month", "n_6m"])
    F = windowed_counts(c, p)
    F["fm_cohesion"] = cohesion(c, p)
    F = F[FEATURES].astype(np.float32)
    F.to_parquet(M3_PATH, index=False)

    has = F["n_llm_6m"] > 0
    print(f"M3-Features: {has.sum():,} Zeilen mit Beschwerden im Fenster -> {M3_PATH}")
    print(f"n_llm_6m = n_6m in {(F['n_llm_6m'] == p['n_6m']).mean():.2%} der Zeilen")
    d = F[has]
    print(pd.DataFrame({"safety_share": d["n_safety_6m"] / d["n_llm_6m"], "sev_mean": d["sev_sum_6m"] / d["n_llm_6m"],
                        "known_share": d["n_known_6m"] / d["n_llm_6m"],
                        "fm_cohesion (n>=2)": d["fm_cohesion"].where(d["n_llm_6m"] >= 2)}).describe().round(3).to_string())


if __name__ == "__main__":
    main()
