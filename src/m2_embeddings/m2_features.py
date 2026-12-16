"""M2-Features aus Satz-Embeddings: messen Häufung statt Inhalt.

Für jede Panelzeile (Zelle, t) mit Beschwerden im Fenster t-6 .. t-1:
  cohesion     mittlere paarweise Kosinus-Ähnlichkeit der Beschwerden im Fenster.
               Bei normierten Vektoren gilt: (|Summe|² - n) / (n (n-1)), also ohne Paarbildung.
               "Beschreiben die Leute dasselbe Problem?"
  novelty      1 - cos(Fenster-Summe, Summe aller früheren Beschwerden der Zelle bis t-7).
               "Ist das ein neues Fehlerbild für dieses Fahrzeug?"
  rsim_mean/max  Ähnlichkeit der Beschwerden zu Rückruf-Beschreibungen derselben
               Komponente, die VOR der Beschwerde angekündigt wurden und ein ANDERES
               Fahrzeug betreffen. "Ähnelt das einem Defekt, der anderswo schon zum
               Rückruf geführt hat?"
  pc_0..31     PCA des mittleren Embeddings (Inhalt, analog zu M1). PCA nur auf Trainingsmonaten gefittet.
Zeilen ohne Beschwerden: alles 0, Indikatoren has_pairs/has_history = 0.

Ausgabe: data/processed/m2_features.parquet (Zeilen = Reihenfolge von panel.parquet)
Aufruf (aus src/):  python -m m2_embeddings.m2_features   (nach embed)
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA

from config import COMPLAINTS_CLEAN, EMB_DIR, EVENTS_PARQUET, PANEL_PARQUET, PROCESSED
from evaluation import SPLITS
from taxonomy import LABEL_GROUPS

WINDOW = 6
N_PCS = 32
VEHICLE = ["MAKETXT", "MODEL_KEY", "YEARTXT"]
CELL = VEHICLE + ["COMP"]
M2_PATH = PROCESSED / "m2_features.parquet"


def load_complaints():
    c = pd.read_parquet(COMPLAINTS_CLEAN, columns=CELL + ["ODINO", "month"])
    c = c[c["COMP"].isin(LABEL_GROUPS)].reset_index(drop=True)
    idx = pd.read_parquet(EMB_DIR / "complaints_index.parquet")
    pos = pd.Series(np.arange(len(idx)), index=idx["ODINO"])
    c["emb_row"] = pos.loc[c["ODINO"]].to_numpy()
    c["m"] = c["month"].apply(lambda p: p.year * 12 + p.month - 1).to_numpy()
    return c


def recall_similarity(c: pd.DataFrame, E: np.ndarray) -> np.ndarray:
    """Max. Ähnlichkeit jeder Beschwerde zu früheren Rückrufen derselben Komponente
    an anderen Fahrzeugen. -1 -> kein passender Rückruf vorhanden (wird zu 0)."""
    R = np.load(EMB_DIR / "recalls.npy")
    ridx = pd.read_parquet(EMB_DIR / "recalls_index.parquet")
    r_m = (ridx["report_date"].dt.year * 12 + ridx["report_date"].dt.month - 1).to_numpy()
    r_comp = ridx["COMP"].to_numpy()

    # Welche Kampagnen betreffen welches Fahrzeug? (diese werden ausgeschlossen)
    ev = pd.read_parquet(EVENTS_PARQUET, columns=VEHICLE + ["campaign"])
    veh = c[VEHICLE].drop_duplicates().reset_index(drop=True)
    veh["veh_id"] = np.arange(len(veh))
    camp_pos = pd.Series(np.arange(len(ridx)), index=ridx["campaign"])
    ev = ev.merge(veh, on=VEHICLE)
    own = np.zeros((len(veh), len(ridx)), dtype=bool)
    own[ev["veh_id"].to_numpy(), camp_pos.loc[ev["campaign"]].to_numpy()] = True
    c_veh = c.merge(veh, on=VEHICLE, how="left")["veh_id"].to_numpy()

    out = np.empty(len(c), dtype=np.float32)
    comp = c["COMP"].to_numpy()
    for s in range(0, len(c), 20_000):
        sl = slice(s, s + 20_000)
        sims = E[c["emb_row"].to_numpy()[sl]] @ R.T
        ok = (r_m[None, :] < c["m"].to_numpy()[sl, None]) & (r_comp[None, :] == comp[sl, None]) & ~own[c_veh[sl]]
        sims[~ok] = -1.0
        out[sl] = sims.max(axis=1)
    return out


def main() -> None:
    E = np.load(EMB_DIR / "complaints.npy")
    c = load_complaints()
    c["rsim"] = recall_similarity(c, E)
    has_r = c["rsim"] > -1
    print(f"Beschwerden mit früherem Vergleichs-Rückruf: {has_r.mean():.1%}, rsim Median {c.loc[has_r, 'rsim'].median():.3f}")
    c["rsim"] = c["rsim"].clip(lower=0)

    # Zellmonate: Anzahl, Embedding-Summe, rsim-Summe/-Max
    cm = c.groupby(CELL + ["m"], sort=True).agg(n=("ODINO", "size"), rsim_sum=("rsim", "sum"),
                                                 rsim_max=("rsim", "max")).reset_index()
    cm["cm_id"] = np.arange(len(cm))
    c = c.merge(cm[CELL + ["m", "cm_id"]], on=CELL + ["m"])
    G = sp.csr_matrix((np.ones(len(c), np.float32), (c["cm_id"], np.arange(len(c)))), shape=(len(cm), len(c)))
    cm_sum = np.asarray(G @ E[c["emb_row"].to_numpy()], dtype=np.float32)        # (n_cm, 384)

    # Historie bis einschließlich Zellmonat: kumulierte Summe je Zelle
    cum = cm_sum.copy()
    cell_id = cm.groupby(CELL, sort=False).ngroup().to_numpy()
    for i in range(1, len(cm)):
        if cell_id[i] == cell_id[i - 1]:
            cum[i] += cum[i - 1]

    panel = pd.read_parquet(PANEL_PARQUET, columns=CELL + ["month"])
    panel["m"] = panel["month"].apply(lambda p: p.year * 12 + p.month - 1)
    panel["row"] = np.arange(len(panel))

    # Fenster t-6 .. t-1
    contrib = pd.concat([cm[CELL + ["m", "cm_id"]].assign(m=cm["m"] + k) for k in range(1, WINDOW + 1)])
    contrib = contrib.merge(panel[CELL + ["m", "row"]], on=CELL + ["m"])
    rows = np.sort(contrib["row"].unique())
    rpos = pd.Series(np.arange(len(rows)), index=rows)
    A = sp.csr_matrix((np.ones(len(contrib), np.float32), (rpos.loc[contrib["row"]].to_numpy(), contrib["cm_id"])),
                      shape=(len(rows), len(cm)))
    n_w = np.asarray(A @ cm["n"].to_numpy(np.float32)).ravel()
    S = np.asarray(A @ cm_sum, dtype=np.float32)
    rsim_sum = np.asarray(A @ cm["rsim_sum"].to_numpy(np.float32)).ravel()
    contrib["rsim_max"] = cm["rsim_max"].to_numpy()[contrib["cm_id"]]
    rsim_max = contrib.groupby("row")["rsim_max"].max().loc[rows].to_numpy()

    sq = (S * S).sum(axis=1)
    cohesion = np.where(n_w >= 2, (sq - n_w) / np.maximum(n_w * (n_w - 1), 1), 0.0)

    # Historie bis t-7: letzter Zellmonat mit m <= t-7
    q = panel.loc[rows, CELL + ["m"]].assign(m_hist=lambda d: d["m"] - WINDOW - 1, _r=np.arange(len(rows)))
    hist = cm[CELL + ["m", "cm_id"]].rename(columns={"m": "m_hist"})
    q = pd.merge_asof(q.sort_values("m_hist"), hist.sort_values("m_hist"), on="m_hist", by=CELL,
                      direction="backward").sort_values("_r")
    has_hist = q["cm_id"].notna().to_numpy()
    H = np.zeros_like(S)
    H[has_hist] = cum[q.loc[has_hist, "cm_id"].astype(int).to_numpy()]
    norm = np.linalg.norm(S, axis=1) * np.linalg.norm(H, axis=1)
    novelty = np.where(has_hist, 1 - (S * H).sum(axis=1) / np.maximum(norm, 1e-9), 0.0)

    # Inhalt: PCA des mittleren Embeddings, nur auf Trainingsmonaten gefittet
    mean_emb = S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
    train_end = pd.Period(SPLITS["train"][1], "M")
    is_train = (panel.loc[rows, "month"] <= train_end).to_numpy()
    rng = np.random.default_rng(0)
    fit_idx = rng.choice(np.where(is_train)[0], size=min(200_000, is_train.sum()), replace=False)
    pcs = PCA(N_PCS, random_state=0).fit(mean_emb[fit_idx]).transform(mean_emb).astype(np.float32)

    out = pd.DataFrame(0.0, index=np.arange(len(panel)), dtype=np.float32,
                       columns=["cohesion", "has_pairs", "novelty", "has_history", "rsim_mean", "rsim_max",
                                *[f"pc_{i}" for i in range(N_PCS)]])
    out.loc[rows, "cohesion"] = cohesion
    out.loc[rows, "has_pairs"] = (n_w >= 2).astype(np.float32)
    out.loc[rows, "novelty"] = novelty
    out.loc[rows, "has_history"] = has_hist.astype(np.float32)
    out.loc[rows, "rsim_mean"] = rsim_sum / n_w
    out.loc[rows, "rsim_max"] = rsim_max
    out.loc[rows, [f"pc_{i}" for i in range(N_PCS)]] = pcs
    out.to_parquet(M2_PATH, index=False)
    print(f"M2-Features: {len(rows):,} Zeilen mit Text -> {M2_PATH}")
    print(out.loc[rows, ["cohesion", "novelty", "rsim_mean", "rsim_max"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
