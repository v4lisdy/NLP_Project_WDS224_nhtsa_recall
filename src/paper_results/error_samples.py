"""Route C, manuelle Fehleranalyse: Stichproben ziehen und die von Hand vergebenen Kategorien auszählen.

Für jede Methode (M0 counts, M1 TF-IDF, M2 embeddings, M3 LLM) je 50 verpasste Rückrufe (FN) und
50 Fehlalarme (FP), H = 6, Top-100 pro Monat wie in error_analysis.py.

Koordinierte Stichprobe: Jedes Ereignis bzw. jede Zelle bekommt einmal eine Zufallszahl (Seed 42).
Pro Methode werden die 50 Fehler mit den kleinsten Zahlen gezogen. Jede Methodenstichprobe ist damit
eine einfache Zufallsstichprobe ihrer eigenen Fehler, aber die Stichproben überlappen maximal, und
derselbe Fall wird nur einmal gelesen (zusammen 139 Fälle).

FN:  Ereignisse 2023-06..2025-12, die die Methode verpasst und zu deren Zelle es in den 12 Monaten vor
     der Ankündigung mindestens eine Beschwerde gibt (ohne Beschwerde gibt es nichts zu lesen).
FP:  Zellen, die die Methode in mindestens einem Testmonat in den Top-100 hat, ohne Rückruf in t..t+5.
     Referenzmonat = erster solcher Monat der Methode.
Dazu alle Ereignisse, die nur ein Textmodell oder nur M0 findet (Unterschiede, 74 Fälle).

Kategorien (von Hand vergeben, eine pro Fall):
  FN1 Defekt steht schon in den Beschwerden   FN2 nur alter Rückruf     FN3 andere Defekte der Komponente
  FN4 für Halter nicht bemerkbar               FN5 zu wenig Information
  FP1 nur Metadaten (<= 2 Beschwerden)         FP2 Welle nach Rückruf    FP3 Rückruf knapp daneben
  FP4 echtes Problem ohne Rückruf              FP5 heterogene Beschwerden
  D1 Textsignal   D2 Welle eines alten Rückrufs   D3 kein inhaltlicher Grund

Schritt 1 (ziehen):     schreibt results/error_analysis/faelle_{fn,fp,unterschiede}.csv mit Beschwerdetexten
                        und stichprobe_je_methode.csv. Danach jeden Fall lesen und die Kategorie in
                        results/error_analysis/kategorien.csv eintragen (Spalten fall_id, kategorie).
Schritt 2 (auswerten):  zählt die Kategorien je Methode (Tabelle im Paper) → route_c_auswertung.csv.

Aufruf (aus src/, nach error_analysis):
  python -m paper_results.error_samples
  python -m paper_results.error_samples --auswerten
"""
import argparse

import numpy as np
import pandas as pd

from config import COMPLAINTS_CLEAN, EVENTS_PARQUET
from evaluation import RESULTS

OUT = RESULTS / "error_analysis"
CELL = ["MAKETXT", "MODEL_KEY", "YEARTXT", "COMP"]
MODELS = {"m0_logreg": "M0 counts", "m1_tfidf": "M1 TF-IDF", "m2_full": "M2 embeddings", "m3_llm": "M3 LLM"}
N, SEED = 50, 42
N_TEXTS, TEXT_LEN = 6, 450


def m_int(per) -> np.ndarray:
    per = pd.PeriodIndex(per, freq="M")
    return per.year * 12 + per.month - 1


def coordinated(pool: pd.DataFrame, keys: list[str], key_table: pd.DataFrame) -> pd.DataFrame:
    """Die N Fälle der Methode mit den kleinsten Zufallszahlen."""
    return pool.merge(key_table, on=keys, how="left").nsmallest(N, "zufall")


def texts(c_by_cell: dict, cell: tuple, lo: int, hi: int) -> tuple[int, str]:
    """Beschwerden der Zelle in den Monaten lo..hi-1: Anzahl und die neuesten N_TEXTS als Auszug."""
    g = c_by_cell.get(cell)
    if g is None:
        return 0, "(keine Beschwerden)"
    t = g[(g["m"] >= lo) & (g["m"] < hi)].sort_values("m", ascending=False)
    excerpt = "\n\n".join(f"[{r.month}] {str(r.CDESCR)[:TEXT_LEN]}" for r in t.head(N_TEXTS).itertuples())
    return len(t), excerpt or "(keine Beschwerden)"


def last_recall(rec: pd.DataFrame, cell: tuple, before: int) -> str:
    """Letzter Rückruf der Zelle vor dem Referenzmonat (hilft bei FP2)."""
    r = rec[(rec[CELL] == pd.Series(cell, index=CELL)).all(axis=1) & (rec["R"] < before)].sort_values("R")
    if r.empty:
        return "keiner"
    x = r.iloc[-1]
    return f"{x.campaign} ({x.month}, vor {before - x.R} Mon.): {str(x.summary)[:300]}"


def draw() -> None:
    ev = pd.read_csv(OUT / "events.csv")
    ev["R"] = ev["R"].astype(int)
    rec = pd.read_parquet(EVENTS_PARQUET)
    rec["R"] = m_int(rec["month"])
    c = pd.read_parquet(COMPLAINTS_CLEAN, columns=CELL + ["ODINO", "month", "CDESCR"])
    c["m"] = m_int(c["month"])
    c = c[c["m"] >= m_int(pd.Series(["2021-06"]))[0]]          # 12 Monate vor dem frühesten Referenzmonat
    c_by_cell = {k: g for k, g in c.groupby(CELL)}
    rng = np.random.default_rng(SEED)

    # FN: verpasste Rückruf-Ereignisse
    ev_keys = ev[CELL + ["campaign"]].drop_duplicates().assign(zufall=lambda d: rng.random(len(d)))
    fn_member = {m: coordinated(ev[~ev[f"hit_{m}"] & (ev["n_comp_12m"] > 0)], CELL + ["campaign"], ev_keys)
                 [CELL + ["campaign"]] for m in MODELS}
    fn = (pd.concat(fn_member.values()).drop_duplicates()
          .merge(ev, on=CELL + ["campaign"]).merge(ev_keys, on=CELL + ["campaign"])
          .sort_values("zufall").reset_index(drop=True))
    fn["fall_id"] = [f"FN{i + 1:03d}" for i in range(len(fn))]
    fn[["n_beschwerden_12m", "beschwerden_auszug"]] = [texts(c_by_cell, tuple(r[CELL]), r.R - 12, r.R)
                                                       for _, r in fn.iterrows()]

    # FP: Top-100-Zellen ohne Rückruf
    fp_all = {}
    for m in MODELS:
        f = pd.read_csv(OUT / f"fp_{m}.csv").sort_values("m")
        fp_all[m] = f.drop_duplicates(CELL)[CELL + ["m", "n_12m", "fp_kategorie"]]
    cell_keys = pd.concat(fp_all.values())[CELL].drop_duplicates()
    cell_keys = cell_keys.assign(zufall=rng.random(len(cell_keys)))
    fp_member = {m: coordinated(f, CELL, cell_keys)[CELL + ["m"]] for m, f in fp_all.items()}
    fp = pd.concat([fp_member[m].merge(fp_all[m], on=CELL + ["m"]) for m in MODELS]).drop_duplicates(CELL + ["m"])
    fp = fp.merge(cell_keys, on=CELL).sort_values(["zufall", "m"]).reset_index(drop=True)
    fp["fall_id"] = [f"FP{i + 1:03d}" for i in range(len(fp))]
    fp["month"] = [str(pd.Period(year=int(x) // 12, month=int(x) % 12 + 1, freq="M")) for x in fp["m"]]
    fp[["n_beschwerden_12m", "beschwerden_auszug"]] = [texts(c_by_cell, tuple(r[CELL]), r.m - 12, r.m)
                                                       for _, r in fp.iterrows()]
    fp["letzter_rueckruf_zelle"] = [last_recall(rec, tuple(r[CELL]), r.m) for _, r in fp.iterrows()]

    # Unterschiede: Ereignisse, die nur ein Textmodell oder nur M0 findet
    diff = []
    for tm in ["m1_tfidf", "m2_full", "m3_llm"]:
        for a, b in ((tm, "m0_logreg"), ("m0_logreg", tm)):
            diff.append(ev[ev[f"hit_{a}"] & ~ev[f"hit_{b}"]].assign(vergleich=f"{MODELS[tm]} vs. M0", findet_nur=MODELS[a]))
    diff = pd.concat(diff).reset_index(drop=True)
    diff["fall_id"] = [f"D{i + 1:03d}" for i in range(len(diff))]
    diff[["n_beschwerden_12m", "beschwerden_auszug"]] = [texts(c_by_cell, tuple(r[CELL]), r.R - 12, r.R)
                                                         for _, r in diff.iterrows()]

    member = pd.concat(
        [fn_member[m].merge(fn[CELL + ["campaign", "fall_id"]], on=CELL + ["campaign"]).assign(methode=MODELS[m], typ="FN")
         for m in MODELS]
        + [fp_member[m].merge(fp[CELL + ["m", "fall_id"]], on=CELL + ["m"]).assign(methode=MODELS[m], typ="FP")
           for m in MODELS])[["methode", "typ", "fall_id"]]

    for name, df in (("fn", fn), ("fp", fp), ("unterschiede", diff)):
        df.drop(columns=["zufall"], errors="ignore").to_csv(OUT / f"faelle_{name}.csv", index=False)
    member.to_csv(OUT / "stichprobe_je_methode.csv", index=False)
    print(f"FN-Fälle {len(fn)}, FP-Fälle {len(fp)}, Unterschiede {len(diff)} -> {OUT}")


def evaluate() -> None:
    k = pd.read_csv(OUT / "kategorien.csv")[["fall_id", "kategorie"]]
    member = pd.read_csv(OUT / "stichprobe_je_methode.csv").merge(k, on="fall_id", how="left")
    assert member["kategorie"].notna().all(), "nicht alle Fälle kategorisiert"
    tab = member.pivot_table(index=["typ", "kategorie"], columns="methode", values="fall_id",
                             aggfunc="count", fill_value=0)[list(MODELS.values())]
    tab.to_csv(OUT / "route_c_auswertung.csv")
    print(tab.to_string())

    diff = pd.read_csv(OUT / "faelle_unterschiede.csv").merge(k, on="fall_id", how="left")
    print("\nEreignisse, die nur eine Methode findet:")
    print(pd.crosstab([diff["vergleich"], diff["findet_nur"]], diff["kategorie"]).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--auswerten", action="store_true", help="Kategorien aus kategorien.csv auszählen")
    if ap.parse_args().auswerten:
        evaluate()
    else:
        draw()
