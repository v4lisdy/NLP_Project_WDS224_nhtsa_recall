"""Fehleranalyse (Route C) und Vorlaufzeit auf Basis der Test-Vorhersagen (H = 6).

Sicht einer Behörde mit begrenzter Kapazität: Jeden Monat werden die k Zellen
(Fahrzeug x Komponente) mit dem höchsten Score geprüft.

Treffer:      Ein Rückruf-Ereignis (Ankündigung im Monat R) gilt als erkannt, wenn
              seine Zelle in einem Monat t in [R-5, R] unter den Top-k war.
Vorlaufzeit:  R - (erster markierter Monat), 0..5 Monate.
Ereignisse:   Ankündigung 2023-06 .. 2025-12, damit das ganze Fenster im Test liegt.

Fehlerkategorien (regelbasiert, in dieser Reihenfolge geprüft):
  Verpasst (FN):
    keine_beschwerden_fahrzeug   12 Monate vor R keine einzige Beschwerde am Fahrzeug
    nur_andere_komponente        Beschwerden am Fahrzeug, aber keine unter dieser Komponente
    wenige_beschwerden           1-4 Beschwerden zur Komponente
    zu_niedrig_gerankt           >= 5 Beschwerden, trotzdem nicht in den Top-k
  Fehlalarm (FP, Top-k-Zelle ohne Rückruf in t..t+5):
    rueckruf_kurz_davor          Rückruf derselben Zelle in t-6..t-1 (Beschwerdewelle nach Rückruf)
    rueckruf_knapp_spaeter       Rückruf derselben Zelle in t+6..t+11 (knapp außerhalb des Horizonts)
    schwesterfahrzeug            Rückruf derselben Komponente am selben Modell, anderes MY, in t..t+5
    andere_komponente            Rückruf am selben Fahrzeug, andere Komponente, in t..t+5
    kein_rueckruf                sonst (Problem ohne Rückruf)

Zusätzlich:
  Erst- vs. Folge-Rückruf   gab es in derselben Zelle schon vorher einen Rückruf?
  Persistenz                Anteil der Ereignisse, deren Zelle im Monat R-d in den Top-k war
                            (d = 0..12): zeigt, ob Markierungen neu auftauchen oder dauerhaft sind.
  Bootstrap                 Differenz der Ereignis-Trefferquote Textmodell - m0_logreg, Cluster = Fahrzeug.

Ausgabe: results/error_analysis/ (summary.json für die Abbildung in paper_figures.py, persistenz.csv,
events.csv und fp_*.csv als Grundlage der Stichproben in error_samples.py).

Aufruf (aus src/):  python -m paper_results.error_analysis   (nach allen train_*-Skripten)
"""
import json

import numpy as np
import pandas as pd

from config import COMPLAINTS_CLEAN, EVENTS_PARQUET
from evaluation import PRED_DIR, RESULTS
from taxonomy import LABEL_GROUPS

H = 6
OUT = RESULTS / "error_analysis"
VEHICLE = ["MAKETXT", "MODEL_KEY", "YEARTXT"]
CELL = VEHICLE + ["COMP"]
EVENT_RANGE = ("2023-06", "2025-12")


def m_int(per: pd.Series) -> np.ndarray:
    return per.apply(lambda p: p.year * 12 + p.month - 1).to_numpy()


def load_ranks(models: list[str]) -> pd.DataFrame:
    """Eine Tabelle: Zelle x Monat mit Score und Monatsrang je Modell."""
    base = None
    for m in models:
        p = pd.read_parquet(PRED_DIR / f"{m}_h{H}.parquet")
        if base is None:
            base = p[CELL + ["month", f"label_h{H}", "n_12m"]].copy()
            base["m"] = m_int(base["month"])
        base[f"score_{m}"] = p["score"].to_numpy()
        base[f"rank_{m}"] = base.groupby("m")[f"score_{m}"].rank(ascending=False, method="first").to_numpy()
    return base


def load_events() -> pd.DataFrame:
    e = pd.read_parquet(EVENTS_PARQUET)
    e = e[e["COMP"].isin(LABEL_GROUPS)]
    e["R"] = m_int(e["month"])
    return e


def complaint_counts(e: pd.DataFrame) -> pd.DataFrame:
    """Beschwerden in den 12 Monaten vor R: zur Komponente und am ganzen Fahrzeug (inkl. UNKNOWN)."""
    c = pd.read_parquet(COMPLAINTS_CLEAN, columns=CELL + ["ODINO", "month"])
    c["m"] = m_int(c["month"])
    keys = VEHICLE + ["campaign"]
    vm = c.merge(e[keys + ["R", "COMP"]].rename(columns={"COMP": "COMP_ev"}), on=VEHICLE)
    vm = vm[(vm["m"] >= vm["R"] - 12) & (vm["m"] < vm["R"])]
    veh_n = vm.groupby(keys)["ODINO"].nunique().rename("n_veh_12m")
    comp_n = vm[vm["COMP"] == vm["COMP_ev"]].groupby(keys)["ODINO"].nunique().rename("n_comp_12m")
    out = e[keys].join(veh_n, on=keys).join(comp_n, on=keys)
    return out[["n_veh_12m", "n_comp_12m"]].fillna(0)


def evaluate_events(ranks: pd.DataFrame, events: pd.DataFrame, models: list[str], k: int) -> pd.DataFrame:
    lo, hi = (pd.Period(x, "M").year * 12 + pd.Period(x, "M").month - 1 for x in EVENT_RANGE)
    ev = events[(events["R"] >= lo) & (events["R"] <= hi)].reset_index(drop=True)
    ev[["n_veh_12m", "n_comp_12m"]] = complaint_counts(ev).to_numpy()

    # Alle Zellmonate im Fenster [R-5, R] je Ereignis
    win = pd.concat([ev[CELL + ["R"]].assign(m=ev["R"] - d, lead=d, ev_id=ev.index) for d in range(H)])
    win = win.merge(ranks[CELL + ["m"] + [f"rank_{m}" for m in models]], on=CELL + ["m"], how="left")
    for m in models:
        hit = win[win[f"rank_{m}"] <= k]
        ev[f"hit_{m}"] = ev.index.isin(hit["ev_id"])
        ev[f"lead_{m}"] = hit.groupby("ev_id")["lead"].max().reindex(ev.index)   # frühester Treffer
        ev[f"best_rank_{m}"] = win.groupby("ev_id")[f"rank_{m}"].min().reindex(ev.index)

    # Erst- vs. Folge-Rückruf: frühere Ankündigung (anderer Monat) in derselben Zelle
    prior = ev[CELL + ["R"]].reset_index().merge(events[CELL + ["R"]], on=CELL, suffixes=("", "_p"))
    ev["n_prior_recalls"] = prior[prior["R_p"] < prior["R"]].groupby("index").size().reindex(ev.index, fill_value=0)
    ev["typ"] = np.where(ev["n_prior_recalls"] > 0, "Folge-Rückruf", "Erst-Rückruf")

    ev["fn_kategorie"] = np.select(
        [ev["n_veh_12m"] == 0, ev["n_comp_12m"] == 0, ev["n_comp_12m"] < 5],
        ["keine_beschwerden_fahrzeug", "nur_andere_komponente", "wenige_beschwerden"],
        default="zu_niedrig_gerankt")
    return ev


def false_positives(ranks: pd.DataFrame, events: pd.DataFrame, model: str, k: int) -> pd.DataFrame:
    top = ranks[(ranks[f"rank_{model}"] <= k) & (ranks[f"label_h{H}"] == 0)].copy()
    ev = events[CELL + ["R"]].rename(columns={"COMP": "COMP_e", "YEARTXT": "YEARTXT_e"})
    j = top[CELL + ["m"]].reset_index().merge(ev, on=["MAKETXT", "MODEL_KEY"])   # alle Rückrufe desselben Modells
    d = j["R"] - j["m"]
    same_veh = j["YEARTXT"] == j["YEARTXT_e"]
    same_comp = j["COMP"] == j["COMP_e"]

    def flag(cond):
        return top.index.isin(j.loc[cond, "index"])

    top["fp_kategorie"] = np.select(
        [flag(same_veh & same_comp & d.between(-6, -1)),
         flag(same_veh & same_comp & d.between(H, 11)),
         flag(~same_veh & same_comp & d.between(0, H - 1)),
         flag(same_veh & ~same_comp & d.between(0, H - 1))],
        ["rueckruf_kurz_davor", "rueckruf_knapp_spaeter", "schwesterfahrzeug", "andere_komponente"],
        default="kein_rueckruf")
    return top


def persistence(ranks: pd.DataFrame, ev: pd.DataFrame, models: list[str], k: int, d_max: int = 12) -> pd.DataFrame:
    """Anteil der Ereignisse, deren Zelle im Monat R-d unter den Top-k war. Nur Ereignisse, für die
    alle Monate R-d_max .. R im Testzeitraum liegen."""
    sub = ev[ev["R"] - d_max >= ranks["m"].min()]
    win = pd.concat([sub[CELL + ["typ"]].assign(m=sub["R"] - d, d=d) for d in range(d_max + 1)])
    win = win.merge(ranks[CELL + ["m"] + [f"rank_{m}" for m in models]], on=CELL + ["m"], how="left")
    out = {}
    for m in models:
        win[m] = win[f"rank_{m}"] <= k
        out[m] = win.groupby("d")[m].mean()
        for typ, g in win.groupby("typ"):
            out[f"{m}|{typ}"] = g.groupby("d")[m].mean()
    res = pd.DataFrame(out)
    res.attrs["n_events"] = len(sub)
    return res


def bootstrap_recall(ev: pd.DataFrame, a: str, b: str, n: int = 1000, seed: int = 0) -> dict:
    """Gepaarter Cluster-Bootstrap (Cluster = Fahrzeug) für die Differenz der Trefferquoten a - b."""
    g = ev.groupby(VEHICLE, sort=False)
    stats = g.agg(n=(f"hit_{a}", "size"), ha=(f"hit_{a}", "sum"), hb=(f"hit_{b}", "sum")).to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(stats), size=(n, len(stats)))
    s = stats[idx].sum(axis=1)
    diff = (s[:, 1] - s[:, 2]) / s[:, 0]
    point = (stats[:, 1].sum() - stats[:, 2].sum()) / stats[:, 0].sum()
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"diff": round(float(point), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}


K = 100                                                # Top-k pro Monat
MODELS = ["m0_meta", "m0_logreg", "m1_tfidf", "m2_full", "m3_llm"]
TEXT_MODELS = ["m1_tfidf", "m2_full", "m3_llm"]      # jeweils gegen m0_logreg verglichen


def main() -> None:
    models = MODELS
    OUT.mkdir(parents=True, exist_ok=True)

    ranks = load_ranks(models)
    events = load_events()
    ev = evaluate_events(ranks, events, models, K)
    ev.drop(columns=["summary"], errors="ignore").to_csv(OUT / "events.csv", index=False)

    summary = {"k": K, "horizon": H, "n_events": len(ev), "n_campaigns": int(ev["campaign"].nunique()),
               "fn_kategorien_alle_events": ev["fn_kategorie"].value_counts().to_dict(), "models": {}}
    for m in models:
        miss = ev[~ev[f"hit_{m}"]]
        fp = false_positives(ranks, events, m, K)
        fp.to_csv(OUT / f"fp_{m}.csv", index=False)
        summary["models"][m] = {
            "recall_events": float(ev[f"hit_{m}"].mean()),
            "recall_campaigns": float(ev.groupby("campaign")[f"hit_{m}"].any().mean()),
            "lead_distribution": ev[f"lead_{m}"].value_counts().sort_index().astype(int).to_dict(),
            "missed_by_kategorie": miss["fn_kategorie"].value_counts().to_dict(),
            "fp_kategorien_zellen": fp.drop_duplicates(CELL)["fp_kategorie"].value_counts().to_dict(),
        }

    # Wo unterscheiden sich M0 und die Textmodelle? (Ereignisse, die nur eines der Modelle findet)
    summary["nur_textmodell_vs_m0_logreg"] = {}
    for tm in TEXT_MODELS:
        only_t = ev[ev[f"hit_{tm}"] & ~ev["hit_m0_logreg"]]
        only_m0 = ev[ev["hit_m0_logreg"] & ~ev[f"hit_{tm}"]]
        summary["nur_textmodell_vs_m0_logreg"][tm] = {"nur_text": len(only_t), "nur_m0_logreg": len(only_m0),
                                                      "nur_text_comp": only_t["COMP"].value_counts().to_dict(),
                                                      "nur_m0_comp": only_m0["COMP"].value_counts().to_dict()}

    # Erst- vs. Folge-Rückruf, Persistenz, Bootstrap
    summary["n_events_by_typ"] = ev["typ"].value_counts().to_dict()
    for m in models:
        summary["models"][m]["recall_by_typ"] = ev.groupby("typ")[f"hit_{m}"].mean().round(3).to_dict()
    pers = persistence(ranks, ev, models, K)
    pers.to_csv(OUT / "persistenz.csv")
    summary["persistenz_n_events"] = pers.attrs["n_events"]
    summary["bootstrap_recall_vs_m0_logreg"] = {
        tm: {"alle": bootstrap_recall(ev, tm, "m0_logreg"),
             "folge_rueckrufe": bootstrap_recall(ev[ev["typ"] == "Folge-Rückruf"], tm, "m0_logreg")}
        for tm in TEXT_MODELS}

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({m: {k: v for k, v in s.items() if k in ("recall_events", "recall_campaigns", "lead_distribution")}
                      for m, s in summary["models"].items()}, indent=1))
    print("FN-Kategorien (alle Ereignisse):", summary["fn_kategorien_alle_events"])
    for m, s in summary["models"].items():
        print(m, "FP-Kategorien (Zellen):", s["fp_kategorien_zellen"])
    for tm, s in summary["nur_textmodell_vs_m0_logreg"].items():
        print(f"nur {tm}: {s['nur_text']} {s['nur_text_comp']}  |  nur m0_logreg: {s['nur_m0_logreg']} {s['nur_m0_comp']}")
    print("Trefferquote nach Typ:", {m: s["recall_by_typ"] for m, s in summary["models"].items()})
    print("Bootstrap Trefferquote Textmodell - m0_logreg:", summary["bootstrap_recall_vs_m0_logreg"])
    print(f"Persistenz (n = {pers.attrs['n_events']}):")
    print(pers[[m for m in models]].round(3).to_string())


if __name__ == "__main__":
    main()
