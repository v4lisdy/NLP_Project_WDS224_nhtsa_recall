"""Übersicht aller Modelle M0–M3 fürs Paper (Route B): Tabelle mit PR-AUC und Bootstrap-Intervallen.

Liest die gespeicherten Test-Vorhersagen (results/preds/, nichts wird neu trainiert) und
rechnet EINEN gemeinsamen gepaarten Cluster-Bootstrap über alle Modelle (Cluster = Fahrzeug,
1.000 Ziehungen, Seed 0). Alle Konfidenzintervalle im Paper kommen von hier.

Schnell, weil nicht neu indiziert wird: Eine Bootstrap-Stichprobe ist ein Gewicht pro Zeile
(wie oft ihr Fahrzeug gezogen wurde), und die PR-AUC (= average precision wie in sklearn)
wird mit diesen Gewichten auf der einmal sortierten Score-Reihenfolge berechnet.

Voraussetzung: results/preds/{modell}_h{h}.parquet für alle Modelle in MODELS
(m0_textcomp: component_classifier.py, textcomp_features.py, train_textcomp.py).

Ausgabe: results/modellvergleich.csv (Grundlage der Abbildung, siehe paper_figures.py),
         results/modellvergleich.md (Tabelle)
Aufruf (aus src/):  python -m paper_results.model_overview
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from config import HORIZONS
from evaluation import PRED_DIR, RESULTS, metrics

MODELS = {
    "m0_meta": "M0 nur Metadaten",
    "m0_logreg": "M0 Zählung (Referenz)",
    "m0_textcomp": "M0 + Komponente aus Text",
    "m1_tfidf": "M1 TF-IDF",
    "m2_struct": "M2 Häufung (Embeddings)",
    "m2_full": "M2 Embeddings",
    "m3_llm": "M3 LLM-Merkmale",
}
REF = "m0_logreg"
N_BOOT = 1000
POPS = {"all": "alle Zellen", "active": "aktive Zellen"}
VEHICLE = ["MAKETXT", "MODEL_KEY", "YEARTXT"]


def weighted_ap(y: np.ndarray, s: np.ndarray):
    """Gibt f(w) zurück = average precision mit Zeilengewichten w (identisch zu sklearn bei w = 1)."""
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    last = np.r_[ss[1:] != ss[:-1], True]        # letzte Zeile jeder Gruppe gleicher Scores

    def ap(w: np.ndarray) -> float:
        ws = w[order]
        tp = np.cumsum(ws * ys)[last]
        tot = np.cumsum(ws)[last]
        recall = tp / tp[-1]
        return float(np.sum(np.diff(np.r_[0.0, recall]) * tp / np.maximum(tot, 1e-12)))
    return ap


def load_preds(h: int) -> pd.DataFrame:
    base = None
    for m in MODELS:
        p = pd.read_parquet(PRED_DIR / f"{m}_h{h}.parquet")
        if base is None:
            base = p.drop(columns="score")
        else:
            assert (p["month"].astype(str).to_numpy() == base["month"].astype(str).to_numpy()).all(), m
        base[m] = p["score"].to_numpy()
    return base


def bootstrap(d: pd.DataFrame, label: str, n: int, seed: int = 0) -> pd.DataFrame:
    y = d[label].to_numpy(float)
    cl = d.groupby(VEHICLE, sort=True).ngroup().to_numpy()
    n_cl = cl.max() + 1
    aps = {m: weighted_ap(y, d[m].to_numpy(float)) for m in MODELS}
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl)[cl].astype(float)
        if (w * y).sum() == 0:
            continue
        rows.append({m: f(w) for m, f in aps.items()})
    return pd.DataFrame(rows)


def collect(n_boot: int) -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        label = f"label_h{h}"
        preds = load_preds(h)
        for pop in POPS:
            d = preds if pop == "all" else preds[preds["n_12m"] > 0]
            # Kontrolle: gewichtete AP mit w = 1 = sklearn
            chk = weighted_ap(d[label].to_numpy(float), d[REF].to_numpy(float))(np.ones(len(d)))
            assert abs(chk - average_precision_score(d[label], d[REF])) < 1e-9
            b = bootstrap(d, label, n_boot)
            print(f"H={h} {pop}: {len(b)} Bootstrap-Ziehungen", flush=True)
            for m in MODELS:
                diff = b[m] - b[REF]
                rows.append({"h": h, "population": pop, "model": m, "name": MODELS[m],
                             **metrics(d[label], d[m], d["month"].astype(str)),
                             "pr_auc_lo": b[m].quantile(0.025), "pr_auc_hi": b[m].quantile(0.975),
                             "diff": float(average_precision_score(d[label], d[m])
                                           - average_precision_score(d[label], d[REF])),
                             "diff_lo": diff.quantile(0.025), "diff_hi": diff.quantile(0.975), "n_boot": len(b)})
    out = pd.DataFrame(rows)
    out["signifikant"] = (out["model"] != REF) & ((out["diff_lo"] > 0) | (out["diff_hi"] < 0))
    return out


def fmt(x: float, nd: int = 4, sign: bool = False) -> str:
    if pd.isna(x):
        return "–"
    if sign and round(x, nd) == 0:          # Vorzeichen behalten, sonst liest sich [-0,0018; 0,0000]* falsch
        return f"{'-' if x < 0 else '+' if x > 0 else '±'}{0:.{nd}f}".replace(".", ",")
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace(".", ",")


def markdown(d: pd.DataFrame) -> str:
    n = int(d["n_boot"].min())
    out = ["# Modellvergleich (Test 2023–2025)", "",
           f"PR-AUC; Δ = Differenz zu M0 Zählung mit 95-%-KI (gemeinsamer gepaarter Cluster-Bootstrap über Fahrzeuge, "
           f"{n:,} Ziehungen); * = KI schließt 0 aus.".replace(f"{n:,}", f"{n:,}".replace(",", ".")),
           "Aktiv = Zellen mit mindestens einer Beschwerde in den 12 Monaten vor t. "
           "p@100 = Anteil echter Rückrufe unter den 100 höchsten Scores pro Monat (alle Zellen).", ""]
    for h in HORIZONS:
        out += [f"## H = {h} Monate", "",
                "| Modell | PR-AUC alle | Δ alle [95-%-KI] | PR-AUC aktiv | Δ aktiv [95-%-KI] | ROC-AUC alle | p@100 |",
                "|---|---|---|---|---|---|---|"]
        sub = d[d["h"] == h].set_index(["model", "population"])
        for m in MODELS:
            a, ac = sub.loc[(m, "all")], sub.loc[(m, "active")]

            def delta(r):
                if m == REF:
                    return "–"
                return (f"{fmt(r['diff'], sign=True)} [{fmt(r['diff_lo'], sign=True)}; "
                        f"{fmt(r['diff_hi'], sign=True)}]{'*' if r['signifikant'] else ''}")

            name = f"**{MODELS[m]}**" if m == REF else MODELS[m]
            out.append(f"| {name} | {fmt(a['pr_auc'])} | {delta(a)} | {fmt(ac['pr_auc'])} | {delta(ac)} "
                       f"| {fmt(a['roc_auc'], 3)} | {fmt(a['p_at_100'], 3)} |")
        br = sub.loc[(REF, "all"), "base_rate"], sub.loc[(REF, "active"), "base_rate"]
        out += ["", f"Basisrate: alle {br[0]:.2%}, aktiv {br[1]:.2%}".replace(".", ","), ""]
    return "\n".join(out)


def main() -> None:
    d = collect(N_BOOT)
    d.to_csv(RESULTS / "modellvergleich.csv", index=False)
    md = markdown(d)
    (RESULTS / "modellvergleich.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
