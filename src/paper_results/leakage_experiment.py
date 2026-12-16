"""Leakage-Gegenexperiment: Wie stark „schummelt“ ein falsches Design?

Gleiche Zellen, Splits, Klassifikator und Metriken wie M0. Variiert wird nur, welche
Beschwerden ein Modell sehen darf:

  A  korrekt (= m0_logreg)    Fenster t-6..t-1, Rückruf-Begriffe maskiert
  B  + Erwähnungen, korrekt   A + Anzahl/Anteil der Beschwerden in t-6..t-1, die „recall“,
                              Kampagnennummern, TSB o. ä. erwähnen (= was unmaskierter Text verrät)
  C  Fenster überlappt Label  A + Anzahl Beschwerden in t..t+H-1 (dasselbe Fenster wie das Label)
  D  C + Erwähnungen          C + Anzahl/Anteil mit Rückruf-Begriffen in t..t+H-1

„Erwähnt Rückruf-Begriffe“ = mindestens ein [MASK] im Text (MASK_PATTERNS in build_panel.py).
Erwartung: B ≈ A (frühere Rückrufe kennt M0 schon), C und vor allem D deutlich besser als A,
obwohl das in der Praxis unmöglich ist. Damit lässt sich im Paper zeigen, dass das zeitliche
Design der eigentliche Leakage-Schutz ist.

Bootstrap: gemeinsamer gepaarter Cluster-Bootstrap (Fahrzeuge, 1.000 Ziehungen) wie model_overview.py.
Ausgabe: results/leakage_h{3,6}.json, results/leakage.md
Aufruf (aus src/):  python -m paper_results.leakage_experiment   (nach m0_baseline.train_m0)
"""
import json

import numpy as np
import pandas as pd

from data_prep.build_panel import lagged_window
from config import COMPLAINTS_CLEAN, HORIZONS, PANEL_PARQUET
from evaluation import KEYS, PRED_DIR, RESULTS, metrics, populations, save_predictions, split_masks
from paper_results.model_overview import VEHICLE, weighted_ap
from taxonomy import LABEL_GROUPS
from m0_baseline.train_m0 import fit_select_C, m0_features

CELL = VEHICLE + ["COMP"]
NAMES = {
    "m0_logreg": "A korrekt (= M0)",
    "leak_b": "B + Rückruf-Erwähnungen (t−6..t−1)",
    "leak_c": "C Fenster überlappt Label",
    "leak_d": "D Fenster überlappt Label + Erwähnungen",
}
N_BOOT = 1000
POPS = {"all": "alle Zellen", "active": "aktive Zellen"}


def window_counts(panel: pd.DataFrame) -> pd.DataFrame:
    """Beschwerden und Beschwerden mit Rückruf-Begriffen je Zellmonat, als Fenster vor und ab t."""
    c = pd.read_parquet(COMPLAINTS_CLEAN, columns=CELL + ["ODINO", "month", "n_masked"])
    c = c[c["COMP"].isin(LABEL_GROUPS)].drop_duplicates(CELL + ["ODINO"])
    c["rec"] = c["n_masked"] > 0
    monthly = c.groupby(CELL + ["month"]).agg(n=("ODINO", "size"), n_rec=("rec", "sum")).reset_index()
    p = panel[CELL + ["month", "n_6m"]].merge(monthly, on=CELL + ["month"], how="left")
    p[["n", "n_rec"]] = p[["n", "n_rec"]].fillna(0)
    p["_cell"] = p.groupby(CELL, sort=False).ngroup()
    assert (p["_cell"].diff().fillna(0) >= 0).all(), "Panel nicht nach Zelle sortiert"
    out = pd.DataFrame(index=p.index)
    out["n_rec_6m"] = lagged_window(p, "n_rec", 6)
    assert np.allclose(lagged_window(p, "n", 6), p["n_6m"]), "Fenster passt nicht zu n_6m"
    for col in ("n", "n_rec"):
        cum = p.groupby("_cell")[col].cumsum()
        before = cum.groupby(p["_cell"]).shift(1).fillna(0)
        last = cum.groupby(p["_cell"]).transform("last")
        for h in HORIZONS:                       # Summe über t..t+h-1 (am Panelende: bis zum letzten Monat)
            out[f"{col}_fut{h}"] = cum.groupby(p["_cell"]).shift(-(h - 1)).fillna(last) - before
    return out


def variants(panel: pd.DataFrame, W: pd.DataFrame, h: int) -> dict[str, pd.DataFrame]:
    X0 = m0_features(panel)
    share = lambda a, b: (a / b.replace(0, np.nan)).fillna(0)
    B = X0.assign(log_n_rec_6m=np.log1p(W["n_rec_6m"]), rec_share_6m=share(W["n_rec_6m"], panel["n_6m"]))
    C = X0.assign(log_n_fut=np.log1p(W[f"n_fut{h}"]))
    D = C.assign(log_n_rec_fut=np.log1p(W[f"n_rec_fut{h}"]), rec_share_fut=share(W[f"n_rec_fut{h}"], W[f"n_fut{h}"]))
    return {"leak_b": B, "leak_c": C, "leak_d": D}


def bootstrap(d: pd.DataFrame, label: str, models: list[str], n: int, seed: int = 0) -> pd.DataFrame:
    y = d[label].to_numpy(float)
    cl = d.groupby(VEHICLE, sort=True).ngroup().to_numpy()
    aps = {m: weighted_ap(y, d[m].to_numpy(float)) for m in models}
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, cl.max() + 1, cl.max() + 1), minlength=cl.max() + 1)[cl].astype(float)
        if (w * y).sum() > 0:
            rows.append({m: f(w) for m, f in aps.items()})
    b = pd.DataFrame(rows)
    return pd.DataFrame([{"model": m, "pr_auc_lo": b[m].quantile(0.025), "pr_auc_hi": b[m].quantile(0.975),
                          "diff_lo": (b[m] - b["m0_logreg"]).quantile(0.025),
                          "diff_hi": (b[m] - b["m0_logreg"]).quantile(0.975)} for m in models])


def run(panel, W, h, n_boot) -> dict:
    label = f"label_h{h}"
    y = panel[label]
    test = split_masks(panel, h, refit=True)["test"]
    tdf = panel.loc[test, KEYS + [label, "n_12m"]].copy()
    ref = pd.read_parquet(PRED_DIR / f"m0_logreg_h{h}.parquet")
    assert (ref["month"].astype(str).to_numpy() == tdf["month"].astype(str).to_numpy()).all()
    tdf["m0_logreg"] = ref["score"].to_numpy()

    res = {"horizon": h, "models": {}, "results": {}}
    for name, X in variants(panel, W, h).items():
        model, best_C, val = fit_select_C(panel, X, y, h)
        print(f"  h={h} {name}: C={best_C}, val PR-AUC {val[best_C]:.4f}", flush=True)
        tdf[name] = model.predict_proba(X[test])[:, 1]
        save_predictions(panel, test, tdf[name].to_numpy(), name, h)
        coef = pd.Series(model[-1].coef_[0], index=model[0].get_feature_names_out())
        extra = [c for c in coef.index if any(k in c for k in ("rec_", "_fut"))]
        res["models"][name] = {"best_C": best_C, "val_pr_auc": val, "coef_extra": coef[extra].round(4).to_dict()}

    for pop, pm in populations(panel).items():
        sub = tdf[pm[test].to_numpy()]
        r = {m: metrics(sub[label], sub[m], sub["month"].astype(str)) for m in NAMES}
        if n_boot:
            r["bootstrap"] = bootstrap(sub, label, list(NAMES), n_boot).to_dict(orient="records")
        res["results"][pop] = r
    return res


def markdown(all_res: dict) -> str:
    f = lambda x, s=False: (f"{x:+.4f}" if s else f"{x:.4f}").replace(".", ",")
    out = ["# Leakage-Gegenexperiment (Test 2023–2025)", "",
           "PR-AUC mit 95-%-KI, Δ zu A mit 95-%-KI (gepaarter Cluster-Bootstrap über Fahrzeuge, 1.000 Ziehungen).",
           "Rückruf-Erwähnungen = Beschwerden mit „recall“, Kampagnennummer, TSB o. ä. im Originaltext.", ""]
    for h, res in all_res.items():
        out += [f"## H = {h} Monate", "", "| Variante | PR-AUC alle [KI] | Δ alle [KI] | PR-AUC aktiv | Δ aktiv [KI] | p@100 |",
                "|---|---|---|---|---|---|"]
        for m, name in NAMES.items():
            cells = []
            for pop in POPS:
                r = res["results"][pop]
                b = {x["model"]: x for x in r["bootstrap"]}[m]
                pr = r[m]["pr_auc"]
                d = pr - r["m0_logreg"]["pr_auc"]
                if pop == "all":
                    cells.append(f"{f(pr)} [{f(b['pr_auc_lo'])}; {f(b['pr_auc_hi'])}]")
                else:
                    cells.append(f(pr))
                cells.append("–" if m == "m0_logreg" else f"{f(d, True)} [{f(b['diff_lo'], True)}; {f(b['diff_hi'], True)}]")
            p100 = f"{res['results']['all'][m]['p_at_100']:.3f}".replace(".", ",")
            out.append(f"| {name} | " + " | ".join(cells) + f" | {p100} |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    panel = pd.read_parquet(PANEL_PARQUET)
    W = window_counts(panel)
    test = split_masks(panel, 6, refit=True)["test"]
    w = W[test]
    print(f"Anteil Beschwerden mit Rückruf-Begriffen (Test-Zeilen): t-6..t-1 {w['n_rec_6m'].sum() / panel.loc[test, 'n_6m'].sum():.1%}, "
          f"t..t+5 {w['n_rec_fut6'].sum() / w['n_fut6'].sum():.1%}; bei Label 1: "
          f"{w.loc[panel.loc[test, 'label_h6'] == 1, 'n_rec_fut6'].sum() / w.loc[panel.loc[test, 'label_h6'] == 1, 'n_fut6'].sum():.1%}")

    all_res = {}
    for h in HORIZONS:
        res = run(panel, W, h, N_BOOT)
        (RESULTS / f"leakage_h{h}.json").write_text(json.dumps(res, indent=2, default=str))
        all_res[h] = res
        for m, s in res["models"].items():
            print(f"  {m} Koeffizienten:", s["coef_extra"])
    md = markdown(all_res)
    (RESULTS / "leakage.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
