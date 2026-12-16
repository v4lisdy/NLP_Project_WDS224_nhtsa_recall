"""Route A: Übereinstimmung LLM vs. Menschen auf dem Gold-Set (results/gold/konsens.csv).

Der Prompt v2 wurde auf der Dev-Hälfte des Gold-Sets entwickelt, verglichen wird deshalb nur auf der
Test-Hälfte (50 Beschwerden). Cohen's κ je Feld, Severity quadratisch gewichtet (ordinal):
  - A–B: die beiden Annotatoren untereinander (Referenz Mensch–Mensch).
  - κ_Mensch je Modell = Mittel aus κ(LLM, A) und κ(LLM, B), mit 95-%-KI (Bootstrap über die
    50 Beschwerden, 2.000 Ziehungen) und gepaarter Differenz zu Nemotron Super (Tabelle im Paper).
  - Übereinstimmung mit Super auf 1.000 Zufallsbeschwerden (ohne Gold-Set, llm_extract --limit 1000
    --seed 42): misst nur die Nähe zum Hauptmodell, nicht die Richtigkeit.
  - Rechenzeit pro Beschwerde aus den Rohantworten.

Ausgabe: results/kappa_gold.json
Aufruf (aus src/):  python -m m3_llm.kappa_gold
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

warnings.filterwarnings("ignore", module="sklearn")   # κ in Bootstrap-Ziehungen mit nur einer Klasse -> NaN

from config import GOLD_DIR
from evaluation import RESULTS
from m3_llm.llm_extract import MODEL, features_path, raw_records

FIELDS = ["safety_risk", "severity", "known_issue"]
COMPARE = {
    MODEL: "Nemotron Super 120B (API, Volllauf)",
    "nvidia/nemotron-3.5-lightning-30b-a3b": "Nemotron Lightning 30B (API)",
    "gemma4:12b": "Gemma 4 12B (lokal, Ollama)",
    "llama3.1:8b": "Llama 3.1 8B (lokal, Ollama)",
}


def load_gold() -> pd.DataFrame:
    return pd.read_csv(GOLD_DIR / "konsens.csv", dtype={"ODINO": str})


def with_llm(g: pd.DataFrame, model: str) -> pd.DataFrame:
    llm = pd.read_parquet(features_path(model))[["ODINO", *FIELDS]]
    llm = llm.rename(columns={f: f"{f}_llm" for f in FIELDS})
    return g.merge(llm, on="ODINO", how="left")


def seconds_per_complaint(model: str) -> float | None:
    """Mittlere Rechenzeit pro Beschwerde, sofern die Rohantworten sie enthalten (neuere Läufe)."""
    s = [(r["seconds"], len(r["odinos"])) for r in raw_records(model) if r.get("seconds") is not None]
    return round(sum(x for x, _ in s) / sum(n for _, n in s), 2) if s else None


KAPPA_FIELDS = [("safety_risk", None), ("severity", "quadratic"), ("known_issue", None)]


def ci(x) -> list[float]:
    return [round(float(np.nanpercentile(x, 2.5)), 3), round(float(np.nanpercentile(x, 97.5)), 3)]


def bootstrap_human(g: pd.DataFrame, models: list[str], n: int = 2000, seed: int = 0) -> dict:
    """κ_Mensch je Modell auf der Test-Hälfte mit KI und gepaarter Differenz zu MODEL."""
    t = g[g["teil"] == "test"].reset_index(drop=True)
    D = {m: with_llm(t, m) for m in models}
    rng = np.random.default_rng(seed)
    out = {}
    for f, w in KAPPA_FIELDS:
        def k_mensch(d):
            return np.mean([cohen_kappa_score(d[f"{f}_llm"].astype(int), d[f"{f}_{x}"].astype(int), weights=w)
                            for x in "ab"])
        boot = {m: [] for m in models}
        boot["A-B"] = []
        for _ in range(n):
            i = rng.integers(0, len(t), len(t))
            for m, d in D.items():
                boot[m].append(k_mensch(d.iloc[i]))
            s = t.iloc[i]
            boot["A-B"].append(cohen_kappa_score(s[f"{f}_a"].astype(int), s[f"{f}_b"].astype(int), weights=w))
        res = {"A-B": {"kappa": round(float(cohen_kappa_score(t[f"{f}_a"].astype(int), t[f"{f}_b"].astype(int),
                                                                   weights=w)), 3), "ki": ci(boot["A-B"])}}
        for m, d in D.items():
            res[m] = {"kappa": round(float(k_mensch(d)), 3), "ki": ci(boot[m])}
            if m != MODEL:
                res[m]["diff_zu_super_ki"] = ci(np.array(boot[MODEL]) - np.array(boot[m]))
        out[f] = res
    return out


def agreement_with_super(g: pd.DataFrame, models: list[str], n: int = 2000, seed: int = 0) -> dict:
    """κ(kleines Modell, Super) auf den Zufallsbeschwerden außerhalb des Gold-Sets."""
    sup = pd.read_parquet(features_path(MODEL))[["ODINO", *FIELDS]]
    rng = np.random.default_rng(seed)
    out = {}
    for m in models:
        if m == MODEL:
            continue
        o = pd.read_parquet(features_path(m))[["ODINO", *FIELDS]]
        d = o[~o["ODINO"].isin(g["ODINO"])].merge(sup, on="ODINO", suffixes=("", "_super"))
        if len(d) < 200:
            continue
        res = {"n": len(d)}
        for f, w in KAPPA_FIELDS:
            a, b = d[f].astype(int).to_numpy(), d[f"{f}_super"].astype(int).to_numpy()
            boot = [cohen_kappa_score(a[i], b[i], weights=w) for i in (rng.integers(0, len(d), len(d)) for _ in range(n))]
            res[f] = {"kappa": round(float(cohen_kappa_score(a, b, weights=w)), 3), "ki": ci(boot),
                      "gleich": round(float((a == b).mean()), 3)}
        out[m] = res
    return out


def main() -> None:
    g = load_gold()
    assert with_llm(g, MODEL)[[f"{f}_llm" for f in FIELDS]].notna().all().all(), "LLM-Ergebnis fehlt für Gold-Beschwerden"
    models = [m for m in COMPARE if features_path(m).exists()]

    out = {"sekunden_pro_beschwerde": {m: seconds_per_complaint(m) for m in models}}
    print("Sekunden pro Beschwerde:", out["sekunden_pro_beschwerde"])

    out["kappa_test"] = bh = bootstrap_human(g, models)
    print("\nκ_Mensch (Mittel aus LLM–A und LLM–B), Test-Hälfte, 95-%-KI; [KI der Differenz Super − Modell]:")
    for f, _ in KAPPA_FIELDS:
        r = bh[f]
        line = {COMPARE.get(m, m)[:22]: f"{v['kappa']:.2f} [{v['ki'][0]:.2f}; {v['ki'][1]:.2f}]"
                + (f" Δ[{v['diff_zu_super_ki'][0]:.2f}; {v['diff_zu_super_ki'][1]:.2f}]" if "diff_zu_super_ki" in v else "")
                for m, v in r.items() if m != "A-B"}
        print(f"  {f}: A–B {r['A-B']['kappa']:.2f} [{r['A-B']['ki'][0]:.2f}; {r['A-B']['ki'][1]:.2f}] | {line}")

    out["uebereinstimmung_mit_super"] = ag = agreement_with_super(g, models)
    for m, r in ag.items():
        print(f"\nÜbereinstimmung {COMPARE.get(m, m)} mit Super, n = {r['n']} Zufallsbeschwerden:")
        for f, _ in KAPPA_FIELDS:
            print(f"  {f}: κ {r[f]['kappa']:.2f} [{r[f]['ki'][0]:.2f}; {r[f]['ki'][1]:.2f}], gleich {r[f]['gleich']:.0%}")
    (RESULTS / "kappa_gold.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
