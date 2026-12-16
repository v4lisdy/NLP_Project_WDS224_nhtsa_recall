"""Die drei Abbildungen des Papers → figures/paper/.

  fig_pre_recall_signal.png   Rückrufe ohne Vorab-Beschwerde je Komponente (aus build_panel)
  fig_model_comparison.png    Δ PR-AUC zu M0 counts mit 95-%-KI (aus model_overview)
  fig_first_vs_followup.png   erkannte Erst- vs. Folge-Rückrufe (aus error_analysis)

Kein Titel im Bild (die Beschriftung steht in LaTeX).
Aufruf (aus src/):  python -m paper_results.paper_figures
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import COMPLAINTS_CLEAN, EVENTS_PARQUET, FIGURES
from evaluation import RESULTS

OUT = FIGURES / "paper"
CELL = ["MAKETXT", "MODEL_KEY", "YEARTXT", "COMP"]
POPS = {"all": "all cells", "active": "active cells (≥ 1 complaint in prior 12 months)"}
COLORS = {"all": "C0", "active": "C1"}
OFFS = {"all": -0.15, "active": 0.15}


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")


def m_int(month: pd.Series) -> pd.Series:
    p = pd.PeriodIndex(month.astype(str), freq="M")
    return pd.Series(p.year * 12 + p.month - 1, index=month.index)


def pre_recall_signal() -> pd.Series:
    """Anteil der Rückruf-Ereignisse ohne Beschwerde derselben Zelle in den 12 Monaten davor, je Komponente."""
    ev = pd.read_parquet(EVENTS_PARQUET, columns=CELL + ["month"]).reset_index(names="event")
    c = pd.read_parquet(COMPLAINTS_CLEAN, columns=CELL + ["month"])
    c["m"] = m_int(c["month"])
    ev["m_ev"] = m_int(ev["month"])
    cnt = c.groupby(CELL + ["m"]).size().rename("n").reset_index()
    j = ev.merge(cnt, on=CELL)
    j = j[(j["m"] >= j["m_ev"] - 12) & (j["m"] < j["m_ev"])]
    ev["pre"] = j.groupby("event")["n"].sum().reindex(ev["event"], fill_value=0).to_numpy()
    zero = ev["pre"].eq(0)
    print(f"Ereignisse: {len(ev)}, ohne Vorab-Beschwerde: {zero.mean():.1%}")
    by = zero.groupby(ev["COMP"]).agg(["mean", "size"])
    return by[by["size"] >= 30].sort_values("mean"), zero.mean()


def fig_pre_recall() -> None:
    by, total = pre_recall_signal()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    y = np.arange(len(by))
    ax.barh(y, by["mean"], color="C0", height=0.65)
    ax.axvline(total, color="gray", lw=1, ls="--")
    ax.text(total + 0.01, 0, f"all events: {total:.0%}", color="gray", fontsize=8, va="center")
    for i, (v, n) in enumerate(zip(by["mean"], by["size"])):
        ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=7.5, color="gray")
    ax.set_yticks(y, [f"{c.replace('_', ' ').title()} (n = {n:,})" for c, n in zip(by.index, by["size"])], fontsize=8)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.set_xlim(0, 1)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of recall events without any complaint in the 12 months before")
    save(fig, "fig_pre_recall_signal")


MODEL_NAMES = {"m0_meta": "M0 metadata", "m0_textcomp": "M0 + text comp.", "m1_tfidf": "M1 TF-IDF",
               "m2_struct": "M2 clustering", "m2_full": "M2 embeddings", "m3_llm": "M3 LLM"}


def fig_model_comparison() -> None:
    d = pd.read_csv(RESULTS / "modellvergleich.csv")
    models = list(MODEL_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True)
    for ax, h in zip(axes, (3, 6)):
        sub = d[d["h"] == h].set_index(["model", "population"])
        ax.axvline(0, color="gray", lw=1, zorder=1)
        for pop in POPS:
            y = np.arange(len(models)) + OFFS[pop]
            r = sub.loc[[(m, pop) for m in models]]
            ax.hlines(y, r["diff_lo"], r["diff_hi"], color=COLORS[pop], lw=2, zorder=2)
            ax.plot(r["diff"], y, "o", ms=6, color=COLORS[pop], mec="white", mew=1.5, label=POPS[pop], zorder=3)
        ax.set_yticks(range(len(models)), [MODEL_NAMES[m] for m in models], fontsize=9)
        ax.grid(axis="x"); ax.grid(axis="y", visible=False)
        ax.set_title(f"H = {h} months", fontsize=10)
        ax.xaxis.set_major_formatter(lambda x, _: "0" if abs(x) < 1e-12 else f"{x:+.3f}")
        ax.set_xlabel("Δ PR-AUC vs. M0 counts")
    axes[0].invert_yaxis()
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, ncol=2, fontsize=8, loc="upper left", bbox_to_anchor=(0.005, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig_model_comparison")


EA_NAMES = {"m0_meta": "M0 metadata", "m0_logreg": "M0 counts", "m1_tfidf": "M1 TF-IDF",
            "m2_full": "M2 embeddings", "m3_llm": "M3 LLM"}


def fig_first_vs_followup() -> None:
    s = json.loads((RESULTS / "error_analysis" / "summary.json").read_text())
    typs = {"Erst-Rückruf": "First recall", "Folge-Rückruf": "Follow-up recall"}
    models = [m for m in EA_NAMES if m in s["models"]]
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for i, m in enumerate(models):
        vals = [s["models"][m]["recall_by_typ"].get(t, 0) for t in typs]
        bars = ax.bar(np.arange(2) + (i - (len(models) - 1) / 2) * w, vals, w, label=EA_NAMES[m], color=f"C{i}")
        ax.bar_label(bars, labels=[f"{v:.1%}" if v < 0.01 else f"{v:.0%}" for v in vals], fontsize=7.5, padding=2)
    n = s["n_events_by_typ"]
    ax.set_xticks(range(2), [f"{en}\n(n = {n.get(de, 0)})" for de, en in typs.items()])
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
    ax.set_ylabel(f"Events detected (top {s['k']}, ≤ {s['horizon']} months before)", fontsize=8.5)
    ax.legend(ncol=2, fontsize=8, loc="upper left")
    save(fig, "fig_first_vs_followup")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_model_comparison()
    fig_first_vs_followup()
    fig_pre_recall()
