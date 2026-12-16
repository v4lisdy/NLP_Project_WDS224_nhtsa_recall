"""Route A: Gold-Set zum doppelten Annotieren (validiert die LLM-Extraktion aus M3).

Zieht N Beschwerden, geschichtet nach Komponente (gleich viele pro Gruppe, Rest
zufällig), damit seltene Gruppen wie AIR_BAGS oder LATCHES vorkommen.
Text wie in M3: maskiert, ohne [MASK]-Token.

Ausgabe: results/gold/gold_set.csv mit leeren Spalten für zwei Annotatoren
(<feld>_a, <feld>_b). Felder und Definitionen wie im PROMPT von llm_extract.py:
  safety_risk, known_issue: 1/0;  severity: 1-5.
Bestehende Datei wird nicht überschrieben (sonst gehen Annotationen verloren).
Nach dem Annotieren: Konsens in results/gold/konsens.csv, Spalte teil = dev/test (je 50),
Auswertung mit kappa_gold.py.

Aufruf (aus src/):  python -m m3_llm.gold_set
"""
import pandas as pd

from config import COMPLAINTS_CLEAN, GOLD_DIR
from m3_llm.llm_extract import load_texts
from taxonomy import LABEL_GROUPS

FIELDS = ["safety_risk", "severity", "known_issue"]
N, SEED = 100, 7


def main() -> None:
    out = GOLD_DIR / "gold_set.csv"
    if out.exists():
        raise SystemExit(f"{out} existiert schon, nicht überschrieben.")

    meta = pd.read_parquet(COMPLAINTS_CLEAN, columns=["ODINO", "MAKETXT", "MODEL_KEY", "YEARTXT", "COMP", "LDATE"])
    meta = meta[meta["COMP"].isin(LABEL_GROUPS)].drop_duplicates("ODINO")
    per_group = N // len(LABEL_GROUPS)
    strat = meta.groupby("COMP").sample(per_group, random_state=SEED)
    rest = meta[~meta["ODINO"].isin(strat["ODINO"])].sample(N - len(strat), random_state=SEED)
    gold = pd.concat([strat, rest]).sample(frac=1, random_state=SEED)

    gold = gold.merge(load_texts(), on="ODINO")
    for f in FIELDS:
        gold[f + "_a"] = ""
        gold[f + "_b"] = ""
    gold["notiz"] = ""
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    gold.to_csv(out, index=False)
    print(f"{len(gold)} Beschwerden -> {out}")
    print(gold["COMP"].value_counts().to_string())


if __name__ == "__main__":
    main()
