"""TF-IDF-Repräsentation für M1.

Für jede Panelzeile (Zelle, t) wird der Text aller Beschwerden derselben Zelle
aus den Monaten t-6 .. t-1 zusammengefasst: Summe der TF-IDF-Vektoren der
einzelnen Beschwerden, danach L2-normiert. Zeilen ohne Beschwerden im Fenster
bekommen einen Nullvektor.

Das Vokabular und die IDF-Gewichte werden nur auf Beschwerden bis Ende des
Trainingszeitraums gelernt (kein Vokabular aus der Zukunft).

Ausgabe: data/processed/tfidf_w6.npz (Zeilen = Reihenfolge von panel.parquet)
         data/processed/tfidf_w6_vocab.json

Aufruf (aus src/):  python -m m1_tfidf.text_features
"""
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from config import COMPLAINTS_CLEAN, PANEL_PARQUET, PROCESSED
from evaluation import SPLITS
from taxonomy import LABEL_GROUPS

WINDOW = 6
CELL = ["MAKETXT", "MODEL_KEY", "YEARTXT", "COMP"]


MATRIX_PATH = PROCESSED / f"tfidf_w{WINDOW}.npz"
VOCAB_PATH = PROCESSED / f"tfidf_w{WINDOW}_vocab.json"


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",   # nur Wörter, keine Zahlen/Meilenstände
        min_df=20, max_df=0.5, max_features=20000, sublinear_tf=True, dtype=np.float32,
    )


def indicator(rows: np.ndarray, cols: np.ndarray, shape) -> sp.csr_matrix:
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=shape)


def build() -> None:
    c = pd.read_parquet(COMPLAINTS_CLEAN, columns=CELL + ["ODINO", "month", "text_masked"])
    c = c[c["COMP"].isin(LABEL_GROUPS)].reset_index(drop=True)
    text = c["text_masked"].str.replace("[MASK]", " ", regex=False)

    # 1) Vokabular + IDF nur aus dem Trainingszeitraum (jede Beschwerde einmal)
    train_end = pd.Period(SPLITS["train"][1], "M")
    fit_rows = (c["month"] <= train_end) & ~c["ODINO"].duplicated()
    vec = make_vectorizer().fit(text[fit_rows])
    T = vec.transform(text)
    print(f"Vokabular: {len(vec.vocabulary_):,} Terme, Beschwerde-Matrix nnz {T.nnz:,}")

    # 2) Summe pro (Zelle, Monat)
    cm = c[CELL + ["month"]].drop_duplicates().reset_index(drop=True)
    cm["cm_id"] = np.arange(len(cm))
    c = c.merge(cm, on=CELL + ["month"], how="left")
    S = indicator(c["cm_id"].to_numpy(), np.arange(len(c)), (len(cm), len(c))) @ T

    # 3) Fenster t-6 .. t-1: jeder Zellmonat m trägt zu den Panelzeilen m+1 .. m+6 bei
    panel = pd.read_parquet(PANEL_PARQUET, columns=CELL + ["month"])
    panel["row"] = np.arange(len(panel))
    contrib = pd.concat([cm.assign(month=cm["month"] + k) for k in range(1, WINDOW + 1)])
    contrib = contrib.merge(panel, on=CELL + ["month"])
    A = indicator(contrib["row"].to_numpy(), contrib["cm_id"].to_numpy(), (len(panel), len(cm)))
    X = normalize(A @ S, norm="l2", copy=False).astype(np.float32)
    print(f"Panel-Textmatrix: {X.shape[0]:,} x {X.shape[1]:,}, nnz {X.nnz:,}, "
          f"Zeilen mit Text {np.diff(X.indptr).astype(bool).mean():.1%}")

    sp.save_npz(MATRIX_PATH, X.tocsr())
    VOCAB_PATH.write_text(json.dumps(vec.get_feature_names_out().tolist()))


def load() -> tuple[sp.csr_matrix, list[str]]:
    return sp.load_npz(MATRIX_PATH).tocsr(), json.loads(VOCAB_PATH.read_text())


if __name__ == "__main__":
    build()
