"""Satz-Embeddings für Beschwerden und Rückruf-Beschreibungen (für M2).

Modell: sentence-transformers/all-MiniLM-L6-v2 (384 Dimensionen, L2-normiert),
max. 256 Tokens. Beschwerden: maskierter Text ohne [MASK]-Token, jede
Beschwerde (ODINO) einmal. Rückrufe: summary + consequence je Kampagne.

Läuft in Blöcken und speichert jeden Block, ein Abbruch verliert also nichts.
Braucht torch und sentence-transformers, mit Apple-GPU (MPS) etwa 2,5 h.
Aufruf (aus src/):  python -m m2_embeddings.embed
"""
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import COMPLAINTS_CLEAN, EMB_DIR, EVENTS_PARQUET, RECALLS_PARQUET

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK = 20_000


def load_model() -> SentenceTransformer:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    m = SentenceTransformer(MODEL, device=device)
    m.max_seq_length = 256
    return m


def encode(model, texts: list[str]) -> np.ndarray:
    return model.encode(texts, batch_size=128, normalize_embeddings=True,
                        convert_to_numpy=True).astype(np.float32)


def embed_complaints(model) -> None:
    c = pd.read_parquet(COMPLAINTS_CLEAN, columns=["ODINO", "text_masked"]).drop_duplicates("ODINO")
    c = c.reset_index(drop=True)
    c[["ODINO"]].to_parquet(EMB_DIR / "complaints_index.parquet", index=False)
    texts = c["text_masked"].str.replace("[MASK]", " ", regex=False).str.strip().tolist()

    parts = []
    for start in tqdm(range(0, len(texts), CHUNK), desc="Beschwerden"):
        path = EMB_DIR / f"complaints_{start:07d}.npy"
        if not path.exists():
            np.save(path, encode(model, texts[start:start + CHUNK]))
        parts.append(np.load(path))
    np.save(EMB_DIR / "complaints.npy", np.vstack(parts))
    for start in range(0, len(texts), CHUNK):
        (EMB_DIR / f"complaints_{start:07d}.npy").unlink()


def embed_recalls(model) -> None:
    e = pd.read_parquet(EVENTS_PARQUET).drop_duplicates("campaign").reset_index(drop=True)
    cons = pd.read_parquet(RECALLS_PARQUET, columns=["campaign", "consequence"]).drop_duplicates("campaign")
    e = e.merge(cons, on="campaign", how="left")
    texts = (e["summary"].fillna("") + " " + e["consequence"].fillna("")).tolist()
    e[["campaign", "report_date", "COMP"]].to_parquet(EMB_DIR / "recalls_index.parquet", index=False)
    np.save(EMB_DIR / "recalls.npy", encode(model, texts))


def main() -> None:
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    model = load_model()
    embed_recalls(model)
    print("Rückrufe eingebettet")
    if not (EMB_DIR / "complaints.npy").exists():
        embed_complaints(model)
    print("fertig ->", EMB_DIR)


if __name__ == "__main__":
    main()
