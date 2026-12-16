"""Gemeinsame Pfade und Projektumfang."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
FIGURES = ROOT / "figures"

FLAT_CMPL_ZIP = RAW / "flat" / "FLAT_CMPL.zip"
RECALL_CACHE = RAW / "recalls"

COMPLAINTS_PARQUET = INTERIM / "complaints.parquet"
VEHICLES_PARQUET = INTERIM / "vehicles.parquet"
RECALLS_PARQUET = INTERIM / "recalls.parquet"
ALIASES_CSV = INTERIM / "model_aliases.csv"

PROCESSED = DATA / "processed"
COMPLAINTS_CLEAN = PROCESSED / "complaints_clean.parquet"
EVENTS_PARQUET = PROCESSED / "recall_events.parquet"
PANEL_PARQUET = PROCESSED / "panel.parquet"
EMB_DIR = PROCESSED / "emb"
LLM_DIR = PROCESSED / "llm"
GOLD_DIR = ROOT / "results" / "gold"

# Letzter vollständig beobachteter Monat (Flat-File vom 28.10.2026)
DATA_CUTOFF = "2026-09"
# Vorhersagehorizonte in Monaten
HORIZONS = (3, 6)

# Umfang: Model Years und Mindestanzahl Beschwerden pro Fahrzeug,
# damit ein Fahrzeug in den Recall-Crawl aufgenommen wird.
MODEL_YEARS = range(2015, 2023)
MIN_COMPLAINTS_PER_VEHICLE = 30
