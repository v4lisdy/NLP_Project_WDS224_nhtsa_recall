"""Crawlt die NHTSA-Recall-API für alle Fahrzeuge im Umfang
(aus vehicles.parquet) und schreibt recalls.parquet.

Jede Antwort wird als JSON in data/raw/recalls/ gecacht. Ein erneuter Lauf
lädt nur fehlende Fahrzeuge nach.

Aufruf (aus src/):  python -m data_prep.fetch_recalls [--workers 8]
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from tqdm import tqdm

from config import INTERIM, RECALL_CACHE, RECALLS_PARQUET, VEHICLES_PARQUET

API = "https://api.nhtsa.gov/recalls/recallsByVehicle"
session = requests.Session()


def cache_path(make: str, model: str, year: int):
    slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{make}__{model}__{year}").strip("_")
    return RECALL_CACHE / f"{slug}.json"


def fetch(make: str, model: str, year: int, retries: int = 4) -> dict:
    path = cache_path(make, model, year)
    if path.exists():
        return json.loads(path.read_text())
    params = {"make": make, "model": model, "modelYear": year}
    for attempt in range(retries):
        try:
            r = session.get(API, params=params, timeout=90)
            # Die API antwortet mit 400, wenn es keine Treffer gibt
            if r.status_code == 400:
                data = {"Count": 0, "results": []}
            else:
                r.raise_for_status()
                data = r.json()
            data["_query"] = params
            path.write_text(json.dumps(data))
            return data
        except (requests.RequestException, ValueError):
            time.sleep(2 ** attempt)
    raise RuntimeError(f"fehlgeschlagen: {params}")


def to_frame(responses: list[dict]) -> pd.DataFrame:
    rows = []
    for data in responses:
        q = data["_query"]
        for rec in data.get("results", []):
            rows.append({
                "MAKETXT": q["make"], "MODELTXT": q["model"], "YEARTXT": int(q["modelYear"]),
                "campaign": rec.get("NHTSACampaignNumber"),
                "manufacturer": rec.get("Manufacturer"),
                # Achtung: Recall-API liefert DD/MM/YYYY
                "report_date": pd.to_datetime(rec.get("ReportReceivedDate"), format="%d/%m/%Y", errors="coerce"),
                "component": rec.get("Component"),
                "summary": rec.get("Summary"),
                "consequence": rec.get("Consequence"),
                "park_it": rec.get("parkIt"),
                "ota": rec.get("overTheAirUpdate"),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Ein Recall kann mehrere Komponenten haben, getrennt durch Komma + Hierarchie.
    # Für den Join reicht das Top-Level der ersten Ebene.
    df["COMPONENT_GROUP"] = df["component"].str.split(":").str[0].str.strip().str.upper()
    return df.drop_duplicates(["MAKETXT", "MODELTXT", "YEARTXT", "campaign", "component"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    RECALL_CACHE.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    vehicles = pd.read_parquet(VEHICLES_PARQUET).query("in_scope")

    responses, failed = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(fetch, v.MAKETXT, v.MODELTXT, v.YEARTXT): v
            for v in vehicles.itertuples()
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="recalls"):
            try:
                responses.append(fut.result())
            except RuntimeError as e:
                failed.append(str(e))

    df = to_frame(responses)
    df.to_parquet(RECALLS_PARQUET, index=False)
    print(f"{len(responses):,} Fahrzeuge abgefragt, {len(failed)} fehlgeschlagen")
    print(f"{len(df):,} Recall-Zeilen, {df['campaign'].nunique() if len(df) else 0:,} Kampagnen -> {RECALLS_PARQUET}")
    for f in failed[:20]:
        print("  ", f)


if __name__ == "__main__":
    main()
