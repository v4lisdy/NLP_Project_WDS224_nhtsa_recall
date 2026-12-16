"""Liest die NHTSA-Flat-File (FLAT_CMPL.zip), filtert auf den Projektumfang
und schreibt complaints.parquet + vehicles.parquet.

Aufruf (aus src/):  python -m data_prep.load_complaints
"""
import zipfile

import pandas as pd

from config import (
    COMPLAINTS_PARQUET, FLAT_CMPL_ZIP, INTERIM, MIN_COMPLAINTS_PER_VEHICLE,
    MODEL_YEARS, VEHICLES_PARQUET,
)

# Feldreihenfolge laut CMPL.txt (Beschreibung der Flat-File)
COLUMNS = [
    "CMPLID", "ODINO", "MFR_NAME", "MAKETXT", "MODELTXT", "YEARTXT", "CRASH",
    "FAILDATE", "FIRE", "INJURED", "DEATHS", "COMPDESC", "CITY", "STATE", "VIN",
    "DATEA", "LDATE", "MILES", "OCCURENCES", "CDESCR", "CMPL_TYPE",
    "POLICE_RPT_YN", "PURCH_DT", "ORIG_OWNER_YN", "ANTI_BRAKES_YN",
    "CRUISE_CONT_YN", "NUM_CYLS", "DRIVE_TRAIN", "FUEL_SYS", "FUEL_TYPE",
    "TRANS_TYPE", "VEH_SPEED", "DOT", "TIRE_SIZE", "LOC_OF_TIRE",
    "TIRE_FAIL_TYPE", "ORIG_EQUIP_YN", "MANUF_DT", "SEAT_TYPE",
    "RESTRAINT_TYPE", "DEALER_NAME", "DEALER_TEL", "DEALER_CITY",
    "DEALER_STATE", "DEALER_ZIP", "PROD_TYPE", "REPAIRED_YN", "MEDICAL_ATTN",
    "VEHICLES_TOWED_YN", "STATE_OF_INCIDENT", "VEHICLE_OPERATOR",
]
KEEP = [
    "CMPLID", "ODINO", "MFR_NAME", "MAKETXT", "MODELTXT", "YEARTXT", "CRASH",
    "FAILDATE", "FIRE", "INJURED", "DEATHS", "COMPDESC", "STATE", "LDATE",
    "MILES", "CDESCR", "CMPL_TYPE", "PROD_TYPE",
]


def read_flat_file() -> pd.DataFrame:
    with zipfile.ZipFile(FLAT_CMPL_ZIP) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".txt"))
        with zf.open(name) as fh:
            chunks = pd.read_csv(
                fh, sep="\t", header=None, names=COLUMNS, usecols=KEEP,
                dtype=str, quoting=3, encoding="latin-1", on_bad_lines="warn",
                chunksize=200_000,
            )
            years = {str(y) for y in MODEL_YEARS}
            # Nur Fahrzeuge (PROD_TYPE V) der gewählten Model Years behalten
            return pd.concat(
                c[(c["PROD_TYPE"] == "V") & c["YEARTXT"].isin(years)] for c in chunks
            )


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["MAKETXT", "MODELTXT", "COMPDESC", "MFR_NAME"]:
        df[col] = df[col].str.strip().str.upper()
    df["YEARTXT"] = df["YEARTXT"].astype(int)
    df["LDATE"] = pd.to_datetime(df["LDATE"], format="%Y%m%d", errors="coerce")
    df["FAILDATE"] = pd.to_datetime(df["FAILDATE"], format="%Y%m%d", errors="coerce")
    for col in ["INJURED", "DEATHS", "MILES"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["CRASH"] = df["CRASH"].eq("Y")
    df["FIRE"] = df["FIRE"].eq("Y")
    # Top-Level der Komponenten-Hierarchie, z. B. "FUEL SYSTEM, GASOLINE"
    df["COMPONENT_GROUP"] = df["COMPDESC"].str.split(":").str[0].str.strip()
    return df.dropna(subset=["LDATE"])


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    df = clean(read_flat_file())
    # Eine Zeile pro Beschwerde x Komponente (ODINO kann sich wiederholen)
    df.to_parquet(COMPLAINTS_PARQUET, index=False)

    vehicles = (
        df.groupby(["MAKETXT", "MODELTXT", "YEARTXT"])
        .agg(n_complaints=("ODINO", "nunique"))
        .reset_index()
        .sort_values("n_complaints", ascending=False)
    )
    vehicles["in_scope"] = vehicles["n_complaints"] >= MIN_COMPLAINTS_PER_VEHICLE
    vehicles.to_parquet(VEHICLES_PARQUET, index=False)

    print(f"{len(df):,} Zeilen, {df['ODINO'].nunique():,} Beschwerden -> {COMPLAINTS_PARQUET}")
    print(f"{len(vehicles):,} Fahrzeuge, davon {vehicles['in_scope'].sum():,} "
          f"mit >= {MIN_COMPLAINTS_PER_VEHICLE} Beschwerden -> {VEHICLES_PARQUET}")


if __name__ == "__main__":
    main()
