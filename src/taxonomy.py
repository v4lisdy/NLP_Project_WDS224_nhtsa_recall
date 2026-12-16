"""Mapping der NHTSA-Komponentengruppen auf kanonische Gruppen.

NHTSA hat die Komponenten-Taxonomie für Beschwerden umgestellt (etwa ab 2019
z. B. "ENGINE" statt "ENGINE AND ENGINE COOLING", "FUEL/PROPULSION SYSTEM" statt
"FUEL SYSTEM, GASOLINE", "SERVICE BRAKES" statt "SERVICE BRAKES, HYDRAULIC").
Rückrufe nutzen weiter die alten Namen. Ohne dieses Mapping findet der Join
viele passende Beschwerden nicht.

Schlüssel = Top-Level-Gruppe (Text vor dem ersten ":"), Wert = kanonische Gruppe.
"""
import pandas as pd

CANONICAL = {
    # Rückhaltesysteme
    "AIR BAGS": "AIR_BAGS",
    "SEAT BELTS": "SEAT_BELTS",
    "SEATS": "SEATS",
    # Antrieb
    "ENGINE": "ENGINE",
    "ENGINE AND ENGINE COOLING": "ENGINE",
    "POWER TRAIN": "POWER_TRAIN",
    "FUEL/PROPULSION SYSTEM": "FUEL_PROPULSION",
    "FUEL SYSTEM, GASOLINE": "FUEL_PROPULSION",
    "FUEL SYSTEM, DIESEL": "FUEL_PROPULSION",
    "FUEL SYSTEM, OTHER": "FUEL_PROPULSION",
    "HYBRID PROPULSION SYSTEM": "FUEL_PROPULSION",
    "VEHICLE SPEED CONTROL": "SPEED_CONTROL",
    # Bremsen & Fahrdynamik
    "SERVICE BRAKES": "BRAKES",
    "SERVICE BRAKES, HYDRAULIC": "BRAKES",
    "SERVICE BRAKES, AIR": "BRAKES",
    "SERVICE BRAKES, ELECTRIC": "BRAKES",
    "SERVICE BRAKES, HYDRAULIC; AUTOHOLD BRAKE SYSTEM/BRAKE HOLD": "BRAKES",
    "PARKING BRAKE": "BRAKES",
    "ELECTRONIC STABILITY CONTROL": "STABILITY_CONTROL",
    "ELECTRONIC STABILITY CONTROL (ESC)": "STABILITY_CONTROL",
    "TRACTION CONTROL SYSTEM": "STABILITY_CONTROL",
    "STEERING": "STEERING",
    "SUSPENSION": "SUSPENSION",
    "TIRES": "TIRES_WHEELS",
    "WHEELS": "TIRES_WHEELS",
    # Fahrerassistenz
    "FORWARD COLLISION AVOIDANCE": "DRIVER_ASSIST",
    "LANE DEPARTURE": "DRIVER_ASSIST",
    "BACK OVER PREVENTION": "BACK_OVER",
    # Elektrik, Licht, Sicht
    "ELECTRICAL SYSTEM": "ELECTRICAL",
    "COMMUNICATION": "ELECTRICAL",
    "COMMUNICATIONS": "ELECTRICAL",
    "EXTERIOR LIGHTING": "LIGHTING",
    "INTERIOR LIGHTING": "LIGHTING",
    "VISIBILITY": "VISIBILITY",
    "VISIBILITY/WIPER": "VISIBILITY",
    # Karosserie
    "STRUCTURE": "STRUCTURE",
    "LATCHES/LOCKS/LINKAGES": "LATCHES",
    # Ausstattung / Kindersitze
    "EQUIPMENT": "EQUIPMENT",
    "EQUIPMENT ADAPTIVE/MOBILITY": "EQUIPMENT",
    "TRAILER HITCHES": "EQUIPMENT",
    "CHILD SEAT": "CHILD_SEAT",
    "CARRY HANDLE, SHELL, BASE": "CHILD_SEAT",
    "CHEST CLIP, BUCKLE, HARNESS": "CHILD_SEAT",
    "INSERT, PADDING": "CHILD_SEAT",
    "TETHER, LOWER ANCHOR (ON CAR SEAT OR VEHICLE)": "CHILD_SEAT",
    "I SUSPECT THE CAR SEAT IS COUNTERFEIT": "CHILD_SEAT",
    # Ohne Zuordnung: im Panel nicht label-fähig, Text aber evtl. nützlich
    "UNKNOWN OR OTHER": "UNKNOWN",
    "OTHER/I AM NOT SURE": "UNKNOWN",
    "OTHER/UNKNOWN": "UNKNOWN",
    "NONE": "UNKNOWN",
    "FIRERELATED": "UNKNOWN",
    "ROLLOVER": "UNKNOWN",
}

# Gruppen, für die wir Rückrufe vorhersagen (UNKNOWN und Kindersitze raus)
LABEL_GROUPS = sorted(set(CANONICAL.values()) - {"UNKNOWN", "CHILD_SEAT"})


def to_canonical(groups: pd.Series) -> pd.Series:
    """Top-Level-Gruppen -> kanonische Gruppe. Unbekannte Namen werfen einen Fehler,
    damit neue NHTSA-Kategorien nicht still verloren gehen."""
    mapped = groups.map(CANONICAL)
    missing = sorted(groups[mapped.isna() & groups.notna()].unique())
    if missing:
        raise KeyError(f"Komponentengruppen ohne Mapping: {missing}")
    return mapped
