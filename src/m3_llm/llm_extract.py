"""M3: LLM-Feature-Extraktion pro Beschwerde über die NVIDIA-API (OpenAI-kompatibel).

Das LLM ist Feature-Extraktor, kein Orakel: Es sieht nur den einzelnen Beschwerdetext
(maskiert, ohne [MASK]-Token, wie M1/M2) und liefert pro Beschwerde
  safety_risk      bool  Defekt kann zu Unfall, Brand, Verletzung beitragen oder beeinträchtigt
                         eine sicherheitsrelevante Funktion (Kontrolle, Sicht, Anzeigen, Schutz)
  severity         1-5   was laut Text passiert ist (5 nur bei Unfall, Feuer, Verletzung)
  known_issue      bool  offizielle Maßnahme, vom Hersteller/Händler bestätigtes Problem oder
                         derselbe Defekt schon einmal repariert
  failure_mode     str   2-5 Wörter, z. B. "engine stalls while driving"
Der Prompt (PROMPT_VERSION v2) entspricht der Labelanleitung des Gold-Sets (Route A) und steht im
Anhang des Papers.

Ablauf:
  - BATCH_SIZE Beschwerden pro Anfrage, Antwort als {"results": [{"id": ...}, ...]}.
  - Jede Antwort wird roh an data/processed/llm/raw_<modell>.jsonl angehängt (mit Modell,
    Prompt-Version, Zeitstempel, Rechenzeit). Ein Neustart überspringt erledigte Beschwerden,
    fehlende oder ungültige Einträge werden erneut angefragt.
  - --parse baut aus allen Rohantworten data/processed/llm/features_<modell>_v2.parquet.

API-Key: Umgebungsvariable NVIDIA_API_KEY oder Datei ~/.config/nvidia/api_key.
Lokal statt API: --ollama (Modellname wie in `ollama list`, gleicher Prompt, gleiche Auswertung;
kleinere Batches, weil kleine Modelle bei 25 Beschwerden pro Anfrage Einträge verlieren).
Aufruf (aus src/):
  python -m m3_llm.llm_extract --workers 8                                     # alle Beschwerden
  python -m m3_llm.llm_extract --odinos ../results/gold/gold_set.csv           # nur Gold-Set
  python -m m3_llm.llm_extract --ollama --model gemma4:12b --limit 1000 --seed 42
  python -m m3_llm.llm_extract --model gemma4:12b --parse
"""
import argparse
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from config import COMPLAINTS_CLEAN, LLM_DIR

URL = "https://integrate.api.nvidia.com/v1/chat/completions"
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
PROMPT_VERSION = "v2"
BATCH_SIZE = 25
OLLAMA_BATCH_SIZE = 5
OLLAMA_TIMEOUT = 600  # lokal: Sekunden pro Anfrage (das Laden des Modells zählt mit)
OLLAMA_CTX = 16384    # Ollamas Standard-Kontext ist zu klein für Prompt + 5 Beschwerden + Antwort
MAX_CHARS = 2000      # längere Texte werden abgeschnitten (Median 86 Wörter)
RPM = 40              # Anfragen pro Minute (Limit des Gratis-Tarifs der NVIDIA-API)
REQUEST_TIMEOUT = 60  # Sekunden pro Anfrage (normal: 5-15 s für 25 Beschwerden)
MAX_ATTEMPTS = 8
FIELDS = ["safety_risk", "severity", "known_issue", "failure_mode"]

PROMPT = """You annotate vehicle owner complaints sent to the US NHTSA. Judge only the text. Some words (e.g. "recall", campaign numbers) were removed on purpose; do not guess them. If several problems are described, rate the most serious one.
For EACH complaint return one object with these fields:

"id": the id given in brackets.

"safety_risk": true if the described defect could plausibly contribute to a crash, fire, or injury, or impairs a safety-relevant function:
 - vehicle control: engine stalls or loses power while driving, brakes, steering, suspension, tires/wheels, unintended acceleration or braking
 - visibility: headlights, daytime running lights, tail/brake lights, turn signals, wipers, rear-view camera, defect causing fogged windows
 - information: speedometer, instrument cluster or warning lamps failing, false driver-assist warnings
 - occupant protection: airbags, seat belts, seats, doors/hood/tailgate opening unintentionally, child locks
 - fire: fuel smell or leak, overheating wires or battery, smoke
 - driver assistance acting wrongly: braking for no reason, lane keeping steering wrongly, cruise control not responding
 false for comfort, convenience, cosmetics, noise without loss of function, infotainment (radio, navigation, bluetooth), air conditioning, fuel consumption, cost, dealer service, warranty disputes. The owner calling it "a safety issue" is not enough; judge the described defect.

"severity": 1-5, rating what ACTUALLY HAPPENED according to the text, not the worst case:
 1 = cosmetic or annoyance, no effect on driving (rust, paint, chrome, rattles, cost or service complaint)
 2 = function impaired, not safety-relevant, vehicle drives normally (A/C, navigation, seat heating, power windows)
 3 = serious defect WITHOUT an acute dangerous situation: no start or breakdown while parked, repeated failures at the shop, warning lamp on, safety equipment malfunctioning without a critical situation (camera flickers, daytime light out, dark instrument cluster), engine runs rough or "almost stalls"
 4 = ACUTE DANGER WHILE DRIVING but no crash, no fire, nobody hurt: engine stalls or loses power in traffic, brakes or steering fail, phantom braking, violent shaking ("death wobble"), wheel comes off, hood flies open while driving, lights fail while driving at night, smoke in the cabin
 5 = HARM HAPPENED: crash or collision (including leaving the road), fire (flames, melting), or an injured person. Use 5 only if one of these is stated. Very dangerous but nothing happened = 4. Damage only to the own vehicle without a collision is at most 4.
 Consistency: severity 4 or 5 requires safety_risk true; severity 1 requires safety_risk false.

"known_issue": true if at least one of these is stated:
 (a) an official action: recall, campaign, notification, service bulletin, investigation. The word itself is often removed: "received notification of NHTSA Number:" or "the part to do the repair was not yet available" count as true.
 (b) the manufacturer or dealer confirms it is a known problem ("dealer said this is a known problem", "Mazda is aware of the issue").
 (c) the same defect was already repaired on this vehicle before (or parts replaced for it) and it came back.
 false if the owner only informed the manufacturer or NHTSA ("the manufacturer was made aware"), only suspects a widespread problem or cites forums and other complaints, or the dealer only diagnosed without repairing yet.

"failure_mode": 2-5 English words naming the failure, e.g. "engine stalls while driving".

Answer ONLY with JSON: {"results": [ ... ]} with one object per complaint, in the given order.

"""


def api_key() -> str:
    key = os.environ.get("NVIDIA_API_KEY")
    if key:
        return key.strip()
    return (Path.home() / ".config" / "nvidia" / "api_key").read_text().strip()


def slug(model: str) -> str:
    """Modellname -> Dateiname ("nvidia/x" -> "nvidia__x", "gemma4:12b" -> "gemma4_12b")."""
    return model.replace("/", "__").replace(":", "_")


def raw_path(model: str) -> Path:
    return LLM_DIR / f"raw_{slug(model)}.jsonl"


def raw_records(model: str):
    """Alle Rohantworten des Modells mit der aktuellen PROMPT_VERSION. Der Volllauf lief zum Teil in
    mehreren Prozessen parallel, deshalb gibt es neben raw_<modell>.jsonl auch Teil-Dateien (_s0of2 ...)."""
    for path in sorted(LLM_DIR.glob(f"raw_{slug(model)}*.jsonl")):
        for line in path.open():
            try:
                rec = json.loads(line)  # letzte Zeile kann nach einem Abbruch unvollständig sein
            except json.JSONDecodeError:
                continue
            if rec["prompt_version"] == PROMPT_VERSION:
                yield rec


def features_path(model: str) -> Path:
    return LLM_DIR / f"features_{slug(model)}_{PROMPT_VERSION}.parquet"


def load_texts() -> pd.DataFrame:
    c = pd.read_parquet(COMPLAINTS_CLEAN, columns=["ODINO", "text_masked"]).drop_duplicates("ODINO")
    c["text"] = (c["text_masked"].str.replace("[MASK]", " ", regex=False)
                 .str.replace(r"\s+", " ", regex=True).str.strip().str[:MAX_CHARS])
    return c[["ODINO", "text"]].reset_index(drop=True)


def parse_response(content: str) -> list[dict]:
    """JSON aus der Antwort lesen. Nach dem Objekt hängt manchmal noch Text an."""
    s = content[content.index("{"):]
    return json.JSONDecoder().raw_decode(s)[0]["results"]


def valid(r: dict) -> bool:
    return (isinstance(r.get("safety_risk"), bool) and isinstance(r.get("known_issue"), bool)
            and r.get("severity") in (1, 2, 3, 4, 5) and isinstance(r.get("failure_mode"), str))


def rid(r: dict) -> str:
    """ID aus der Antwort; kleinere Modelle schreiben sie manchmal als "[11646911]"."""
    return str(r.get("id", "")).strip("[] ")


def done_odinos(model: str) -> set[str]:
    """ODINOs mit gültiger Antwort der aktuellen PROMPT_VERSION."""
    done = set()
    for rec in raw_records(model):
        try:
            results = parse_response(rec["content"])
        except Exception:
            continue
        for r in results:
            if isinstance(r, dict) and rid(r) in rec["odinos"] and valid(r):
                done.add(rid(r))
    return done


class RateLimiter:
    """Verteilt die Anfragen aller Threads gleichmäßig: höchstens rpm pro Minute."""

    def __init__(self, rpm: int):
        self.interval = 60.0 / rpm
        self.next = time.monotonic()
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.interval
        time.sleep(max(0.0, t - now))


def request_body(batch: pd.DataFrame, model: str, ollama: bool) -> dict:
    items = "\n\n".join(f"[{o}] {t}" for o, t in zip(batch["ODINO"], batch["text"]))
    messages = [{"role": "user", "content": PROMPT + items}]
    max_tokens = 120 * len(batch) + 200
    if ollama:   # native Ollama-API: JSON erzwingen, Thinking aus, Kontext vergrößern
        return {"model": model, "messages": messages, "stream": False, "format": "json", "think": False,
                "options": {"temperature": 0, "seed": 42, "num_ctx": OLLAMA_CTX, "num_predict": max_tokens}}
    body = {"model": model, "messages": messages, "temperature": 0, "seed": 42, "max_tokens": max_tokens}
    if model.startswith("nvidia/"):
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def call(batch: pd.DataFrame, model: str, key: str | None, limiter: RateLimiter, ollama: bool = False) -> dict | None:
    """Ein Batch; None, wenn er nach MAX_ATTEMPTS nicht klappt (dann beim nächsten Lauf erneut)."""
    body = request_body(batch, model, ollama)
    url, timeout = (OLLAMA_URL, OLLAMA_TIMEOUT) if ollama else (URL, REQUEST_TIMEOUT)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    for attempt in range(MAX_ATTEMPTS):
        limiter.wait()
        t0 = time.monotonic()
        try:
            r = requests.post(url, headers=headers, json=body, timeout=timeout)
        except requests.RequestException as e:
            err = type(e).__name__
        else:
            if r.status_code == 200:
                try:
                    j = r.json()
                    content = j["message"]["content"] if ollama else j["choices"][0]["message"]["content"]
                except (ValueError, KeyError, IndexError, TypeError):
                    err = "unlesbare Antwort"
                else:
                    return {"odinos": batch["ODINO"].tolist(), "model": model, "prompt_version": PROMPT_VERSION,
                            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "seconds": round(time.monotonic() - t0, 2), "content": content}
            elif r.status_code in (401, 403, 404, 410):
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            else:
                err = f"HTTP {r.status_code}"   # 429 = Modell-Server überlastet
        tqdm.write(f"{datetime.now():%H:%M:%S} Versuch {attempt + 1}/{MAX_ATTEMPTS} fehlgeschlagen: {err}")
        time.sleep(min(60, 5 * 2 ** attempt) + random.random())
    return None


def extract(odinos: list[str] | None, limit: int | None, model: str, workers: int, seed: int,
            ollama: bool = False) -> None:
    LLM_DIR.mkdir(parents=True, exist_ok=True)
    c = load_texts()
    if odinos is not None:
        c = c[c["ODINO"].isin(odinos)]
    elif limit is not None:
        c = c.sample(min(limit, len(c)), random_state=seed)
    todo = c[~c["ODINO"].isin(done_odinos(model))]
    print(f"{len(c)} Beschwerden ausgewählt, {len(todo)} noch offen, Modell {model}")
    if todo.empty:
        return

    if ollama:   # lokal: kein Key, kein Tempolimit (Ollama arbeitet die Anfragen nacheinander ab)
        key, limiter, size = None, RateLimiter(10_000), OLLAMA_BATCH_SIZE
    else:
        key, limiter, size = api_key(), RateLimiter(RPM), BATCH_SIZE
    batches = [todo.iloc[i:i + size] for i in range(0, len(todo), size)]
    n_failed = 0
    with raw_path(model).open("a") as f, ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(call, b, model, key, limiter, ollama) for b in batches]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Batches"):
            rec = fut.result()
            if rec is None:
                n_failed += 1
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    open_left = int((~c["ODINO"].isin(done_odinos(model))).sum())
    print(f"fertig: {n_failed} Batches aufgegeben, {open_left} Beschwerden noch offen (erneut starten).")


def parse_all(model: str) -> None:
    """Rohantworten der aktuellen PROMPT_VERSION -> eine Zeile pro ODINO (letzte gültige gewinnt)."""
    rows = {}
    for rec in raw_records(model):
        try:
            results = parse_response(rec["content"])
        except Exception:
            continue
        for r in results:
            if isinstance(r, dict) and rid(r) in rec["odinos"] and valid(r):
                rows[rid(r)] = {"ODINO": rid(r), **{k: r[k] for k in FIELDS},
                                 "prompt_version": rec["prompt_version"]}
    df = pd.DataFrame(rows.values())
    df.to_parquet(features_path(model), index=False)
    print(f"{len(df)} Beschwerden -> {features_path(model)}")
    print(df[["safety_risk", "known_issue"]].mean().round(3).to_string())
    print(df["severity"].value_counts().sort_index().to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--odinos", type=Path, help="CSV mit Spalte ODINO (z. B. Gold-Set)")
    ap.add_argument("--limit", type=int, help="zufällige Stichprobe dieser Größe")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--parse", action="store_true", help="nur Rohantworten -> Parquet")
    ap.add_argument("--ollama", action="store_true", help="lokales Ollama statt NVIDIA-API (--model z. B. gemma4:12b)")
    args = ap.parse_args()
    if args.parse:
        parse_all(args.model)
        return
    odinos = pd.read_csv(args.odinos, dtype={"ODINO": str})["ODINO"].tolist() if args.odinos else None
    extract(odinos, args.limit, args.model, args.workers, args.seed, args.ollama)


if __name__ == "__main__":
    main()
