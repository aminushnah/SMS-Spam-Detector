import csv
from pathlib import Path
import requests
from .model import train_and_evaluate_pipeline
from .preprocessing import normalize_for_lookup

DATASET_URL = (
    "https://raw.githubusercontent.com/mohitgupta-omg/"
    "Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
)


def _parse_rows(rows: list[list[str]]) -> list[dict]:
    if not rows:
        return []
    header = [c.strip().lower() for c in rows[0]]
    has_header = True
    try:
        v1_idx = header.index("v1")
        v2_idx = header.index("v2")
    except ValueError:
        v1_idx, v2_idx = 0, 1
        has_header = False

    start = 1 if has_header else 0
    records = []
    seen = set()
    duplicates_removed = 0
    for r in rows[start:]:
        if len(r) <= max(v1_idx, v2_idx):
            continue
        label = r[v1_idx].strip().lower()
        msg = r[v2_idx].strip()
        if label in ("ham", "spam") and msg:
            key = (label, msg)
            if key in seen:
                duplicates_removed += 1
            seen.add(key)
            records.append({"label": label, "text": msg})
    return records


def load_dataset(fallback_path: Path) -> tuple[list[dict], str]:
    try:
        resp = requests.get(DATASET_URL, timeout=8)
        resp.raise_for_status()
        reader = csv.reader(resp.text.splitlines())
        records = _parse_rows(list(reader))
        if len(records) >= 50:
            return records, "UCI SMS Spam Collection (5,572 messages)"
    except requests.RequestException:
        pass

    with fallback_path.open("r", encoding="utf-8", newline="") as f:
        records = _parse_rows(list(csv.reader(f)))
        return records, "Local Fallback SMS Sample"


def build_bundle(fallback_path: Path) -> dict:
    records, source_name = load_dataset(fallback_path)
    dataset_map: dict[str, str] = {}
    ham_count = 0
    spam_count = 0

    for item in records:
        if item["label"] == "ham":
            ham_count += 1
        else:
            spam_count += 1
        norm = normalize_for_lookup(item["text"])
        if norm and norm not in dataset_map:
            dataset_map[norm] = item["label"]

    pipeline = train_and_evaluate_pipeline(records, random_state=42)

    return {
        "dataset": records,
        "dataset_map": dataset_map,
        "dataset_size": len(records),
        "dataset_ham_count": ham_count,
        "dataset_spam_count": spam_count,
        "source_name": source_name,
        **pipeline,
    }
