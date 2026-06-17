#!/usr/bin/env python3
"""Validate prepared Yoruba dataset manifests and audio existence for OmniVoice fine-tuning."""

from __future__ import annotations

import argparse
import csv
import re
import sys
import unicodedata
from pathlib import Path

TAG_RE = re.compile(r"\[[^\]]+\]")
EXPECTED_UTTS = 6989
EXPECTED_HOURS = 9.60
HOURS_TOL = 0.15


def normalize_yoruba_text(text: str) -> str:
    return unicodedata.normalize("NFC", text.strip())


def check_manifest(path: Path) -> list[str]:
    errors: list[str] = []
    rows = list(csv.DictReader(path.open(encoding="utf-8"), delimiter="\t"))
    if not rows:
        return [f"{path}: empty manifest"]

    required = {"id", "text_clean", "path_24k", "speaker_key", "gender", "duration_sec"}
    if not required.issubset(rows[0].keys()):
        errors.append(f"{path}: missing columns {required - set(rows[0].keys())}")

    keys = set()
    for row in rows:
        if TAG_RE.search(row["text_clean"]):
            errors.append(f"{row['id']}: annotation tag left in text_clean")
        if "  " in row["text_clean"]:
            errors.append(f"{row['id']}: double space in text_clean")
        if row["text_clean"] != normalize_yoruba_text(row["text_clean"]):
            errors.append(f"{row['id']}: text_clean not NFC-normalized")

        sk = row["speaker_key"]
        if not sk.startswith(f"{row['gender']}_"):
            errors.append(f"{row['id']}: speaker_key {sk!r} mismatch gender {row['gender']}")

        wav = path.parent.parent / row["path_24k"]
        if not wav.is_file():
            errors.append(f"{row['id']}: missing {row['path_24k']}")

        if sk in keys:
            pass
        keys.add(sk)

    return errors


def check_splits(data: Path) -> list[str]:
    errors: list[str] = []
    train_keys = {
        r["speaker_key"]
        for r in csv.DictReader((data / "train.tsv").open(encoding="utf-8"), delimiter="\t")
    }
    for split in ("val", "test"):
        for row in csv.DictReader((data / f"{split}.tsv").open(encoding="utf-8"), delimiter="\t"):
            if row["speaker_key"] in train_keys:
                errors.append(f"speaker leakage: {row['speaker_key']} in train and {split}")
    return errors


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--data", type=Path, default=None)
    args = p.parse_args()
    data = args.data or args.root / "data"
    errors: list[str] = []

    manifest = data / "manifest_all.tsv"
    if not manifest.is_file():
        errors.append(f"Missing {manifest}")
        print("\n".join(errors))
        sys.exit(1)

    rows = list(csv.DictReader(manifest.open(encoding="utf-8"), delimiter="\t"))
    total_h = sum(float(r["duration_sec"]) for r in rows) / 3600
    if abs(total_h - EXPECTED_HOURS) > HOURS_TOL:
        errors.append(f"Total hours {total_h:.2f} outside ~{EXPECTED_HOURS}h tolerance")
    if len(rows) != EXPECTED_UTTS:
        errors.append(f"Utterance count {len(rows)} != expected {EXPECTED_UTTS}")

    errors.extend(check_manifest(manifest))
    for split in ("train", "val", "test"):
        sp = data / f"{split}.tsv"
        if sp.is_file():
            errors.extend(check_manifest(sp))
    if (data / "train.tsv").is_file() and (data / "val.tsv").is_file():
        errors.extend(check_splits(data))

    if errors:
        print(f"FAILED ({len(errors)} issues):")
        for e in errors[:30]:
            print(f"  - {e}")
        if len(errors) > 30:
            print(f"  ... and {len(errors) - 30} more")
        sys.exit(1)

    print("OK")
    print(f"  utterances: {len(rows)}")
    print(f"  hours: {total_h:.2f}")
    print(f"  speaker_key: {len({r['speaker_key'] for r in rows})}")


if __name__ == "__main__":
    main()
