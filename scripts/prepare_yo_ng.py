#!/usr/bin/env python3
"""Prepare yo_ng_female + yo_ng_male for Kokoro fine-tuning."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_data import normalize_yoruba_text

try:
    import librosa
    import soundfile as sf
except ImportError as e:
    raise SystemExit("Install: pip install librosa soundfile") from e

TAG_RE = re.compile(
    r"\[(?:snap|breath|external|abrupt|hesitation)\]\s*",
    re.IGNORECASE,
)
_WS_RE = re.compile(r"\s+")
SR_CANONICAL = 48_000
SR_KOKORO = 24_000


def clean_text(text: str) -> str:
    text = TAG_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    return normalize_yoruba_text(text)


def speaker_id(utt_id: str) -> str:
    parts = utt_id.split("_")
    return parts[1] if len(parts) >= 2 else "unknown"


def speaker_key(gender: str, sid: str) -> str:
    return f"{gender}_{sid}"


def load_tsv(tsv_path: Path, gender: str, src_dir: Path) -> list[dict]:
    rows = []
    with tsv_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            utt_id, text = line.split("\t", 1)
            wav = src_dir / f"{utt_id}.wav"
            if not wav.exists():
                continue
            sid = speaker_id(utt_id)
            rows.append(
                {
                    "id": utt_id,
                    "text_raw": text,
                    "text_clean": clean_text(text),
                    "wav_src": wav,
                    "speaker_id": sid,
                    "speaker_key": speaker_key(gender, sid),
                    "gender": gender,
                }
            )
    return rows


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sr, subtype="PCM_16")


def process_audio(src: Path, out_48k: Path, out_24k: Path) -> float:
    y, sr = librosa.load(src, sr=None, mono=True)
    if sr != SR_CANONICAL:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR_CANONICAL)
    peak = np.max(np.abs(y)) or 1.0
    if peak > 0.99:
        y = y * (0.99 / peak)
    write_wav(out_48k, y, SR_CANONICAL)
    y24 = librosa.resample(y, orig_sr=SR_CANONICAL, target_sr=SR_KOKORO)
    write_wav(out_24k, y24, SR_KOKORO)
    return len(y24) / SR_KOKORO


def speaker_disjoint_split(
    rows: list[dict], val_speakers: int = 4, test_speakers: int = 4, seed: int = 42
) -> tuple[list[dict], list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    speakers = sorted({r["speaker_key"] for r in rows})
    rng.shuffle(speakers)
    val_set = set(speakers[:val_speakers])
    test_set = set(speakers[val_speakers : val_speakers + test_speakers])
    train, val, test = [], [], []
    for r in rows:
        sk = r["speaker_key"]
        if sk in test_set:
            test.append(r)
        elif sk in val_set:
            val.append(r)
        else:
            train.append(r)
    return train, val, test


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(
            [
                "id",
                "text_clean",
                "path_48k",
                "path_24k",
                "speaker_id",
                "speaker_key",
                "gender",
                "duration_sec",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r["id"],
                    r["text_clean"],
                    r["path_48k"],
                    r["path_24k"],
                    r["speaker_id"],
                    r["speaker_key"],
                    r["gender"],
                    f"{r['duration_sec']:.4f}",
                ]
            )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--val-speakers", type=int, default=4)
    p.add_argument("--test-speakers", type=int, default=4)
    p.add_argument(
        "--manifests-only",
        action="store_true",
        help="Refresh manifests from TSV without re-encoding audio",
    )
    args = p.parse_args()
    root = args.root
    out = args.out or root / "data"
    female_dir = root / "yo_ng_female"
    male_dir = root / "yo_ng_male"

    rows = load_tsv(female_dir / "line_index.tsv", "female", female_dir)
    rows += load_tsv(male_dir / "line_index.tsv", "male", male_dir)

    audio_48k = out / "audio_48k"
    audio_24k = out / "audio_24k"
    existing: dict[str, dict[str, str]] = {}
    manifest_path = out / "manifest_all.tsv"
    if args.manifests_only and manifest_path.is_file():
        existing = {
            row["id"]: row
            for row in csv.DictReader(manifest_path.open(encoding="utf-8"), delimiter="\t")
        }

    for r in rows:
        r["path_48k"] = str(audio_48k / f"{r['id']}.wav")
        r["path_24k"] = str(audio_24k / f"{r['id']}.wav")
        old = existing.get(r["id"])
        if old and Path(old["path_24k"]).is_file():
            r["path_48k"] = old["path_48k"]
            r["path_24k"] = old["path_24k"]
            r["duration_sec"] = float(old["duration_sec"])
        else:
            r["duration_sec"] = process_audio(
                r["wav_src"], Path(r["path_48k"]), Path(r["path_24k"])
            )

    rows = [r for r in rows if 0.5 <= r["duration_sec"] <= 15.0 and len(r["text_clean"]) >= 2]
    train, val, test = speaker_disjoint_split(
        rows, val_speakers=args.val_speakers, test_speakers=args.test_speakers
    )

    write_manifest(out / "manifest_all.tsv", rows)
    write_manifest(out / "train.tsv", train)
    write_manifest(out / "val.tsv", val)
    write_manifest(out / "test.tsv", test)

    print(f"Total: {len(rows)} utts, {sum(r['duration_sec'] for r in rows)/3600:.2f} h")
    print(f"Train/val/test: {len(train)}/{len(val)}/{len(test)}")
    print(f"Unique speaker_key: {len({r['speaker_key'] for r in rows})}")
    print(f"Wrote manifests under {out}")


if __name__ == "__main__":
    main()
