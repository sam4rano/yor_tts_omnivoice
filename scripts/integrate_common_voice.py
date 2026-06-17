#!/usr/bin/env python3
"""Integrate Common Voice Yoruba clips into the existing single-speaker dataset splits."""

import os
import sys
import csv
import json
import subprocess
import wave
from pathlib import Path

# Add script directory to path so we can import normalization logic
sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_data import normalize_yoruba_text


def get_wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    
    # Paths
    json_path = data_dir / "Binaryy_yoruba-common-voice_matches.json"
    clips_dir = data_dir / "clips_yoruba/clips_yoruba"
    if not clips_dir.exists():
        clips_dir = data_dir / "clips_yoruba"
        
    if not json_path.is_file():
        print(f"Error: Matched metadata file not found at {json_path}")
        print("Please run scripts/inspect_fast_parquet.py first.")
        sys.exit(1)
        
    if not clips_dir.exists():
        print(f"Error: Extracted clips directory not found at {clips_dir}")
        sys.exit(1)
        
    # Load JSON matches
    with open(json_path, "r", encoding="utf-8") as f:
        matches = json.load(f)
        
    print(f"Loaded {len(matches)} matched clips from metadata.")
    
    audio_24k = data_dir / "audio_24k"
    audio_48k = data_dir / "audio_48k"
    audio_24k.mkdir(exist_ok=True)
    audio_48k.mkdir(exist_ok=True)
    
    new_rows = []
    skipped = 0
    converted = 0
    
    for idx, (filename, info) in enumerate(matches.items()):
        src_mp3 = clips_dir / filename
        if not src_mp3.is_file():
            # Try to see if it's named without subfolder
            src_mp3 = data_dir / "clips_yoruba" / filename
            if not src_mp3.is_file():
                skipped += 1
                continue
            
        base_id = Path(filename).stem # e.g. common_voice_yo_38182619
        utt_id = f"cv_{base_id}"
        
        dst_24k = audio_24k / f"{utt_id}.wav"
        dst_48k = audio_48k / f"{utt_id}.wav"
        
        # Resample to 24kHz if not already done
        if not dst_24k.is_file():
            # ffmpeg -y -i input.mp3 -ar 24000 -ac 1 output.wav
            cmd = ["ffmpeg", "-y", "-i", str(src_mp3), "-ar", "24000", "-ac", "1", str(dst_24k)]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            converted += 1
            
        # Resample to 48kHz if not already done
        if not dst_48k.is_file():
            cmd = ["ffmpeg", "-y", "-i", str(src_mp3), "-ar", "48000", "-ac", "1", str(dst_48k)]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
        # Calculate duration
        try:
            duration = get_wav_duration(dst_24k)
        except Exception as e:
            print(f"Warning: Failed to get duration for {dst_24k}: {e}")
            continue
            
        # Standardize gender: female_feminine -> female, male_masculine -> male, else other
        gender = info.get("gender", "")
        if "female" in gender:
            gender_norm = "female"
        elif "male" in gender:
            gender_norm = "male"
        else:
            gender_norm = "other"
            
        # Construct speaker keys
        client_id = info.get("client_id", "unknown")
        spk_id = client_id[:8] if client_id else "unknown"
        spk_key = f"{gender_norm}_cv_{spk_id}"
        
        # Clean text
        sentence_clean = normalize_yoruba_text(info["sentence"])
        
        new_rows.append({
            "id": utt_id,
            "text_clean": sentence_clean,
            "path_48k": f"data/audio_48k/{utt_id}.wav",
            "path_24k": f"data/audio_24k/{utt_id}.wav",
            "speaker_id": f"cv_{spk_id}",
            "speaker_key": spk_key,
            "gender": gender_norm,
            "duration_sec": duration,
            "split": info.get("split", "train")
        })
        
        if (idx + 1) % 500 == 0:
            print(f"Processed {idx + 1} / {len(matches)} files...")
            
    print(f"\nCompleted audio conversion: converted {converted} files, skipped {skipped} missing files.")
    print(f"Formed {len(new_rows)} compliant dataset rows.")
    
    # ── Update Manifests ───────────────────────────────────────────────────
    manifest_types = ["manifest_all", "train", "val", "test"]
    manifest_data = {m: [] for m in manifest_types}
    
    # Load existing manifests
    for m in manifest_types:
        p = data_dir / f"{m}.tsv"
        if p.is_file():
            with p.open(encoding="utf-8") as f:
                manifest_data[m] = list(csv.DictReader(f, delimiter="\t"))
                
    # Keep track of existing IDs to prevent duplicates
    existing_ids = {m: {row["id"] for row in manifest_data[m]} for m in manifest_types}
    
    added_counts = {m: 0 for m in manifest_types}
    
    # Add new rows to manifests
    for r in new_rows:
        # Check validation constraint on duration and text length
        if r["duration_sec"] < 0.5 or r["duration_sec"] > 15.0 or len(r["text_clean"]) < 2:
            continue
            
        # Row format to write:
        # id, text_clean, path_48k, path_24k, speaker_id, speaker_key, gender, duration_sec
        row_dict = {
            "id": r["id"],
            "text_clean": r["text_clean"],
            "path_48k": r["path_48k"],
            "path_24k": r["path_24k"],
            "speaker_id": r["speaker_id"],
            "speaker_key": r["speaker_key"],
            "gender": r["gender"],
            "duration_sec": f"{r['duration_sec']:.4f}"
        }
        
        # Add to manifest_all
        if r["id"] not in existing_ids["manifest_all"]:
            manifest_data["manifest_all"].append(row_dict)
            existing_ids["manifest_all"].add(r["id"])
            added_counts["manifest_all"] += 1
            
        # Determine split
        split = r["split"]
        if split == "validation":
            split_m = "val"
        elif split == "test":
            split_m = "test"
        else: # train or other
            split_m = "train"
            
        # Add to respective split TSV
        if r["id"] not in existing_ids[split_m]:
            manifest_data[split_m].append(row_dict)
            existing_ids[split_m].add(r["id"])
            added_counts[split_m] += 1
            
    # Write manifests back
    headers = ["id", "text_clean", "path_48k", "path_24k", "speaker_id", "speaker_key", "gender", "duration_sec"]
    for m in manifest_types:
        p = data_dir / f"{m}.tsv"
        with p.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=headers, delimiter="\t")
            writer.writeheader()
            writer.writerows(manifest_data[m])
            
    print("\n--- Manifest Merge Results ---")
    for m in manifest_types:
        print(f"  {m}.tsv: Added {added_counts[m]} new entries. Total entries: {len(manifest_data[m])}")
        
    print("\n✅ Dataset integrated successfully!")


if __name__ == "__main__":
    main()
