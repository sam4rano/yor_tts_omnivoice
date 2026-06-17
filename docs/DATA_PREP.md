# Yoruba Dataset Preparation — Reference

This document describes the local data-preparation pipeline that turns the raw
`yo_ng_female/`, `yo_ng_male/`, and Mozilla Common Voice Yoruba clips into the
**OmniVoice-ready** dataset under `data/`.

---

## Pipeline overview

```
yo_ng_female/  yo_ng_male/  clips_yoruba/ (Common Voice)
        │              │              │
        └──────────────┴──────────────┘
                       │
           scripts/prepare_yo_ng.py
           scripts/integrate_common_voice.py
                       │
               data/audio_24k/         ← 6,989 × 24 kHz mono WAV
               data/manifest_all.tsv   ← master manifest
               data/train.tsv          ← 6,192 utterances
               data/val.tsv            ← 399 utterances  (4 speakers, clean)
               data/test.tsv           ← 398 utterances  (4 speakers, clean)
                       │
           scripts/validate_data.py → OK
                       │
             Upload data/ to Google Drive
                       │
           notebooks/compare_tts_colab.ipynb
```

---

## Dataset statistics (post-prep)

| Metric | Value |
|--------|-------|
| Total utterances | **6,989** |
| Total duration | **~9.60 h** |
| Unique `speaker_key` values | **156** |
| Train utterances | 6,192 |
| Val utterances | 399 |
| Test utterances | 398 |
| Audio format | 24 kHz mono PCM16 WAV |

---

## Step 1 — `scripts/prepare_yo_ng.py`

Converts the raw `yo_ng_female/` and `yo_ng_male/` corpora.

```bash
python scripts/prepare_yo_ng.py --root . --out ./data
```

**What it does:**

- Reads `line_index.tsv` from each gender folder
- Strips prosody tags (`[breath]`, `[snap]`, `[abrupt]`, `[hesitation]`, `[external]`)
- NFC-normalises text and repairs spaced combining marks (corpus encoding bugs)
- Resamples audio to **24 kHz mono** → `data/audio_24k/`
- Assigns `speaker_key = f"{gender}_{speaker_id}"` (avoids ID collision across genders)
- Performs speaker-disjoint splits:  first 4 speakers → val, next 4 → test, rest → train

---

## Step 2 — `scripts/integrate_common_voice.py`

Matches and merges the Mozilla Common Voice Yoruba clips.

```bash
python scripts/integrate_common_voice.py --root .
```

**What it does:**

- Reads HuggingFace parquet metadata to find transcript ↔ clip matches
- Resamples matched `.mp3` clips to 24 kHz mono WAV → `data/audio_24k/`
- Assigns anonymous `speaker_key` values (`female_cv_XXXXXXXX`, `male_cv_XXXXXXXX`,
  `other_cv_XXXXXXXX`) from Common Voice demographic tags
- Appends all matched rows to `data/manifest_all.tsv` and `data/train.tsv`
  (Common Voice speakers are **not** in val/test — those remain single-source)

---

## Step 3 — `scripts/validate_data.py`

Pre-flight gate before uploading to Colab.

```bash
python scripts/validate_data.py
```

**Checks performed:**

| Check | Detail |
|-------|--------|
| Utterance count | Must be 6,989 |
| Total hours | ~9.60 ± 0.15 h |
| Required columns | `id`, `text_clean`, `path_24k`, `speaker_key`, `gender`, `duration_sec` |
| No leftover `[tags]` | Any `[...]` in `text_clean` → fail |
| No double spaces | Whitespace hygiene |
| NFC normalisation | `text_clean == NFC(text_clean)` |
| `speaker_key` prefix | Must start with `{gender}_` |
| WAV exists | Every `path_24k` file on disk |
| Speaker leakage | No `speaker_key` shared between `train.tsv` and `val`/`test.tsv` |

Expected output:
```
OK
  utterances: 6989
  hours: 9.60
  speaker_key: 156
```

---

## Output directory layout

```
data/
├── manifest_all.tsv       # all 6,989 utterances
├── train.tsv              # 6,192 rows
├── val.tsv                # 399 rows   (4 yo_ng speakers)
├── test.tsv               # 398 rows   (4 yo_ng speakers)
└── audio_24k/             # 6,989 × 24 kHz PCM16 mono WAV
```

---

## Speaker identity

| Field | Example | Used for |
|-------|---------|----------|
| `speaker_id` | `06136` | Source ID from filename |
| `gender` | `female` / `male` / `other` | Demographic tag |
| `speaker_key` | `female_06136` | Training conditioning & split integrity |

**Always use `speaker_key`**, not raw `speaker_id` (numeric IDs collide across genders).

---

## Splits design

- `val.tsv` and `test.tsv` contain only **yo_ng single-speaker** utterances (4 speakers each)
  for clean, consistent evaluation metrics.
- All Common Voice utterances go into `train.tsv` only.
- ~730 text duplicates in `train.tsv` are **intentional**: the same sentence recorded by
  different speakers improves multi-speaker generalisation.

---

## Handoff to Colab

1. Confirm `validate_data.py` → `OK`
2. Upload `data/` and `scripts/` folders to Google Drive under your `yor_tts/` directory
3. Open `notebooks/compare_tts_colab.ipynb` in Google Colab
4. Set `DATASET_ROOT` to your Drive path and run all cells top to bottom

---

## Related files

| Path | Role |
|------|------|
| `scripts/prepare_yo_ng.py` | yo_ng corpus → 24 kHz WAV + manifests |
| `scripts/integrate_common_voice.py` | Common Voice Yoruba → merged manifests |
| `scripts/convert_proverb_parquet.py` | Yoruba proverb parquet conversion (offline) |
| `scripts/validate_data.py` | Pre-flight gate |
| `notebooks/compare_tts_colab.ipynb` | OmniVoice fine-tuning Colab notebook |
| `requirements-prep.txt` | Python prep dependencies |

---

## License

The `yo_ng` corpus is **CC BY-SA 4.0**.  
Mozilla Common Voice data is **CC0**.  
Prepared manifests and fine-tuned model derivatives should preserve attribution.
