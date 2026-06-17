# yor-tts — Yoruba OmniVoice Fine-Tuning (`yo_ng` + Common Voice)

End-to-end pipeline for fine-tuning [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice)
on Nigerian Yoruba speech — **6,989 utterances, ~9.6 hours, 156 speakers**.

---

## What this is

- A reproducible Yoruba TTS workflow: **dataset prep → validation → Colab fine-tuning → inference**
- Merged dataset from two sources:
  - `yo_ng_female` + `yo_ng_male` — studio single-speaker recordings (CC BY-SA 4.0)
  - Mozilla Common Voice Yoruba — crowd-sourced multi-speaker clips (CC0)
- NFC-normalised Yoruba text that preserves all tonal diacritics (ẹ, ọ, ṣ, à, á …)
- Validation gate (`validate_data.py`) that catches broken audio, leaky splits, and
  encoding errors before they reach GPU training
- Colab notebook (`notebooks/compare_tts_colab.ipynb`) with full inline documentation

## What this is not

- Not a real-time TTS server — OmniVoice generates offline via zero-shot voice cloning
- Not a fork of any Kokoro or StyleTTS2 pipeline — those have been fully replaced

---

## Quick start

### 1. Local prep (already done — skip if uploading pre-built `data/`)

```bash
cd yor_tts
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-prep.txt

# Build dataset (yo_ng sources only; Common Voice already integrated)
python scripts/prepare_yo_ng.py --root . --out ./data

# Validate
python scripts/validate_data.py
# Expected: OK  |  utterances: 6989  |  hours: 9.60  |  speaker_key: 156
```

### 2. Upload to Google Drive

Upload these two folders to your Drive under `yor_tts/`:
```
data/           ← audio_24k/ + TSV manifests
scripts/        ← validate_data.py
```

### 3. Colab fine-tuning

Open `notebooks/compare_tts_colab.ipynb` in Google Colab and run all cells in order:

| Section | What it does |
|---------|-------------|
| 1. System deps | `apt-get` + `pip install` |
| 2. Config & Drive | Mount Drive, set `DATASET_ROOT` and `HF_USER` |
| 3. Copy & validate | Copy data to local SSD, check WAVs + manifests |
| 4. JSONL manifests | Convert TSVs → OmniVoice JSONL with NFC normalisation |
| 5. Diacritic audit | Verify tokenizer handles Yoruba tones correctly |
| 6. Install OmniVoice | Clone `k2-fsa/OmniVoice`, install, verify base LLM |
| 7. Tokenise | Extract HiggsAudio 8-codebook tokens → WebDataset shards |
| 8. Shard catalogue | Build `data.lst` index files |
| 9. Training config | GPU-adaptive batch size & precision → write JSON configs |
| 10. Fine-tune | `accelerate launch` → checkpoints saved to Drive |
| 11. Inference | Zero-shot voice cloning with best checkpoint |

---

## Repository layout

```
yor_tts/
├── data/
│   ├── audio_24k/             # 6,989 × 24 kHz mono WAV
│   ├── manifest_all.tsv       # master manifest (all utterances)
│   ├── train.tsv              # 6,192 rows
│   ├── val.tsv                # 399 rows  (4 yo_ng speakers)
│   └── test.tsv               # 398 rows  (4 yo_ng speakers)
├── docs/
│   └── DATA_PREP.md           # full data-prep reference
├── notebooks/
│   └── compare_tts_colab.ipynb  # OmniVoice Colab notebook
├── scripts/
│   ├── prepare_yo_ng.py       # yo_ng corpus prep
│   ├── integrate_common_voice.py  # Common Voice merge
│   ├── convert_proverb_parquet.py # Yoruba proverbs (offline)
│   └── validate_data.py       # pre-flight gate
├── omnivoice_finetuning_guide.md # Detailed step-by-step fine-tuning guide
└── requirements-prep.txt      # local prep dependencies
```

---

## Dataset details

| Source | Utterances | Hours | Speakers | Splits |
|--------|-----------|-------|----------|--------|
| yo_ng (studio) | 3,583 | ~5.35 h | 36 | train + val + test |
| Common Voice Yoruba | 3,406 | ~4.25 h | 120 | train only |
| **Total** | **6,989** | **~9.60 h** | **156** | — |

- **Val & test** contain only yo_ng single-speaker utterances (4 speakers each) for
  clean, consistent evaluation.
- ~730 text duplicates in train are intentional — same sentence, different speakers.
- All audio is **24 kHz mono PCM16 WAV**.

---

## Model

**[k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice)**

| Property | Value |
|----------|-------|
| Architecture | Qwen LLM + HiggsAudio 8-codebook VQ codec |
| Base model | `Qwen/Qwen3-0.6B` (verify against repo) |
| Tokeniser | `eustlb/higgs-audio-v2-tokenizer` |
| Training format | WebDataset `.tar` shards |
| Inference | Zero-shot voice cloning via reference audio |
| Output sample rate | 24 kHz |

---

## Requirements

### Colab runtime
- GPU: T4 minimum, A100 recommended
- Runtime: Python 3.10+, CUDA 12+

### Local prep
```
librosa, soundfile, numpy, huggingface_hub
```
Install: `pip install -r requirements-prep.txt`

---

## Fine-Tuning for ASR (Whisper / Qwen)

The Yoruba speech dataset prepared in this repository can be directly adapted to train **Automatic Speech Recognition (ASR)** models.

### 1. Whisper ASR Fine-Tuning
* **Requirement**: Whisper expects audio at **16 kHz**. You must resample the 24 kHz waveforms.
* **Hugging Face setup**:
  ```python
  from datasets import Dataset, Audio

  # Load TSV split and cast audio to 16 kHz
  dataset = Dataset.from_csv("data/train.tsv", sep="\t")
  dataset = dataset.rename_column("path_24k", "audio")
  dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
  ```

### 2. Qwen-Audio ASR Fine-Tuning
* **Requirement**: Qwen-Audio uses instruction chat format, embedding `<audio>` path tags.
* **Message format**:
  Map each TSV row to Qwen's training format:
  ```json
  {
    "messages": [
      {
        "role": "user",
        "content": "Transcribe the following speech: <audio>/content/yor_tts_work/data/audio_24k/yof_00295_01036172444.wav</audio>"
      },
      {
        "role": "assistant",
        "content": "Ìrẹsì àti ẹja ni èmi àti Elújọbí jẹ ní òwúrọ òní."
      }
    ]
  }
  ```

---

## License

| Asset | License |
|-------|---------|
| `yo_ng` corpus | CC BY-SA 4.0 |
| Mozilla Common Voice Yoruba | CC0 |
| Fine-tuned model derivatives | CC BY-SA 4.0 (follow upstream) |
