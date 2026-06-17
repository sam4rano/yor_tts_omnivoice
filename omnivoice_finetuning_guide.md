# Yoruba TTS Fine-Tuning Pipeline: k2-fsa/OmniVoice

This document outlines the step-by-step pipeline used to fine-tune **OmniVoice** on a combined Yoruba dataset of approximately **9.6 hours** (~6,989 utterances), utilizing zero-shot voice cloning to support both male and female voice generation.

---

## 1. Datasets & Credits

The training dataset was compiled from two primary open-source resources:
1. **IroyinSpeech**: A crowd-sourced Yoruba speech corpus containing read news and speech recordings.
2. **Google Yoruba Speech Dataset (OpenSLR 86)**: A high-quality read speech corpus designed for TTS, available at [OpenSLR Resource 86](https://openslr.trmal.net/resources/86/about.html).

---

## 2. Phase 1: Data Engineering & Audio Preprocessing

To train the HiggsAudio tokenizer and the autoregressive LLM, the raw data was prepared as follows:

* **Audio Standardization**:
  * Resampled all `.wav` recordings to **24,000 Hz (24 kHz)** mono PCM, matching the canonical sampling rate expected by the HiggsAudio codec.
  * Filtered out utterances shorter than `0.5` seconds or longer than `15.0` seconds to stabilize gradient updates and prevent GPU memory allocation failures.
* **Diacritic Audit & NFC Normalisation**:
  * Yoruba is a tonal language using diacritics (`ẹ`, `ọ`, `ṣ`, grave `à` for low tone, acute `á` for high tone). 
  * The dataset was normalized to **Unicode Normalization Form C (NFC)**. This ensures that a character like `ẹ` is represented as a single precomposed character rather than split into base `e` + combining dot below (`\u0323`), forcing the Qwen LLM tokenizer to map characters to consistent token IDs.
* **Speaker-Disjoint Splitting**:
  * The dataset was split into `train` (90%), `val` (5%), and `test` (5%).
  * Splitting was performed at the **speaker level** (`speaker_key` column) rather than randomly. This prevents "speaker leakage" (i.e. having the same speaker's voice in both the train and validation sets), which is crucial for evaluating true zero-shot voice cloning capabilities.

---

## 3. Phase 2: Tokenization & WebDataset Sharding

OmniVoice runs fine-tuning over discrete audio tokens rather than raw spectrograms. 

1. **HiggsAudio Tokenization**:
   We ran `omnivoice.scripts.extract_audio_tokens` to pass raw waveforms through the `eustlb/higgs-audio-v2-tokenizer` model, extracting **8-codebook discrete tokens** for each utterance.
2. **Sharding**:
   The audio tokens and text transcripts were packed into **WebDataset tar shards** (`shard-000000.tar`) containing up to 1,000 samples each, alongside matching `.jsonl` metadata files (`shard-000000.jsonl`). Sharding prevents disk I/O bottlenecks during training by reading sequential chunks of files.

---

## 4. Phase 3: Manifest Construction (`data.lst`)

A critical bottleneck in the pipeline was the construction of the shard index files (`data.lst`).

* **Expected Format (Space-Separated)**:
  OmniVoice's data loader (`prepare_data_manifests_from_json`) expects `data.lst` to contain space-separated lines listing the absolute file paths, the count of items in the shard, and the total duration in seconds:
  ```text
  /path/to/shard-000000.tar /path/to/shard-000000.jsonl num_items num_seconds
  ```
* **Corrected Script Logic**:
  Section 8 in the notebook was updated to read each shard's `.jsonl` metadata file to dynamically count the items and sum their `"audio_duration"` metadata entries, writing out the correct space-separated formatting:
  ```python
  import glob, json
  from pathlib import Path

  # Read each JSONL shard file, count items, sum duration, and output space-separated lines
  for split in ('train', 'dev'):
      shard_dir = token_dir / split
      shards = sorted(glob.glob(str(shard_dir / '*.jsonl')))
      lines = []
      for jsonl_path_str in shards:
          jsonl_path = Path(jsonl_path_str)
          tar_path = jsonl_path.with_suffix('.tar')
          num_items = 0
          total_duration = 0.0
          with open(jsonl_path, 'r', encoding='utf-8') as f:
              for line in f:
                  if line.strip():
                      num_items += 1
                      meta = json.loads(line)
                      total_duration += meta.get('audio_duration', 1.0)
          lines.append(f"{tar_path} {jsonl_path} {num_items} {total_duration:.3f}")
      (shard_dir / 'data.lst').write_text('\n'.join(lines) + '\n')
  ```

---

## 5. Phase 4: Configurations & Acceleration Setup

* **Training Configs (`train_config_finetune.json`)**:
  * Set `llm_name_or_path` to `"Qwen/Qwen3-0.6B"`.
  * Set `init_from_checkpoint` to `"k2-fsa/OmniVoice"` to inherit pretrained weights.
  * Specified batch token sizes (`16384` for standard GPUs, `32768` for A100s) and gradient accumulation steps (`2`).
* **Distributed Launcher**:
  * Configured `accelerate` (e.g. `bf16` mixed precision for Ampere GPUs, `fp16` for Turing/T4 GPUs) to maximize memory utilization and speed up training loops.

---

## 6. Phase 5: Multi-Voice Zero-Shot Inference

OmniVoice performs voice cloning dynamically at inference. We updated Section 11 of the notebook to dynamically parse the gender split from the validation TSV and extract both a **male** and a **female** speaker reference clip.

When generating, passing the female reference audio will result in a female output, and passing the male reference audio will result in a male output:

```python
for gender, ref in REFERENCES.items():
    audio = model.generate(text="Ẹ kú àárọ̀.", ref_audio=ref['audio_path'], ref_text=ref['text'])
    sf.write(f"generated_{gender}.wav", audio[0], 24000)
```

---

## 7. Model Card & Hugging Face Push

To upload the model card to Hugging Face, run the following Python code in your Colab notebook after installing `huggingface_hub`:

```python
from huggingface_hub import ModelCard

HF_REPO = 'Sam4rano/omnivoice-yoruba-ng'

card_text = f"""
---
language:
- yo
tags:
- text-to-speech
- omnivoice
- yoruba
license: apache-2.0
datasets:
- iroyinspeech
- openSLR-86
---

# OmniVoice Yoruba Fine-tune

This model is a fine-tuned version of `k2-fsa/OmniVoice` on a Yoruba speech dataset.

## Training Data
* **Total Duration:** ~9.6 hours of Yoruba speech
* **Utterances:** 6,989
* **Sampling Rate:** 24 kHz
* **Data Sources:** 
  * **IroyinSpeech** dataset
  * **Google Yoruba Speech Dataset (OpenSLR 86)**

## Credits
* Special thanks to the creators of the **IroyinSpeech** corpus and the contributors/maintainers of the **Google Yoruba Speech Dataset** on OpenSLR.

## Usage & Voice Selection (Zero-shot Voice Cloning)

You can generate speech in a **male** or **female** voice (or target a specific speaker) by providing a short reference audio clip (5–10 seconds) of the desired speaker.

```python
from omnivoice import OmniVoice
import soundfile as sf

# Load the fine-tuned model
model = OmniVoice.from_pretrained("{HF_REPO}")

# 1. Choose your reference audio (controls the speaker voice identity)
# For a female voice:
ref_audio_path = "path/to/female_reference.wav"
ref_text = "The exact text transcription spoken in the reference audio."

# Or swap for a male voice:
# ref_audio_path = "path/to/male_reference.wav"
# ref_text = "The exact text transcription spoken in the reference audio."

# 2. Synthesize Yoruba Speech
audio = model.generate(
    text="Ẹ kú àárọ̀.", 
    ref_audio=ref_audio_path, 
    ref_text=ref_text
)

# 3. Save output
sf.write("output.wav", audio[0], 24000)
```
"""

print(f"Creating Model Card for {HF_REPO}...")
card = ModelCard(card_text)
card.push_to_hub(HF_REPO)
print(f"✅ Model card successfully pushed to https://huggingface.co/{HF_REPO}")
```
