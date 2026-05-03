# MOSS-TTS-Nano

<p align="center">
  <img src="./assets/images/OpenMOSS_Logo.png" height="70" align="middle" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="./assets/images/mosi-logo.png" height="50" align="middle" />
</p>

<div align="center">
  <a href="https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano"><img src="https://img.shields.io/badge/Huggingface-Models-orange?logo=huggingface"></a>
  <a href="https://modelscope.cn/models/openmoss/MOSS-TTS-Nano"><img src="https://img.shields.io/badge/ModelScope-Models-7B61FF?logo=modelscope&logoColor=white"></a>
  <a href="https://openmoss.github.io/MOSS-TTS-Nano-Demo/"><img src="https://img.shields.io/badge/Blog-View-blue"></a>
  <a href="https://arxiv.org/abs/2603.18090"><img src="https://img.shields.io/badge/Arxiv-2603.18090-red?logo=arxiv"></a>
  <a href="https://discord.gg/Xf3aXddCjc"><img src="https://img.shields.io/badge/Discord-Join-5865F2?logo=discord"></a>
</div>

[English](README.md) | [简体中文](README_zh.md)

MOSS-TTS-Nano is an open-source **multilingual tiny speech generation model** from [MOSI.AI](https://mosi.cn) and the [OpenMOSS team](https://www.open-moss.com/). At only **0.1B parameters** it is designed for **real-time speech generation**, runs directly on **CPU without a GPU**, and keeps the deployment stack simple enough for local demos, web serving, and edge integration.

---

## Contents

- [Project Structure](#project-structure)
- [Introduction](#introduction)
- [Supported Languages](#supported-languages)
- [Quickstart](#quickstart)
  - [Environment Setup](#environment-setup)
  - [Voice Clone — infer.py](#voice-clone--inferpy)
  - [Web Demo — app.py](#web-demo--apppy)
  - [ONNX CPU Inference](#onnx-cpu-inference)
  - [CLI](#cli)
- [German Fine-tuning Pipeline](#german-fine-tuning-pipeline)
  - [End-to-End Script](#end-to-end-script)
  - [Step-by-Step](#step-by-step)
  - [Training Configuration](#training-configuration)
  - [run_train.ps1 / run_train.sh](#run_trainps1--run_trainsh)
- [MOSS-Audio-Tokenizer-Nano](#moss-audio-tokenizer-nano)
- [MOSS-TTS Family](#moss-tts-family)
- [License](#license)
- [Citation](#citation)

---

## Project Structure

```
moss-tts-nano/
├── run_e2e.py                  # End-to-end pipeline: WAV → fine-tuned model
│
├── finetuning/                 # Training pipeline
│   ├── common.py               # Shared utilities (path resolution, JSONL I/O)
│   ├── dataset.py              # Dataset packing and collation for SFT
│   ├── prepare_data.py         # Codec-encode audio → JSONL with audio_codes
│   ├── sft.py                  # Supervised fine-tuning training loop
│   ├── verify.py               # Quick inference check on a checkpoint
│   ├── run_train.sh            # Bash pipeline wrapper (prepare + train)
│   ├── run_train.ps1           # PowerShell pipeline wrapper (Windows)
│   └── configs/
│       ├── accelerate_ddp_8gpu.yaml
│       ├── sft_de_v3.yaml      # German config v3 (cosine, lr=2e-5)
│       ├── sft_de_v4.yaml      # German config v4 (cosine, lr=5e-6)
│       ├── sft_de_v5.yaml      # German config v5 (linear, lr=1e-5)
│       └── sft_de_v6.yaml      # German config v6 (current recommended)
│
├── scripts/                    # Data preparation utilities
│   ├── download_audio.py       # Download audio from YouTube via yt-dlp
│   ├── transcribe_whisper.py   # Transcribe WAV → SRT (faster-whisper)
│   ├── segment_to_jsonl.py     # Split SRT + WAV → segments + JSONL manifest
│   ├── create_dataset_helper.py # Build JSONL from WAV+TXT pairs
│   ├── batch_generate.py       # Batch TTS generation from a checkpoint
│   └── plot_metrics.py         # Plot training metrics CSV
│
├── data/german/                # German training data
│   ├── raw/                    # full_audio.wav + full_audio.srt
│   ├── segments/               # Per-segment WAV files
│   ├── segments_interactive/   # Interactive voice samples
│   ├── german_train.jsonl      # Raw training manifest
│   ├── german_train_prepared.jsonl  # Prepared manifest with audio_codes
│   └── automotive_commands.jsonl    # Additional German text prompts
│
├── moss_tts_nano/              # Core inference library (CLI entry points)
├── onnx/                       # ONNX export scripts
├── assets/                     # Demo audio, images
├── models/                     # Downloaded model weights (gitignored)
├── output/                     # Training checkpoints (gitignored)
│
├── infer.py                    # PyTorch inference
├── infer_onnx.py               # ONNX inference
├── app.py                      # FastAPI web demo (PyTorch)
└── app_onnx.py                 # FastAPI web demo (ONNX)
```

---

## Introduction

<p align="center">
  <img src="./assets/images/concept.png" alt="MOSS-TTS-Nano concept" width="85%" />
</p>

MOSS-TTS-Nano focuses on the part of TTS deployment that matters most in practice: **small footprint**, **low latency**, **good enough quality for real-time products**, and **simple local setup**. It uses a pure autoregressive **Audio Tokenizer + LLM** pipeline.

### Main Features

- **Tiny model**: 0.1B parameters
- **Native 48 kHz stereo output**
- **Multilingual**: 20 languages out of the box
- **Pure autoregressive**: Audio Tokenizer + LLM, no diffusion
- **Streaming inference**: low first-packet latency
- **CPU-friendly**: runs on a 4-core CPU, no GPU required for inference
- **Long-text capable**: automatic chunked voice cloning
- **Fine-tunable**: SFT pipeline for custom language/voice adaptation

<p align="center">
  <img src="./assets/images/arch_moss_tts_nano.png" alt="MOSS-TTS-Nano architecture" width="80%" />
</p>

---

## Supported Languages

| Language | Code | Language | Code | Language | Code |
|---|---|---|---|---|---|
| Chinese | `zh` | English | `en` | German | `de` |
| Spanish | `es` | French | `fr` | Japanese | `ja` |
| Italian | `it` | Hungarian | `hu` | Korean | `ko` |
| Russian | `ru` | Persian | `fa` | Arabic | `ar` |
| Polish | `pl` | Portuguese | `pt` | Czech | `cs` |
| Danish | `da` | Swedish | `sv` | Greek | `el` |
| Turkish | `tr` | | | | |

---

## Quickstart

### Environment Setup

```bash
conda create -n moss-tts-nano python=3.12 -y
conda activate moss-tts-nano

git clone https://github.com/OpenMOSS/MOSS-TTS-Nano.git
cd MOSS-TTS-Nano

# Install pynini first (conda is the easiest path)
conda install -c conda-forge pynini=2.1.6.post1 -y
pip install git+https://github.com/WhizZest/WeTextProcessing.git

pip install -r requirements.txt
pip install -e .
```

> **Windows note**: `pynini` wheels for Windows can be found in [Issue #6](https://github.com/OpenMOSS/MOSS-TTS-Nano/issues/6). Install it before `requirements.txt`.

### Voice Clone — infer.py

```bash
python infer.py \
  --prompt-audio-path assets/audio/zh_1.wav \
  --text "欢迎关注模思智能、上海创智学院与复旦大学自然语言处理实验室。"
```

Output is written to `generated_audio/infer_output.wav`.

### Web Demo — app.py

```bash
python app.py
# Open http://127.0.0.1:18083
```

### ONNX CPU Inference

The ONNX version removes the PyTorch dependency at inference time and is ~2x faster on CPU.

```bash
# Basic inference
python infer_onnx.py \
  --prompt-audio-path assets/audio/zh_1.wav \
  --text "Welcome to the ONNX CPU demo."

# Web demo
python app_onnx.py
# Open http://127.0.0.1:18083
```

Models are downloaded automatically to `models/MOSS-TTS-Nano-100M-ONNX` and `models/MOSS-Audio-Tokenizer-Nano-ONNX` on first run.

For CUDA ONNX:
```bash
pip uninstall -y onnxruntime
pip install "onnxruntime-gpu>=1.20.0"
python infer_onnx.py --execution-provider cuda ...
```

### CLI

After `pip install -e .`:

```bash
# PyTorch backend
moss-tts-nano generate \
  --prompt-speech assets/audio/zh_1.wav \
  --text "Hello, world."

# ONNX backend (CPU)
moss-tts-nano generate --backend onnx \
  --prompt-speech assets/audio/zh_1.wav \
  --text "Hello, world."

# Launch web demo
moss-tts-nano serve
moss-tts-nano serve --backend onnx
```

---

## German Fine-tuning Pipeline

Training requires a **CUDA GPU**. Inference after training works on CPU.

Additional dependencies for data preparation:

```bash
pip install faster-whisper pydub yt-dlp
```

### End-to-End Script

`run_e2e.py` orchestrates all four steps from a raw WAV file to a fine-tuned checkpoint. Each step is automatically skipped if its output already exists.

```bash
# Full pipeline from scratch (place your audio at data/german/raw/full_audio.wav first)
python run_e2e.py

# Resume from segmentation (SRT already exists)
python run_e2e.py --skip-transcribe

# Resume from training (segments + prepared JSONL already exist)
python run_e2e.py --skip-transcribe --skip-segment --skip-prepare

# Force re-run all steps
python run_e2e.py --force

# Use a specific training config
python run_e2e.py --config finetuning/configs/sft_de_v6.yaml

# Multi-GPU
python run_e2e.py --accelerate-config finetuning/configs/accelerate_ddp_8gpu.yaml
```

Key options:

| Flag | Default | Description |
|---|---|---|
| `--audio` | `data/german/raw/full_audio.wav` | Source audio |
| `--config` | `finetuning/configs/sft_de_v6.yaml` | Training YAML |
| `--min-duration-ms` | `1000` | Skip segments shorter than N ms |
| `--max-duration-ms` | `15000` | Skip segments longer than N ms |
| `--force` | off | Re-run all steps |

### Step-by-Step

**Step 1 — Transcribe** (faster-whisper → SRT):

```bash
python scripts/transcribe_whisper.py \
  --audio-path data/german/raw/full_audio.wav \
  --output-srt data/german/raw/full_audio.srt
```

**Step 2 — Segment** (SRT + WAV → segments + JSONL):

```bash
python scripts/segment_to_jsonl.py \
  --input-audio  data/german/raw/full_audio.wav \
  --input-srt    data/german/raw/full_audio.srt \
  --output-dir   data/german/segments \
  --output-jsonl data/german/german_train.jsonl
```

Segments shorter than 1 s or longer than 15 s are automatically skipped. Adjust with `--min-duration-ms` / `--max-duration-ms`.

**Step 3 — Prepare** (encode audio with codec → JSONL with `audio_codes`):

```bash
accelerate launch finetuning/prepare_data.py \
  --input-jsonl  data/german/german_train.jsonl \
  --output-jsonl data/german/german_train_prepared.jsonl
```

**Step 4 — Train**:

```bash
accelerate launch finetuning/sft.py \
  --config finetuning/configs/sft_de_v6.yaml \
  --train-jsonl data/german/german_train_prepared.jsonl
```

**Verify a checkpoint**:

```bash
python finetuning/verify.py \
  --checkpoint output/de_v6/checkpoint-last \
  --text "Hey Audi, aktiviere die Sitzheizung vorne links auf Stufe drei." \
  --prompt-audio-path data/german/segments/seg_0.wav
```

### Training Configuration

Configs live in `finetuning/configs/`. The current recommended config is `sft_de_v6.yaml`:

```yaml
num_epochs: 30
per_device_batch_size: 2
learning_rate: 0.00001
lr_scheduler_type: "linear"
warmup_ratio: 0.03
channelwise_loss_weight: "1,32"   # text:audio loss ratio
max_length: 1024
```

> **Tip:** If you see many "trimming audio" warnings during training, your segments are too long. Re-run `segment_to_jsonl.py` with `--max-duration-ms 10000` or increase `--max-length` in the config.

### run_train.ps1 / run_train.sh

Both scripts run `prepare_data.py` then `sft.py` and support multi-GPU via accelerate.

**PowerShell (Windows):**

```powershell
.\finetuning\run_train.ps1 `
    -RawJsonl      data/german/german_train.jsonl `
    -PreparedJsonl data/german/german_train_prepared.jsonl `
    -OutputDir     output/de_v6 `
    -TrainExtraArgs "--config finetuning/configs/sft_de_v6.yaml"
```

Skip the prepare step if the prepared JSONL already exists:

```powershell
.\finetuning\run_train.ps1 -SkipPrepare `
    -TrainJsonl  data/german/german_train_prepared.jsonl `
    -OutputDir   output/de_v6 `
    -TrainExtraArgs "--config finetuning/configs/sft_de_v6.yaml"
```

**Bash (Linux/macOS):**

```bash
RAW_JSONL=data/german/german_train.jsonl \
PREPARED_JSONL=data/german/german_train_prepared.jsonl \
OUTPUT_DIR=output/de_v6 \
TRAIN_EXTRA_ARGS_STR="--config finetuning/configs/sft_de_v6.yaml" \
bash finetuning/run_train.sh
```

---

## MOSS-Audio-Tokenizer-Nano

**MOSS-Audio-Tokenizer-Nano** is the discrete audio codec used by MOSS-TTS-Nano. It is built on the **Cat** (Causal Audio Tokenizer with Transformer) architecture — a CNN-free, causal Transformer tokenizer.

Key specs:
- ~20M parameters
- 48 kHz input/output, stereo
- 12.5 Hz token stream
- RVQ with 16 codebooks (0.125–2 kbps variable bitrate)

| Model | Hugging Face | ModelScope |
|:-----:|:------------:|:----------:|
| **MOSS-Audio-Tokenizer-Nano** | [![HF](https://img.shields.io/badge/Huggingface-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-Audio-Tokenizer-Nano) |

<p align="center">
  <img src="./assets/images/arch_moss_audio_tokenizer_nano.png" width="100%" />
</p>

For reconstruction quality benchmarks and detailed setup see the [MOSS-Audio-Tokenizer repository](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer).

---

## MOSS-TTS Family

<p align="center">
  <img src="./assets/images/moss_tts_family.jpeg" width="85%" />
</p>

| Model | Architecture | Size | Hugging Face |
|---|---|---:|---|
| **MOSS-TTS** | MossTTSDelay | 8B | [![HF](https://img.shields.io/badge/HF-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-TTS) |
| **MOSS-TTS-Local-Transformer** | MossTTSLocal | 1.7B | [![HF](https://img.shields.io/badge/HF-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer) |
| **MOSS-TTSD-v1.0** | MossTTSDelay | 8B | [![HF](https://img.shields.io/badge/HF-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-TTSD-v1.0) |
| **MOSS-VoiceGenerator** | MossTTSDelay | 1.7B | [![HF](https://img.shields.io/badge/HF-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-VoiceGenerator) |
| **MOSS-SoundEffect** | MossTTSDelay | 8B | [![HF](https://img.shields.io/badge/HF-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect) |
| **MOSS-TTS-Realtime** | MossTTSRealtime | 1.7B | [![HF](https://img.shields.io/badge/HF-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Realtime) |

---

## License

See the [`LICENSE`](./LICENSE) file.

## Citation

```bibtex
@misc{openmoss2026mossttsnano,
  title={MOSS-TTS-Nano},
  author={OpenMOSS Team},
  year={2026},
  howpublished={GitHub repository},
  url={https://github.com/OpenMOSS/MOSS-TTS-Nano}
}
```

```bibtex
@misc{gong2026mossttstechnicalreport,
  title={MOSS-TTS Technical Report},
  author={Yitian Gong and Botian Jiang and Yiwei Zhao and others},
  year={2026},
  eprint={2603.18090},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2603.18090}
}
```

```bibtex
@misc{gong2026mossaudiotokenizer,
  title={MOSS-Audio-Tokenizer: Scaling Audio Tokenizers for Future Audio Foundation Models},
  author={Yitian Gong and Kuangwei Chen and Zhaoye Fei and others},
  year={2026},
  eprint={2602.10934},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2602.10934}
}
```

[![Star History Chart](https://api.star-history.com/svg?repos=OpenMOSS/MOSS-TTS-Nano&type=Date)](https://star-history.com/#OpenMOSS/MOSS-TTS-Nano&Date)
