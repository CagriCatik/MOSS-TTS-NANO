# MOSS-TTS-Nano

This repository is an experimental adaptation of [OpenMOSS/MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano) for local speech synthesis, German-language fine-tuning and CPU deployment.

MOSS-TTS-Nano is a multilingual autoregressive text-to-speech model developed by the OpenMOSS team and MOSI.AI. The original model has approximately 100 million parameters and supports 48 kHz stereo audio generation.

## Repository structure

| Path | Purpose |
| --- | --- |
| `moss_tts_nano/` | Inference runtimes and shared utilities |
| `infer.py` | PyTorch inference |
| `infer_onnx.py` | ONNX Runtime inference |
| `finetuning/` | Dataset encoding, supervised fine-tuning and checkpoint verification |
| `finetuning/configs/sft_de.yaml` | German training configuration |
| `scripts/` | Transcription, segmentation, batch generation, ONNX export and metrics |
| `demos/` | Interactive and batch inference examples |
| `server/` | FastAPI applications |
| `onnx/` | ONNX tooling |
| `data/` | Dataset workspace |
| `models/` | Model workspace |

## Installation

Python 3.12 is recommended. Run the following commands from a terminal:

```bash
git clone https://github.com/CagriCatik/MOSS-TTS-NANO.git
cd MOSS-TTS-NANO

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment using `.\.venv\Scripts\Activate.ps1`.

For CUDA training, install the PyTorch build compatible with your GPU and driver. The requirements file pins PyTorch and TorchAudio to version 2.7.0. Optional Chinese and Japanese text normalization dependencies are described in [requirements.txt](requirements.txt).

## Inference

Run examples from the repository root. Supply your own reference recording where required, and obtain the appropriate model weights from the upstream model repositories.

### PyTorch

```bash
python infer.py \
  --checkpoint OpenMOSS-Team/MOSS-TTS-Nano \
  --mode continuation \
  --device cpu \
  --text "Guten Morgen. Dies ist ein Test der Sprachsynthese." \
  --output-audio-path generated_audio/torch.wav
```

For reference-conditioned synthesis, use `--mode voice_clone` and provide `--prompt-audio-path path/to/reference.wav`.

### ONNX Runtime

```bash
python infer_onnx.py \
  --execution-provider cpu \
  --cpu-threads 4 \
  --text "Guten Morgen. Dies ist ein Test der Sprachsynthese." \
  --output-audio-path generated_audio/onnx.wav
```

Use `--model-dir` to select a local ONNX model, including an exported fine-tuned model.

### Web application

```bash
python -m server.app
# Alternatively:
python -m server.app_onnx
```

The PyTorch application defaults to port 18083 on localhost.

## German fine-tuning

The training workflow is intended for CUDA-capable hardware. Use recordings and transcripts for which you have the necessary rights and speaker consent.

The end-to-end pipeline consists of six stages:

1. Transcribe the source recording with faster-whisper.
2. Segment the recording and create a JSONL manifest.
3. Encode audio into discrete codec tokens.
4. Perform supervised fine-tuning.
5. Export the trained checkpoint to ONNX.
6. Generate test audio using CPU inference.

Place the source recording at `data/german/raw/full_audio.wav` and make the Whisper model available at `models/whisper/turbo`, or specify alternative paths.

```bash
python finetuning/run_e2e.py \
  --audio data/german/raw/full_audio.wav \
  --config finetuning/configs/sft_de.yaml
```

The pipeline supports skipping completed stages. To resume with prepared training data:

```bash
python finetuning/run_e2e.py \
  --skip-transcribe --skip-segment --skip-prepare
```

The default training output is `output/last`. The default ONNX export destination is `models/MOSS-TTS-Nano-Finetuned-ONNX`. The final test stage may require a reference recording; configure `--test-prompt` as needed.

See the available pipeline arguments:

```bash
python finetuning/run_e2e.py --help
```

### Dataset format

The raw training manifest uses one JSON object per line. Audio paths are relative to the manifest location.

```jsonl
{"audio":"segments/utt0001.wav","text":"Bitte öffne das Fenster.","language":"de"}
{"audio":"segments/utt0002.wav","text":"Die Temperatur beträgt zwanzig Grad.","language":"de"}
```

The preprocessing stage adds audio codec tokens required for training.

### Training configuration

The current configuration is [finetuning/configs/sft_de.yaml](finetuning/configs/sft_de.yaml).

| Parameter | Value |
| --- | --- |
| Epochs | 40 |
| Batch size per device | 1 |
| Gradient accumulation | 4 |
| Learning rate | 1.5e-5 |
| Scheduler | Cosine |
| Mixed precision | BF16 |
| Maximum sequence length | 1024 |

These are experimental configuration values, not validated optimal settings. Adjust them for the dataset and available hardware.

For individual preprocessing, training and verification commands, see the [fine-tuning guide](finetuning/README.md).

## Models and references

- [Original MOSS-TTS-Nano repository](https://github.com/OpenMOSS/MOSS-TTS-Nano)
- [MOSS-TTS-Nano model](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano)
- [MOSS-Audio-Tokenizer-Nano](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano)
- [MOSS-TTS technical report](https://arxiv.org/abs/2603.18090)
- [MOSS-Audio-Tokenizer paper](https://arxiv.org/abs/2602.10934)

## License

The source code is distributed under the terms of the [Apache License 2.0](LICENSE). The original model and implementation are credited to OpenMOSS and MOSI.AI. Refer to the upstream model cards for the applicable model terms.
