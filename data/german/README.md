# German Fine-Tuning Guide for MOSS-TTS-Nano

Diese Anleitung hilft dir, MOSS-TTS-Nano speziell für die deutsche Sprache zu optimieren.

## 1. Daten vorbereiten

Du benötigst Audio-Dateien (.wav, 48kHz empfohlen) und die entsprechenden Transkripte.
Erstelle eine Datei namens `german_train.jsonl` im Ordner `german_finetuning_demo/data/`.

**Beispiel Format (`german_train.jsonl`):**
```jsonl
{"audio": "data/sample1.wav", "text": "Ich fahre heute mit dem Zug nach München.", "language": "de"}
{"audio": "data/sample2.wav", "text": "Die Sonne scheint heute besonders hell am Himmel.", "language": "de"}
```

## 2. Vorverarbeitung (Audio Codes berechnen)

Bevor das Training startet, müssen die Audio-Dateien in Token (Codes) umgewandelt werden.

```bash
python finetuning/prepare_data.py \
  --input-jsonl german_finetuning_demo/german_train.jsonl \
  --output-jsonl german_finetuning_demo/german_train_prepared.jsonl
```

## 3. Training starten (SFT)

Nutze `sft.py` für das Training. Für ein schnelles Finetuning auf einer CPU/GPU reichen oft wenige Epochen.

```bash
python finetuning/sft.py \
  --model-path ./models/MOSS-TTS-Nano \
  --codec-path ./models/MOSS-Audio-Tokenizer-Nano \
  --train-jsonl german_finetuning_demo/german_train_prepared.jsonl \
  --output-dir german_finetuning_demo/output_de \
  --num-epochs 5 \
  --learning-rate 5e-6 \
  --per-device-batch-size 1
```

## 4. Testen

Nach dem Training kannst du das neue Modell testen:

```bash
python finetuning/verify.py \
  --checkpoint german_finetuning_demo/output_de/checkpoint-last \
  --mode continuation \
  --text "Das ist ein Test des fein-getunten deutschen Modells." \
  --output-audio-path german_finetuning_demo/test_output.wav
```

---
**Hinweis:** 
- Da das Modell klein ist (0.1B), reichen oft schon **10-30 Minuten** hochwertiges deutsches Audio aus, um die Aussprache deutlich zu verbessern.
- Achte darauf, dass der Text im JSONL keine Sonderzeichen enthält (Zahlen ausschreiben!).
