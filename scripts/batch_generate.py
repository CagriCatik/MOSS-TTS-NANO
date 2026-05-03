import torch
import json
from moss_tts_nano.moss_tts_nano_runtime import NanoTTSService
from pathlib import Path
import os
import time

def batch_generate():
    checkpoint_path = "output/last/checkpoint-last"
    commands_path   = "data/german/automotive_commands.jsonl"
    output_dir      = Path("generated_audio/v6_batch")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from: {checkpoint_path}")
    service = NanoTTSService(
        checkpoint_path=checkpoint_path,
        audio_tokenizer_path="models/MOSS-Audio-Tokenizer-Nano",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    prompt_audio = "data/german/segments/seg_0.wav"
    
    with open(commands_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            data = json.loads(line)
            text = data["text"]
            
            # Ensure it starts with "Hey Audi,"
            if not text.startswith("Hey Audi,"):
                text = "Hey Audi, " + text
                
            filename = f"command_{i:03d}.wav"
            output_path = output_dir / filename
            
            print(f"[{i+1}] Synthesizing: '{text}'")
            try:
                service.synthesize(
                    text=text,
                    voice="Junhao", 
                    mode="continuation",
                    prompt_text="Willkommen bei Audi.",
                    prompt_audio_path=prompt_audio,
                    output_audio_path=str(output_path),
                    audio_temperature=0.4,
                    text_temperature=0.01,
                    audio_repetition_penalty=5.0
                )
            except Exception as e:
                print(f"Error synthesizing '{text}': {e}")
                
    print(f"\nBatch generation complete! Files saved to: {output_dir}")

if __name__ == "__main__":
    batch_generate()
