"""Backend-independent reference audio loading."""
from pathlib import Path
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_reference_audio(path: str | Path, sample_rate: int, channels: int) -> np.ndarray:
    if sample_rate <= 0 or channels <= 0:
        raise ValueError("Invalid target audio format")
    samples, source_rate = sf.read(str(Path(path).expanduser().resolve()), dtype="float32", always_2d=True)
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError("Reference audio must be nonempty and finite")
    waveform = samples.T
    if source_rate != sample_rate:
        divisor = gcd(source_rate, sample_rate)
        waveform = resample_poly(waveform, sample_rate // divisor, source_rate // divisor, axis=-1)
    current = waveform.shape[0]
    if current == channels:
        pass
    elif current == 1:
        waveform = np.repeat(waveform, channels, axis=0)
    elif channels == 1:
        waveform = waveform.mean(axis=0, keepdims=True)
    else:
        raise ValueError(f"Unsupported reference audio channel conversion: {current} -> {channels}")
    return np.ascontiguousarray(waveform[None, ...], dtype=np.float32)
