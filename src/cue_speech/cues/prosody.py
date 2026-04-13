from pathlib import Path

import librosa
import numpy as np


def extract_prosody_cue(audio_path: str) -> str:
    audio, sr = librosa.load(Path(audio_path), sr=None)
    f0 = librosa.yin(audio, fmin=75, fmax=400, sr=sr)
    voiced = f0[np.isfinite(f0)]
    if len(voiced) < 4:
        return "prosody_unknown"
    slope = voiced[-1] - voiced[max(0, len(voiced) - 4)]
    return "pitch_rise_final" if slope > 0 else "pitch_fall_final"
