import json
from pathlib import Path

from cue_speech.schema import CueSpeechSample


def load_samples(path: str) -> list[CueSpeechSample]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [CueSpeechSample.model_validate_json(line) for line in lines if line.strip()]
