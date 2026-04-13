import json
from pathlib import Path

from cue_speech.eval.metrics import compute_accuracy


def evaluate_prediction_file(path: str) -> dict:
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"accuracy": compute_accuracy(rows), "num_rows": len(rows)}
