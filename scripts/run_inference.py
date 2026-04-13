import json
from pathlib import Path

from cue_speech.models.inference import run_batch_prediction
from cue_speech.schema import CueSpeechSample


class EchoBackbone:
    def generate(self, audio_paths: list[str], prompts: list[str]) -> list[str]:
        return [prompt.splitlines()[1].replace("Question: ", "") for prompt in prompts]


def main() -> None:
    source = Path("data/processed/dev.jsonl")
    if not source.exists():
        print(f"Skipping inference - {source} not found")
        return
    rows = [
        CueSpeechSample.model_validate_json(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    outputs = run_batch_prediction(EchoBackbone(), rows, include_cues=False, include_transcript=True)
    target = Path("outputs/predictions/dev_predictions.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in outputs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(target)


if __name__ == "__main__":
    main()
