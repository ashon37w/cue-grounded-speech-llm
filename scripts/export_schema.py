import json
from pathlib import Path

from cue_speech.schema import CueSpeechSample


def main() -> None:
    target = Path("schemas/cue_speech_sample.schema.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(CueSpeechSample.model_json_schema(), indent=2),
        encoding="utf-8",
    )
    print(target)


if __name__ == "__main__":
    main()
