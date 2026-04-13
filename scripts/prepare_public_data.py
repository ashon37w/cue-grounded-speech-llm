import json
from pathlib import Path

from cue_speech.data.public_data import normalize_public_row
from cue_speech.data.splits import assign_split


def main() -> None:
    source = Path("data/raw/public_source.jsonl")
    if not source.exists():
        print(f"Skipping - {source} not found")
        return
    target = Path("data/processed/public_train.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line in reader:
            raw = json.loads(line)
            sample = normalize_public_row(
                raw,
                task_type=raw["task_type"],
                question=raw["question"],
                split=assign_split(f"{raw['dataset'].lower()}::{raw['record_id']}"),
            )
            writer.write(sample.model_dump_json() + "\n")
    print(target)


if __name__ == "__main__":
    main()
