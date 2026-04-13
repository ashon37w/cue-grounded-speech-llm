import json
from pathlib import Path

from cue_speech.data.public_data import normalize_public_row
from cue_speech.data.splits import assign_split


def main() -> None:
    # Support multiple source files
    source_files = [
        Path("data/raw/public_source.jsonl"),
        Path("data/raw/synthetic.jsonl"),
    ]
    target = Path("data/processed/public_train.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)

    total_count = 0
    for source in source_files:
        if not source.exists():
            print(f"Skipping - {source} not found")
            continue
        print(f"Processing {source}...")
        with source.open("r", encoding="utf-8") as reader, target.open("a", encoding="utf-8") as writer:
            for line in reader:
                raw = json.loads(line)
                sample = normalize_public_row(
                    raw,
                    task_type=raw["task_type"],
                    question=raw["question"],
                    split=assign_split(f"{raw['dataset'].lower()}::{raw['record_id']}"),
                )
                writer.write(sample.model_dump_json() + "\n")
                total_count += 1
    print(f"Processed {total_count} samples -> {target}")


if __name__ == "__main__":
    main()
