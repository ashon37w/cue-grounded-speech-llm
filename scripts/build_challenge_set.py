import json
from pathlib import Path

from cue_speech.challenge.builder import build_challenge_sample
from cue_speech.challenge.validators import validate_challenge_sample


def main() -> None:
    source = Path("data/raw/challenge_seed.jsonl")
    if not source.exists():
        print(f"Skipping - {source} not found")
        return
    target = Path("data/challenge_set/challenge_test.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line in reader:
            row = json.loads(line)
            sample = build_challenge_sample(**row)
            issues = validate_challenge_sample(sample)
            if issues:
                raise ValueError(f"{sample.sample_id}: {issues}")
            writer.write(sample.model_dump_json() + "\n")
    print(target)


if __name__ == "__main__":
    main()
