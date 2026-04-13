import json
from pathlib import Path

from cue_speech.cues.overlap import extract_overlap_cue
from cue_speech.cues.prosody import extract_prosody_cue
from cue_speech.cues.repair import extract_repair_cue


def main() -> None:
    source = Path("data/processed/public_train.jsonl")
    if not source.exists():
        print(f"Skipping - {source} not found")
        return
    target = Path("data/processed/public_train_with_cues.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line in reader:
            row = json.loads(line)
            row["cue_labels"]["prosody"] = extract_prosody_cue(row["audio_path"])
            row["cue_labels"]["overlap"] = extract_overlap_cue(row.get("metadata", {}))
            row["cue_labels"]["repair"] = extract_repair_cue(row["transcript"])
            writer.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(target)


if __name__ == "__main__":
    main()
