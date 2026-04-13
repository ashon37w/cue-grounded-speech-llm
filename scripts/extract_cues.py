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
    count = 0
    with source.open("r", encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line in reader:
            row = json.loads(line)
            # Extract prosody cue (may fail if audio file doesn't exist)
            try:
                row["cue_labels"]["prosody"] = extract_prosody_cue(row["audio_path"])
            except (FileNotFoundError, Exception):
                # Use default for synthetic/mock audio paths
                row["cue_labels"]["prosody"] = "prosody_unknown"
            # Extract overlap and repair cues from metadata/transcript
            row["cue_labels"]["overlap"] = extract_overlap_cue(row.get("metadata", {}))
            row["cue_labels"]["repair"] = extract_repair_cue(row["transcript"])
            writer.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    print(f"Processed {count} samples with cues -> {target}")


if __name__ == "__main__":
    main()
