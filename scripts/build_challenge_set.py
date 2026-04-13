"""Build challenge set from seed data with validation."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

# Add src/ to path so we can import cue_speech modules when running as script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cue_speech.challenge.builder import build_challenge_sample
from cue_speech.challenge.validators import (
    validate_challenge_sample,
    validate_cue_labels,
    check_task_type_balance,
)


def main() -> None:
    source = Path("data/raw/challenge_seed.jsonl")
    if not source.exists():
        print(f"Skipping - {source} not found")
        return

    target = Path("data/processed/challenge_test.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)

    samples = []
    errors = []

    with source.open("r", encoding="utf-8") as reader:
        for line_num, line in enumerate(reader, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"Line {line_num}: JSON parse error - {e}")
                continue

            # Build sample
            try:
                sample = build_challenge_sample(**row)
            except Exception as e:
                errors.append(f"Line {line_num} ({row.get('sample_id', '?')}): build error - {e}")
                continue

            # Validate sample-level checks
            issues = validate_challenge_sample(sample)
            issues.extend(validate_cue_labels(sample.cue_labels))

            if issues:
                errors.append(f"Line {line_num} ({sample.sample_id}): {issues}")
                continue

            samples.append(sample)

    # Print errors if any
    if errors:
        print("Validation errors found:")
        for err in errors:
            print(f"  - {err}")
        print(f"\nProcessed {len(samples)} valid samples, {len(errors)} errors")
        sys.exit(1)

    # Check task type distribution
    task_counts = Counter(s.task_type for s in samples)
    balance = check_task_type_balance(samples)

    print("Challenge set statistics:")
    print(f"  Total samples: {len(samples)}")
    print(f"  Task type distribution:")
    for task_type, count in sorted(task_counts.items()):
        print(f"    - {task_type}: {count}")
    print(f"  Balanced: {balance['balanced']}")

    # Write output
    with target.open("w", encoding="utf-8") as writer:
        for sample in samples:
            writer.write(sample.model_dump_json() + "\n")

    print(f"\nOutput written to: {target}")


if __name__ == "__main__":
    main()
