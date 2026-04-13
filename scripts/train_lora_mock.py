"""
Mock training script to validate the training pipeline.
This simulates training without loading the actual model.
"""
import json
from pathlib import Path
import random

from cue_speech.train.collator import TrainingCollator
from cue_speech.train.dataset import load_samples


def validate_data_pipeline() -> dict:
    """Validate data loading and collation."""
    data_path = "data/processed/public_train_with_cues.jsonl"

    if not Path(data_path).exists():
        return {"error": f"Data file not found: {data_path}"}

    # Load samples
    samples = load_samples(data_path)
    print(f"Loaded {len(samples)} samples")

    # Group by task type
    task_counts = {}
    for sample in samples:
        task = sample.task_type
        task_counts[task] = task_counts.get(task, 0) + 1
    print(f"Task distribution: {task_counts}")

    # Test collator with different configurations
    configs = [
        {"transcript_dropout_prob": 0.0, "include_cues": False},
        {"transcript_dropout_prob": 0.3, "include_cues": True},
        {"transcript_dropout_prob": 1.0, "include_cues": True},
    ]

    results = []
    for cfg in configs:
        collator = TrainingCollator(**cfg)
        # Test on first 10 samples
        test_samples = samples[:10]
        batch = collator(test_samples)

        results.append({
            "config": cfg,
            "batch_size": len(batch["prompts"]),
            "has_transcript": any("Transcript:" in p for p in batch["prompts"]),
            "has_cues": any("Auxiliary Cues:" in p for p in batch["prompts"]),
        })

    return {
        "total_samples": len(samples),
        "task_counts": task_counts,
        "config_tests": results,
    }


def main() -> None:
    print("=" * 60)
    print("Cue-Grounded Speech LLM - Training Pipeline Validation")
    print("=" * 60)
    print()

    result = validate_data_pipeline()

    if "error" in result:
        print(f"ERROR: {result['error']}")
        return

    print("\nData Statistics:")
    print(f"   Total samples: {result['total_samples']}")
    print(f"   Task distribution:")
    for task, count in result['task_counts'].items():
        print(f"      - {task}: {count}")

    print("\nCollator Configuration Tests:")
    for test in result['config_tests']:
        cfg = test['config']
        print(f"\n   Config: transcript_dropout={cfg['transcript_dropout_prob']}, cues={cfg['include_cues']}")
        print(f"   - Batch size: {test['batch_size']}")
        print(f"   - Has transcript: {test['has_transcript']}")
        print(f"   - Has cues: {test['has_cues']}")

    print("\nTraining pipeline validation complete!")
    print("\nTo run actual training:")
    print("  1. Download the model: Qwen/Qwen2-Audio-7B-Instruct")
    print("  2. Ensure GPU is available (CUDA)")
    print("  3. Run: python scripts/train_lora.py")


if __name__ == "__main__":
    main()
