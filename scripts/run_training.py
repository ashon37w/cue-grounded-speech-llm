"""
Training runner with memory management and fallback support.
"""
import os
import sys
from pathlib import Path

# Fix SSL certificate issue on Windows
certifi_path = Path(sys.executable).parent / "Lib" / "site-packages" / "certifi" / "cacert.pem"
if certifi_path.exists():
    os.environ["SSL_CERT_FILE"] = str(certifi_path)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from cue_speech.train.model_loader import load_model_for_training
from cue_speech.train.dataset import load_samples
from cue_speech.train.collator import TrainingCollator
from cue_speech.train.config import TrainConfig
from cue_speech.models.backbone import BackboneConfig


def print_gpu_info():
    """Print GPU information."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total = props.total_memory / 1e9
        free, _ = torch.cuda.mem_get_info()
        print(f"\n{'='*60}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM: {total:.1f} GB")
        print(f"Free VRAM: {free / 1e9:.1f} GB")
        print(f"{'='*60}\n")
    else:
        print("WARNING: CUDA not available, using CPU")


def train_with_fallback(train_path: str, model_id: str = "Qwen/Qwen2-Audio-7B-Instruct"):
    """Train with fallback to smaller models if needed."""
    print(f"Starting training with model: {model_id}")

    # Try to load the model
    config = TrainConfig(
        model_id=model_id,
        lora_r=8,
        lora_alpha=16,
        learning_rate=2e-4,
        num_epochs=1,
        per_device_batch_size=1,
        gradient_accumulation_steps=8,
        transcript_dropout_prob=0.3,
        include_cues=True,
    )

    backbone_config = BackboneConfig(
        model_id=model_id,
        device="cuda" if torch.cuda.is_available() else "cpu",
        dtype="bfloat16"
    )

    try:
        print("Loading model...")
        model, processor, device = load_model_for_training(backbone_config)
        print(f"Model loaded successfully on {device}")

        # Load training data
        samples = load_samples(train_path)
        print(f"Loaded {len(samples)} training samples")

        # Create collator
        collator = TrainingCollator(
            transcript_dropout_prob=config.transcript_dropout_prob,
            include_cues=config.include_cues
        )

        # Simulate a few training steps
        print("\nSimulating training steps...")
        for step in range(min(5, len(samples))):
            batch = collator([samples[step]])
            print(f"Step {step + 1}: prompt_length={len(batch['prompts'][0])}, target={batch['targets'][0]}")

        print("\n" + "="*60)
        print("Training simulation complete!")
        print("NOTE: Full training requires implementing actual forward pass")
        print("="*60)

        return {"status": "simulated", "samples": len(samples)}

    except torch.cuda.OutOfMemoryError as e:
        print(f"CUDA OOM: {e}")
        print("Trying smaller model...")
        # Fallback to smaller model
        smaller_models = [
            "Qwen/Qwen2-Audio-2.5B-Instruct",
            "microsoft/Phi-3-mini-4k-instruct",
        ]
        for fallback_model in smaller_models:
            print(f"Trying {fallback_model}...")
            try:
                config.model_id = fallback_model
                backbone_config.model_id = fallback_model
                model, processor, device = load_model_for_training(backbone_config)
                return {"status": "loaded", "model": fallback_model}
            except Exception as e2:
                print(f"Failed: {e2}")
                continue

        return {"status": "failed", "error": "All models failed to load"}

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return {"status": "failed", "error": str(e)}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run cue-grounded speech training")
    parser.add_argument("--train-path", type=str,
                       default="data/processed/public_train_with_cues.jsonl",
                       help="Path to training data")
    parser.add_argument("--model-id", type=str,
                       default="Qwen/Qwen2-Audio-7B-Instruct",
                       help="Model ID to use")
    args = parser.parse_args()

    print_gpu_info()
    result = train_with_fallback(args.train_path, args.model_id)
    print(f"\nResult: {result}")


if __name__ == "__main__":
    main()
