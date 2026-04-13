# Cue-Grounded Speech LLM

Lightweight cue-grounded adaptation for end-to-end Speech LLMs on prosody, overlap, and repair tasks.

## Quick Start

```bash
# Train with LoRA
conda activate cue-speech-llm
PYTHONPATH=src python scripts/run_full_training.py --num-steps 50

# Run inference
PYTHONPATH=src python scripts/run_inference.py --checkpoint outputs/checkpoints/final

# Validate data pipeline
PYTHONPATH=src python scripts/train_lora_mock.py
```

## Architecture

- **Base Model**: Qwen/Qwen2.5-7B-Instruct (4-bit quantized + LoRA)
- **Training**: 50 steps, gradient accumulation=8, lr=2e-4, cosine schedule
- **Trainable params**: 5M (0.066% of 7B)
- **Challenge Accuracy**: 55.6% (case-insensitive) on 36-sample challenge set

## Project Structure

```
scripts/              # Training and inference scripts
  run_full_training.py   # Main training script
  run_inference.py       # Inference with trained LoRA
  extract_cues.py        # Extract cue labels from audio
  build_challenge_set.py # Build evaluation set
src/cue_speech/
  cues/                # Cue extraction modules
  train/               # Training utilities
  eval/                # Evaluation metrics
  models/              # Model wrappers
data/processed/        # Training and evaluation data
configs/               # Configuration files
docs/                  # Design and experiment reports
```
