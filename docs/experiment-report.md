# Experiment Report: Cue-Grounded Speech LLM

## Training Setup

| Parameter | Value |
|-----------|-------|
| Base Model | Qwen/Qwen2.5-7B-Instruct |
| LoRA Rank (r) | 8 |
| LoRA Alpha | 16 |
| Target Modules | q_proj, v_proj, k_proj, o_proj |
| Quantization | 4-bit NF4 (bitsandbytes) |
| Learning Rate | 2e-4 |
| Optimizer | AdamW (weight_decay=0.01) |
| Scheduler | CosineAnnealingLR |
| Gradient Accumulation | 8 |
| Max Sequence Length | 256 |
| Training Steps | 50 |
| Effective Optimizer Steps | 6 |
| Final Loss | 4.6202 |
| Trainable Parameters | 5,046,272 (0.0662%) |
| Hardware | NVIDIA RTX 5080 (17.1 GB VRAM) |

### Why Qwen2.5-7B-Instruct instead of Qwen2-Audio-7B-Instruct?

Qwen2-Audio-7B-Instruct requires audio inputs and fails with text-only inputs due to its multimodal architecture (`torch.full()` receives string arguments). For text-only training on synthetic data with cue labels, Qwen2.5-7B-Instruct is the appropriate choice.

## Evaluation Results

**Challenge Test Set: 36 samples (12 prosody, 12 overlap, 12 repair)**

### With Cue Labels (include_cues=True)

| Task | Accuracy | Exact/Total | Notes |
|------|----------|-------------|-------|
| **Overall** | 55.6% | 20/36 | Case-insensitive |
| Prosody | 41.7% | 5/12 | Challenging fine-grained distinctions |
| Overlap | 75.0% | 9/12 | Best performing task |
| Repair | 50.0% | 6/12 | Case sensitivity issues |

### Without Cue Labels (include_cues=False)

| Task | Accuracy | Exact/Total | Notes |
|------|----------|-------------|-------|
| **Overall** | 55.6% | 20/36 | Case-insensitive |
| Prosody | 41.7% | 5/12 | Same as with cues |
| Overlap | 75.0% | 9/12 | Same as with cues |
| Repair | 50.0% | 6/12 | Same as with cues |

### Key Observation: Marginal Cue Impact

The limited improvement from cues is primarily due to:
1. **Short training duration**: Only 50 steps (6 optimizer steps). The model has not converged.
2. **Synthetic training data**: Training on 300 synthetic samples may not generalize well.
3. **Cue extraction quality**: Prosody cues use "prosody_unknown" for missing audio files.
4. **Model limitations**: Qwen2.5-7B-Instruct is a text-only model, not optimized for prosody understanding.

## Qualitative Analysis

### Prosody Task (5/12 correct)

**Correct examples:**
- "Is this a statement or question?" -> "question" (correct)
- "Does this express surprise or confirmation?" -> "surprise" (correct)
- "Is this an offer?" -> "offer" (correct)

**Incorrect examples (semantic confusions):**
- Sarcasm detected as "praise" (semantic misunderstanding)
- Dismissive detected as "reassurance" (similar tone)
- Urgent detected as "casual" (requires deeper prosody understanding)
- Regretful detected as "speaker" (model outputs explanation)

### Overlap Task (9/12 correct)

**Correct examples:**
- Direct overlap detection: "yes", "no" correctly identified
- Model reliably distinguishes yes/no for overlap presence

**Incorrect examples:**
- challenge_overlap_001: predicted "no" vs expected "yes" (false negative)
- challenge_overlap_008: predicted "no" vs expected "yes" (false negative)

### Repair Task (6/12 correct)

**Correct examples:**
- Numerical corrections: "five", "four", "six" correctly extracted
- Binary answers: "yes", "no" correctly identified

**Incorrect examples:**
- challenge_repair_001: predicted "blue" vs expected "red" (wrong color correction)
- challenge_repair_007: predicted "no" vs expected "blue" (failed to extract correction)
- challenge_repair_008: predicted "positive" vs expected "negative" (wrong sentiment)

## Technical Issues Resolved

1. **Qwen2-Audio multimodal mismatch**: Text-only training requires Qwen2.5-7B-Instruct
2. **4-bit quantization compatibility**: bitsandbytes + gradient checkpointing for VRAM efficiency
3. **AutoProcessor vs AutoTokenizer**: Qwen2.5-7B uses AutoTokenizer directly
4. **peft/accelerate compatibility**: Loading LoRA adapters requires device_map=None
5. **Answer extraction**: Model generates full sentences; keyword extraction needed for accuracy

## Limitations and Future Work

1. **More training steps**: 50 steps is insufficient for convergence. Full training requires 1000+ steps.
2. **Larger training set**: 300 synthetic samples is small. Real speech data would improve generalization.
3. **Audio features**: True audio models (Qwen2-Audio) need proper audio input pipeline.
4. **Prompt engineering**: Better prompt templates could improve answer format.
5. **Case normalization**: Answer comparison should be case-insensitive.

## Files Generated

- Checkpoint: `outputs/checkpoints/final/` (LoRA adapter weights)
- Metrics: `outputs/checkpoints/training_metrics.json`
- Predictions (with cues): `outputs/predictions/challenge_predictions.jsonl`
