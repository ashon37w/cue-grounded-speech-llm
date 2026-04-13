"""
Inference script using trained LoRA model.
Generates predictions on the challenge test set.
"""
import json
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
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from cue_speech.schema import CueSpeechSample
from cue_speech.models.inference import build_prompt


def load_inference_model(
    base_model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    checkpoint_path: str = "outputs/checkpoints/final",
    device: str = "cuda",
) -> tuple:
    """Load trained LoRA model for inference.

    Args:
        base_model_id: Base model ID
        checkpoint_path: Path to LoRA checkpoint
        device: Device to use

    Returns:
        tuple: (model, tokenizer, device)
    """
    print(f"Loading base model: {base_model_id}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_id,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base model - use CPU offload for safety
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,
        device_map=None,
        trust_remote_code=True,
    ).to(device)

    # Load LoRA weights
    if Path(checkpoint_path).exists():
        print(f"Loading LoRA weights from: {checkpoint_path}")
        model = PeftModel.from_pretrained(model, checkpoint_path, device_map=None)

    model.eval()
    print("Model loaded for inference")

    return model, tokenizer, device


def generate_prediction(
    model,
    tokenizer,
    prompt: str,
    device: str = "cuda",
    max_new_tokens: int = 32,
) -> str:
    """Generate a single prediction.

    Args:
        model: The model
        tokenizer: The tokenizer
        prompt: Input prompt
        device: Device
        max_new_tokens: Maximum tokens to generate

    Returns:
        Generated text (raw)
    """
    # Tokenize input
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Remove the input prompt from the generated text
    answer = generated[len(prompt):].strip()
    return answer


def extract_answer_keyword(
    generated: str,
    task_type: str,
) -> str:
    """Extract a short keyword answer from generated text.

    Args:
        generated: Raw generated text
        task_type: Task type (prosody, overlap, repair)

    Returns:
        Extracted short answer
    """
    import re
    text = generated.strip()

    # Define expected answer sets for each task
    prosody_keywords = {
        "question", "statement", "surprise", "confirmation", "sarcasm",
        "defensive", "reassurance", "dismissive", "offer", "confident",
        "disbelieving", "casual", "urgent", "regretful", "praise",
        "reluctantly_accepting", "mild_surprise",
    }
    overlap_keywords = {"yes", "no"}
    repair_keywords = {
        "red", "blue", "green", "yellow", "black", "white",
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "yes", "no", "negative", "positive",
    }

    # Lowercase for matching
    text_lower = text.lower()

    # Strategy 1: Look for exact keyword matches
    if task_type == "prosody":
        for kw in prosody_keywords:
            # Check for exact word match
            if re.search(rf'\b{kw}\b', text_lower):
                return kw
        # Fallback: first capitalized word
        words = re.findall(r'\b[A-Za-z_]+\b', text)
        for w in words:
            if w.lower() in prosody_keywords:
                return w.lower()

    elif task_type == "overlap":
        for kw in overlap_keywords:
            if re.search(rf'\b{kw}\b', text_lower):
                return kw

    elif task_type == "repair":
        for kw in repair_keywords:
            if re.search(rf'\b{kw}\b', text_lower):
                return kw

    # Strategy 2: Extract first word after "answer" or "is" or ":"
    match = re.search(r'(?:answer|is)[:\s]+([a-z]+)', text_lower)
    if match:
        return match.group(1)

    # Strategy 3: Return first meaningful word (longer than 3 chars)
    words = re.findall(r'\b[a-z]+\b', text_lower)
    for w in words:
        if len(w) > 3 and w not in {"the", "and", "that", "this", "with", "from", "have", "been", "were", "they", "their", "there"}:
            return w

    # Fallback: first word
    return words[0] if words else text_lower.split()[0] if text_lower.split() else "unknown"


def run_inference(
    model,
    tokenizer,
    samples: list[CueSpeechSample],
    device: str,
    include_cues: bool,
    include_transcript: bool,
) -> list[dict]:
    """Run inference on samples.

    Args:
        model: The model
        tokenizer: The tokenizer
        samples: List of samples
        device: Device
        include_cues: Include cue labels in prompt
        include_transcript: Include transcript in prompt

    Returns:
        List of prediction dicts
    """
    results = []
    for sample in samples:
        prompt = build_prompt(
            sample,
            include_cues=include_cues,
            include_transcript=include_transcript,
        )
        raw_prediction = generate_prediction(model, tokenizer, prompt, device)
        keyword_prediction = extract_answer_keyword(raw_prediction, sample.task_type)
        results.append({
            "sample_id": sample.sample_id,
            "prediction": keyword_prediction,
            "raw_prediction": raw_prediction,
            "task_type": sample.task_type,
            "answer": sample.answer,
        })
        match = "OK" if keyword_prediction == sample.answer else "NO"
        print(f"  {sample.sample_id}: [{keyword_prediction}] (expected: {sample.answer}) {match}")
    return results


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Run inference with trained model")
    parser.add_argument("--checkpoint", type=str,
                       default="outputs/checkpoints/final",
                       help="Path to LoRA checkpoint")
    parser.add_argument("--model-id", type=str,
                       default="Qwen/Qwen2.5-7B-Instruct",
                       help="Base model ID")
    parser.add_argument("--test-path", type=str,
                       default="data/processed/challenge_test.jsonl",
                       help="Path to test data")
    parser.add_argument("--output-path", type=str,
                       default="outputs/predictions/challenge_predictions.jsonl",
                       help="Output path for predictions")
    parser.add_argument("--include-cues", action="store_true", default=True,
                       help="Include cue labels in prompts")
    parser.add_argument("--no-cues", dest="include_cues", action="store_false",
                       help="Exclude cue labels from prompts")
    parser.add_argument("--max-tokens", type=int, default=32,
                       help="Max new tokens per generation")
    args = parser.parse_args()

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, device = load_inference_model(
        base_model_id=args.model_id,
        checkpoint_path=args.checkpoint,
        device=device,
    )

    # Load test samples
    source = Path(args.test_path)
    if not source.exists():
        print(f"Test file not found: {source}")
        return

    rows = [
        CueSpeechSample.model_validate_json(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"\nLoaded {len(rows)} test samples")

    # Run inference
    print(f"\nRunning inference (include_cues={args.include_cues})...")
    predictions = run_inference(
        model=model,
        tokenizer=tokenizer,
        samples=rows,
        device=device,
        include_cues=args.include_cues,
        include_transcript=True,
    )

    # Save predictions
    target = Path(args.output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nSaved predictions to {target}")

    # Compute accuracy
    correct = sum(1 for r in predictions if r["answer"] == r["prediction"])
    acc = correct / len(predictions) if predictions else 0.0
    print(f"Accuracy: {correct}/{len(predictions)} = {acc:.2%}")


if __name__ == "__main__":
    main()
