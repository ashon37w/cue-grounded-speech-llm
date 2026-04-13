"""
Generate synthetic training data for cue-grounded speech tasks.

This script produces data/raw/synthetic.jsonl, a JSONL file that follows the
raw schema expected by scripts/prepare_public_data.py.

Sample fields
-------------
dataset      : provenance label, e.g. "synthetic_prosody"
record_id    : unique record identifier
audio_path   : path to the audio file (placeholder in synthetic data)
transcript   : spoken text, optionally with cue markers (e.g. "[overlap]")
answer       : ground-truth answer to the question
task_type    : one of "prosody" | "overlap" | "repair"
question     : natural-language question that tests cue understanding
cue          : canonical cue label (e.g. "pitch_rise_final", "overlap_present")
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

# Add src/ to path so we can import cue_speech modules when running as script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"

# ---------------------------------------------------------------------------
# Template pools
# ---------------------------------------------------------------------------

# Each template: (transcript, question, answer, canonical_cue)
PROSODY_TEMPLATES = [
    # Rising pitch = question / continuation
    ("The meeting is at three.", "What time is the meeting?", "3", "pitch_rise_final"),
    ("Are you coming tomorrow?", "Is the speaker asking about tomorrow?", "yes", "pitch_rise_final"),
    ("The project is due next Friday.", "When is the project due?", "next Friday", "pitch_rise_final"),
    ("We should leave now.", "Is the speaker suggesting leaving?", "yes", "pitch_rise_final"),
    ("She finished the report.", "Did she complete the report?", "yes", "pitch_rise_final"),
    ("I think it's correct.", "What is the speaker's opinion?", "correct", "pitch_rise_final"),
    ("Is the sky blue?", "Is this a yes/no question?", "yes", "pitch_rise_final"),
    ("Do you want some coffee?", "Is the speaker offering something?", "yes", "pitch_rise_final"),
    # Falling pitch = statement / answer
    ("I love this movie.", "What is the speaker's opinion?", "positive", "pitch_fall_final"),
    ("That was a terrible idea.", "What is the speaker's opinion?", "negative", "pitch_fall_final"),
    ("The answer is twenty.", "What is the answer?", "20", "pitch_fall_final"),
    ("It's raining outside.", "Is it raining?", "yes", "pitch_fall_final"),
    ("She already left.", "Did she leave?", "yes", "pitch_fall_final"),
    ("The price is fifty dollars.", "How much does it cost?", "50 dollars", "pitch_fall_final"),
    ("I am very happy.", "What is the speaker's emotion?", "happy", "pitch_fall_final"),
    ("The results are negative.", "What is the result?", "negative", "pitch_fall_final"),
]

REPAIR_TEMPLATES = [
    # Self-corrections
    ("I mean no I mean Tuesday.", "What day is the final answer?", "Tuesday", "self_correction"),
    ("It's three no sorry four.", "What is the final number?", "4", "self_correction"),
    ("A hundred dollars wait I mean fifty.", "What is the final amount?", "50", "self_correction"),
    ("No sorry I take that back.", "Did the speaker agree or disagree?", "disagree", "self_correction"),
    ("It's red no blue.", "What is the final color?", "blue", "self_correction"),
    ("The answer is yes wait no I was wrong.", "What is the answer?", "unknown", "self_correction"),
    ("I thought it was good but wait no it's bad.", "Is the final opinion positive or negative?", "negative", "self_correction"),
    ("I mean to say the result is positive.", "What is the result?", "positive", "self_correction"),
    ("Actually no on second thought it's incorrect.", "Is the final answer correct?", "no", "self_correction"),
    ("I believe it's correct but hold on I mean incorrect.", "What is the correctness?", "incorrect", "self_correction"),
    # Hesitations
    ("The uh the answer is five.", "What is the answer?", "five", "hesitation"),
    ("She went to Paris um London and Berlin.", "Which cities did she visit?", "London and Berlin", "hesitation"),
    ("The answer is yes uh yes.", "What is the answer?", "yes", "hesitation"),
    ("I think it's um it's probably fine.", "Is it probably fine?", "yes", "hesitation"),
    ("It's um forty two.", "What is the number?", "42", "hesitation"),
]

OVERLAP_TEMPLATES = [
    # Overlap present
    ("[overlap] yeah that's right but also", "Is there an interruption?", "yes", "overlap_present"),
    ("[overlap] hold on let me finish", "Was the speaker interrupted?", "yes", "overlap_present"),
    ("[overlap] wait wait wait before you go on", "Was there an interruption?", "yes", "overlap_present"),
    ("[overlap] let me think about that", "Was there an overlap event?", "yes", "overlap_present"),
    ("[overlap] mhm go on", "Is there simultaneous speech?", "yes", "overlap_present"),
    # User interrupts mid-assistant
    ("sure [user continues]", "Was there user overlap?", "yes", "user_interrupt_mid_assistant"),
    ("[overlap] yes exactly [user continues]", "Was there overlap from the user?", "yes", "user_interrupt_mid_assistant"),
    ("[overlap] mhm mhm [user continues]", "Did the user interrupt the assistant?", "yes", "user_interrupt_mid_assistant"),
    ("okay sure [overlap]", "Was the user trying to interject?", "yes", "user_interrupt_mid_assistant"),
    ("[overlap] let me add something", "Did the user interject?", "yes", "user_interrupt_mid_assistant"),
    # No overlap
    ("okay done", "Was there overlap?", "no", "none"),
    ("I agree completely.", "Was there overlap?", "no", "none"),
    ("That's correct.", "Was there overlap?", "no", "none"),
    ("The answer is forty two.", "What is the answer?", "42", "none"),
    ("Thank you very much.", "Was there an interruption?", "no", "none"),
    ("Please continue.", "Was there overlap?", "no", "none"),
]


# ---------------------------------------------------------------------------
# Core generator
# ---------------------------------------------------------------------------

def generate_synthetic_samples(num_samples: int = 300) -> list[dict]:
    """Generate synthetic training samples balanced across task types.

    Args:
        num_samples: Total number of samples to generate.  The actual count
            will be the nearest multiple of 3 (prosody + repair + overlap).

    Returns:
        List of raw sample dicts following the schema used by
        scripts/prepare_public_data.py.
    """
    per_type = num_samples // 3
    samples = []

    for i in range(per_type):
        transcript, question, answer, cue = random.choice(PROSODY_TEMPLATES)
        samples.append({
            "dataset": "synthetic_prosody",
            "record_id": f"prosody_{i:04d}",
            "audio_path": f"audio/synthetic_prosody_{i:04d}.wav",
            "transcript": transcript,
            "answer": answer,
            "task_type": "prosody",
            "question": question,
            "cue": cue,
        })

    for i in range(per_type):
        transcript, question, answer, cue = random.choice(REPAIR_TEMPLATES)
        samples.append({
            "dataset": "synthetic_repair",
            "record_id": f"repair_{i:04d}",
            "audio_path": f"audio/synthetic_repair_{i:04d}.wav",
            "transcript": transcript,
            "answer": answer,
            "task_type": "repair",
            "question": question,
            "cue": cue,
        })

    for i in range(per_type):
        transcript, question, answer, cue = random.choice(OVERLAP_TEMPLATES)
        samples.append({
            "dataset": "synthetic_overlap",
            "record_id": f"overlap_{i:04d}",
            "audio_path": f"audio/synthetic_overlap_{i:04d}.wav",
            "transcript": transcript,
            "answer": answer,
            "task_type": "overlap",
            "question": question,
            "cue": cue,
        })

    random.shuffle(samples)
    return samples


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic training data.")
    parser.add_argument(
        "-n", "--num-samples",
        type=int,
        default=300,
        help="Total number of samples to generate (default: 300)",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output JSONL path (default: data/raw/synthetic.jsonl)",
    )
    args = parser.parse_args()

    output_path = args.output or (DATA_ROOT / "synthetic.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples = generate_synthetic_samples(num_samples=args.num_samples)

    with output_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    counts = {"prosody": 0, "repair": 0, "overlap": 0}
    for s in samples:
        counts[s["task_type"]] += 1

    print(f"Generated {len(samples)} synthetic samples -> {output_path}")
    print(f"  prosody : {counts['prosody']}")
    print(f"  repair  : {counts['repair']}")
    print(f"  overlap : {counts['overlap']}")


if __name__ == "__main__":
    main()
