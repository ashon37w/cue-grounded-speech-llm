from __future__ import annotations

from collections import Counter

from cue_speech.schema import CueSpeechSample, TaskType

# Valid cue values based on the cue extraction modules
VALID_PROSODY_CUES = {
    "pitch_rise_final",
    "pitch_fall_final",
    "flat",
    "prosody_unknown",
}

VALID_OVERLAP_CUES = {
    "overlap_present",
    "user_interrupt_mid_assistant",
    "none",
}

VALID_REPAIR_CUES = {
    "self_correction",
    "hesitation",
    "none",
}

ALL_VALID_CUES = (
    VALID_PROSODY_CUES
    | VALID_OVERLAP_CUES
    | VALID_REPAIR_CUES
)


def validate_challenge_sample(sample: CueSpeechSample) -> list[str]:
    """Validate a single challenge sample for basic correctness."""
    issues: list[str] = []
    if sample.metadata.get("transcript_ambiguous") != 1:
        issues.append("missing transcript_ambiguous flag")
    if sample.split != "test":
        issues.append("challenge sample must be in test split")
    if not sample.question.strip():
        issues.append("missing question")
    if not sample.answer.strip():
        issues.append("missing answer")
    return issues


def validate_cue_labels(cue_labels: dict[str, str]) -> list[str]:
    """Validate that cue labels are present and contain valid values."""
    issues: list[str] = []

    required_keys = {"prosody", "overlap", "repair"}
    actual_keys = set(cue_labels.keys())

    missing = required_keys - actual_keys
    if missing:
        issues.append(f"missing cue label keys: {sorted(missing)}")

    for key in actual_keys:
        if key not in required_keys:
            issues.append(f"unexpected cue label key: {key}")

    if "prosody" in cue_labels and cue_labels["prosody"] not in VALID_PROSODY_CUES:
        issues.append(f"invalid prosody cue: {cue_labels['prosody']}")

    if "overlap" in cue_labels and cue_labels["overlap"] not in VALID_OVERLAP_CUES:
        issues.append(f"invalid overlap cue: {cue_labels['overlap']}")

    if "repair" in cue_labels and cue_labels["repair"] not in VALID_REPAIR_CUES:
        issues.append(f"invalid repair cue: {cue_labels['repair']}")

    return issues


def check_task_type_balance(samples: list[CueSpeechSample]) -> dict[str, str | int | dict]:
    """
    Check the distribution of task types across challenge samples.

    Returns a summary dict with:
    - distribution: Counter of task_type -> count
    - min_count: smallest count across all types
    - max_count: largest count across all types
    - balanced: whether types are within 2x of each other
    """
    distribution = Counter(s.sample_id for s in samples)  # placeholder, use task_type below
    task_counts: Counter[TaskType] = Counter()
    for s in samples:
        task_counts[s.task_type] += 1

    counts = list(task_counts.values())
    min_count = min(counts) if counts else 0
    max_count = max(counts) if counts else 0

    return {
        "distribution": dict(task_counts),
        "min_count": min_count,
        "max_count": max_count,
        "balanced": max_count <= 2 * min_count if min_count > 0 else True,
        "total": sum(counts),
    }


def check_transcript_ambiguity(
    transcript: str,
    answer: str,
    task_type: TaskType,
    cue_labels: dict[str, str],
) -> list[str]:
    """
    Check whether a sample has genuinely ambiguous transcript.

    A transcript is ambiguous when the answer cannot be reliably determined
    from the transcript text alone - it requires the speech cue to decide.
    """
    issues: list[str] = []

    transcript_lower = transcript.lower()

    # Check if the answer is directly encoded in the transcript (bad for prosody/overlap)
    # Note: for repair tasks, the answer IS typically in the final part of the transcript
    # which is expected - ambiguity comes from the correction markers
    if answer.lower() in transcript_lower and task_type != "repair":
        issues.append(
            f"transcript_ambiguity: answer '{answer}' appears directly in transcript"
        )

    # For prosody tasks, check if punctuation/type signals the answer
    if task_type == "prosody":
        # Rising pitch questions often have rising intonation markers
        if cue_labels.get("prosody") == "pitch_rise_final":
            # Check if transcript could grammatically be either
            # Heuristics: short declarative statements are ambiguous
            words = transcript.split()
            if len(words) <= 5:
                # Short declarative statements are good - ambiguous
                pass
            elif any(q in transcript_lower for q in ["?", "what", "who", "how", "why"]):
                issues.append(
                    "transcript_ambiguity: question words/punctuation make "
                    "answer obvious without prosody"
                )

    # For repair tasks, the transcript should contain correction markers
    if task_type == "repair":
        correction_markers = ["i mean", "no", "wait", "sorry", "actually", "but"]
        if not any(marker in transcript_lower for marker in correction_markers):
            issues.append(
                "transcript_ambiguity: repair task lacks self-correction markers "
                "(e.g., 'i mean', 'no', 'wait')"
            )

    # For overlap tasks, transcript should show overlap markers
    if task_type == "overlap":
        if cue_labels.get("overlap") != "none":
            overlap_markers = ["overlap", "[overlap]", "user continues", "continue"]
            if not any(marker in transcript_lower for marker in overlap_markers):
                issues.append(
                    "transcript_ambiguity: overlap task lacks overlap markers"
                )

    return issues


def validate_challenge_set(
    samples: list[CueSpeechSample],
    min_per_type: int = 5,
    max_per_type: int = 50,
) -> dict[str, list[str]]:
    """
    Full challenge set validation.

    Returns a dict mapping sample_id -> list of issue strings.
    Empty dict means all samples pass.
    """
    all_issues: dict[str, list[str]] = {}

    # Check each sample individually
    for sample in samples:
        issues: list[str] = []
        issues.extend(validate_challenge_sample(sample))
        issues.extend(validate_cue_labels(sample.cue_labels))
        issues.extend(
            check_transcript_ambiguity(
                sample.transcript,
                sample.answer,
                sample.task_type,
                sample.cue_labels,
            )
        )
        if issues:
            all_issues[sample.sample_id] = issues

    # Check task type distribution
    balance_info = check_task_type_balance(samples)
    if not balance_info["balanced"]:
        all_issues["__balance__"] = [
            f"Task type distribution unbalanced: {balance_info['distribution']}",
            f"min={balance_info['min_count']}, max={balance_info['max_count']}",
        ]

    if balance_info["total"] < min_per_type * 3:
        all_issues["__size__"] = [
            f"Challenge set too small: {balance_info['total']} samples "
            f"(expected at least {min_per_type * 3})"
        ]

    return all_issues
