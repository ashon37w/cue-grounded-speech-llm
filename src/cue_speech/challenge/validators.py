from cue_speech.schema import CueSpeechSample


def validate_challenge_sample(sample: CueSpeechSample) -> list[str]:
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
