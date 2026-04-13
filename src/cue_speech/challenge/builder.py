from cue_speech.schema import CueSpeechSample


def build_challenge_sample(
    *,
    sample_id: str,
    audio_path: str,
    transcript: str,
    task_type: str,
    question: str,
    answer: str,
    cue_labels: dict[str, str],
    source: str,
) -> CueSpeechSample:
    return CueSpeechSample(
        sample_id=sample_id,
        audio_path=audio_path,
        transcript=transcript,
        task_type=task_type,
        question=question,
        answer=answer,
        cue_labels=cue_labels,
        split="test",
        source=source,
        metadata={"challenge": 1, "transcript_ambiguous": 1},
    )
