from cue_speech.schema import CueSpeechSample


def normalize_public_row(
    raw: dict,
    *,
    task_type: str,
    question: str,
    split: str,
) -> CueSpeechSample:
    dataset = raw["dataset"].lower()
    record_id = raw["record_id"]
    return CueSpeechSample(
        sample_id=f"{dataset}::{record_id}",
        audio_path=raw["audio_path"],
        transcript=raw["transcript"].strip(),
        task_type=task_type,
        question=question,
        answer=raw["answer"].strip(),
        cue_labels={"prosody": "unknown", "overlap": "unknown", "repair": "unknown"},
        split=split,
        source="public",
        metadata={"dataset": dataset, "record_id": record_id},
    )
