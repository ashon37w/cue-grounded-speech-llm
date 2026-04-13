import pytest
from pydantic import ValidationError

from cue_speech.schema import CueSpeechSample


def test_canonical_sample_accepts_required_fields_and_known_task_type() -> None:
    sample = CueSpeechSample(
        sample_id="sample-001",
        audio_path="audio/sample-001.wav",
        transcript="I mean no, Tuesday.",
        task_type="repair",
        question="What is the final corrected day?",
        answer="Tuesday",
        cue_labels={"repair": "self_correction", "overlap": "none", "prosody": "flat"},
        split="train",
        source="public",
    )
    assert sample.task_type == "repair"

    with pytest.raises(ValidationError):
        CueSpeechSample(
            sample_id="sample-002",
            audio_path="audio/sample-002.wav",
            transcript="hello",
            task_type="emotion",
            question="x",
            answer="y",
            cue_labels={"repair": "none", "overlap": "none", "prosody": "flat"},
            split="train",
            source="public",
        )
