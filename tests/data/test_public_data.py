from cue_speech.data.prompts import build_instruction
from cue_speech.data.public_data import normalize_public_row


def test_normalize_public_row_maps_source_record_to_canonical_sample() -> None:
    sample = normalize_public_row(
        {
            "dataset": "DisfluencySpeech",
            "record_id": "r1",
            "audio_path": "raw/r1.wav",
            "transcript": "I need uh no I mean Friday",
            "answer": "Friday",
        },
        task_type="repair",
        question="What is the final corrected day?",
        split="train",
    )
    assert sample.sample_id == "disfluencyspeech::r1"
    assert sample.task_type == "repair"
    prompt = build_instruction(sample, include_cues=True, include_transcript=False)
    assert "Transcript:" not in prompt
    assert "Auxiliary Cues:" in prompt
