from cue_speech.schema import CueSpeechSample
from cue_speech.train.collator import TrainingCollator


def test_training_collator_applies_transcript_dropout_and_cue_tokens() -> None:
    collator = TrainingCollator(transcript_dropout_prob=1.0, include_cues=True)
    sample = CueSpeechSample(
        sample_id="sample-1",
        audio_path="audio/a.wav",
        transcript="I mean Friday",
        task_type="repair",
        question="What is the corrected day?",
        answer="Friday",
        cue_labels={"prosody": "flat", "overlap": "none", "repair": "self_correction"},
        split="train",
        source="public",
    )
    batch = collator([sample])
    assert batch["targets"] == ["Friday"]
    assert "Transcript:" not in batch["prompts"][0]
    assert "<repair:self_correction>" in batch["prompts"][0]
