from cue_speech.challenge.builder import build_challenge_sample
from cue_speech.challenge.validators import validate_challenge_sample


def test_build_challenge_sample_creates_transcript_ambiguous_entry() -> None:
    sample = build_challenge_sample(
        sample_id="challenge-1",
        audio_path="audio/challenge-1.wav",
        transcript="you are coming",
        task_type="prosody",
        question="Is the utterance a request or a challenge?",
        answer="challenge",
        cue_labels={"prosody": "pitch_rise_final", "overlap": "none", "repair": "none"},
        source="synthetic",
    )
    issues = validate_challenge_sample(sample)
    assert sample.split == "test"
    assert issues == []
