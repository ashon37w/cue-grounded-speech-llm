from dataclasses import dataclass

from cue_speech.models.inference import build_prompt, run_batch_prediction
from cue_speech.schema import CueSpeechSample


@dataclass
class DummyBackbone:
    def generate(self, audio_paths, prompts):
        return [f"pred::{idx}::{prompt[:20]}" for idx, prompt in enumerate(prompts)]


def test_run_batch_prediction_returns_predictions_with_sample_ids() -> None:
    sample = CueSpeechSample(
        sample_id="sample-1",
        audio_path="audio/a.wav",
        transcript="yes no wait tuesday",
        task_type="repair",
        question="What is the final corrected day?",
        answer="Tuesday",
        cue_labels={"repair": "self_correction", "overlap": "none", "prosody": "flat"},
        split="dev",
        source="public",
    )
    prompt = build_prompt(sample, include_cues=False, include_transcript=True)
    assert "Transcript:" in prompt
    rows = run_batch_prediction(DummyBackbone(), [sample], include_cues=False, include_transcript=True)
    assert rows[0]["sample_id"] == "sample-1"
    assert rows[0]["prediction"].startswith("pred::0")
