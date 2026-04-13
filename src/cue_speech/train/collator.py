import random

from cue_speech.cues.tokens import render_cue_tokens


class TrainingCollator:
    def __init__(self, transcript_dropout_prob: float, include_cues: bool) -> None:
        self.transcript_dropout_prob = transcript_dropout_prob
        self.include_cues = include_cues

    def __call__(self, samples) -> dict:
        prompts: list[str] = []
        targets: list[str] = []
        audio_paths: list[str] = []
        for sample in samples:
            lines = [f"Question: {sample.question}"]
            if random.random() >= self.transcript_dropout_prob:
                lines.append(f"Transcript: {sample.transcript}")
            if self.include_cues:
                lines.append("Auxiliary Cues: " + " ".join(render_cue_tokens(sample.cue_labels)))
            lines.append("Return only the answer.")
            prompts.append("\n".join(lines))
            targets.append(sample.answer)
            audio_paths.append(sample.audio_path)
        return {"audio_paths": audio_paths, "prompts": prompts, "targets": targets}
