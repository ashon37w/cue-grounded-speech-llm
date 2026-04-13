from cue_speech.schema import CueSpeechSample


def build_prompt(
    sample: CueSpeechSample,
    *,
    include_cues: bool,
    include_transcript: bool,
) -> str:
    lines = [f"Task: {sample.task_type}", f"Question: {sample.question}"]
    if include_transcript:
        lines.append(f"Transcript: {sample.transcript}")
    if include_cues:
        cue_text = " ".join(f"<{key}:{value}>" for key, value in sorted(sample.cue_labels.items()))
        lines.append(f"Cues: {cue_text}")
    lines.append("Answer briefly.")
    return "\n".join(lines)


def run_batch_prediction(
    backbone,
    samples: list[CueSpeechSample],
    *,
    include_cues: bool,
    include_transcript: bool,
) -> list[dict]:
    prompts = [
        build_prompt(sample, include_cues=include_cues, include_transcript=include_transcript)
        for sample in samples
    ]
    predictions = backbone.generate([sample.audio_path for sample in samples], prompts)
    return [
        {
            "sample_id": sample.sample_id,
            "prediction": prediction,
            "task_type": sample.task_type,
        }
        for sample, prediction in zip(samples, predictions)
    ]
