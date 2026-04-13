from cue_speech.schema import CueSpeechSample


def build_instruction(
    sample: CueSpeechSample,
    *,
    include_cues: bool,
    include_transcript: bool,
) -> str:
    lines = [f"Question: {sample.question}"]
    if include_transcript:
        lines.append(f"Transcript: {sample.transcript}")
    if include_cues:
        cue_text = " ".join(f"<{name}:{value}>" for name, value in sorted(sample.cue_labels.items()))
        lines.append(f"Auxiliary Cues: {cue_text}")
    lines.append("Return only the answer.")
    return "\n".join(lines)
