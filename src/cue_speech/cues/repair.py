def extract_repair_cue(transcript: str) -> str:
    lowered = transcript.lower()
    if "i mean" in lowered or "no sorry" in lowered or "wait" in lowered:
        return "self_correction"
    if "uh" in lowered or "um" in lowered:
        return "hesitation"
    return "none"
