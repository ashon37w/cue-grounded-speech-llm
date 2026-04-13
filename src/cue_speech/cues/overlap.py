def extract_overlap_cue(metadata: dict) -> str:
    if metadata.get("overlap_duration_ms", 0) <= 0:
        return "none"
    if metadata.get("user_onset_during_assistant", 0) == 1:
        return "user_interrupt_mid_assistant"
    return "overlap_present"
