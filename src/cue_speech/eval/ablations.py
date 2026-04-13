def build_ablation_matrix() -> list[dict]:
    return [
        {"name": "raw_backbone", "include_cues": False, "include_transcript": True, "trained": False},
        {"name": "plain_lora", "include_cues": False, "include_transcript": True, "trained": True},
        {"name": "transcript_only", "include_cues": False, "include_transcript": True, "trained": True, "drop_audio": True},
        {"name": "audio_text_no_cue", "include_cues": False, "include_transcript": True, "trained": True},
        {"name": "audio_text_with_cue", "include_cues": True, "include_transcript": True, "trained": True},
    ]
