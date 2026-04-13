def render_cue_tokens(cue_labels: dict[str, str]) -> list[str]:
    return [f"<{name}:{cue_labels[name]}>" for name in sorted(cue_labels)]
