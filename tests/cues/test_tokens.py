from cue_speech.cues.tokens import render_cue_tokens


def test_render_cue_tokens_emits_sorted_discrete_tokens() -> None:
    tokens = render_cue_tokens(
        {
            "prosody": "pitch_rise_final",
            "overlap": "user_interrupt_mid_assistant",
            "repair": "self_correction",
        }
    )
    assert tokens == [
        "<overlap:user_interrupt_mid_assistant>",
        "<prosody:pitch_rise_final>",
        "<repair:self_correction>",
    ]
