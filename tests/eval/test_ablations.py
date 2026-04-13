from cue_speech.eval.ablations import build_ablation_matrix


def test_build_ablation_matrix_contains_required_baselines() -> None:
    names = [row["name"] for row in build_ablation_matrix()]
    assert names == [
        "raw_backbone",
        "plain_lora",
        "transcript_only",
        "audio_text_no_cue",
        "audio_text_with_cue",
    ]
