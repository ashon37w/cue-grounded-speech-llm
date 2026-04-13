from cue_speech.reporting.markdown import render_report


def test_render_report_contains_required_sections() -> None:
    report = render_report(
        project_name="mvp",
        metrics={"accuracy": 0.71, "num_rows": 120},
        ablations=[
            {"name": "transcript_only", "accuracy": 0.48},
            {"name": "audio_text_with_cue", "accuracy": 0.71},
        ],
        risks=["transcript-only remains high on prosody subset"],
    )
    assert "# mvp Experiment Report" in report
    assert "## Baselines" in report
    assert "transcript-only remains high on prosody subset" in report
