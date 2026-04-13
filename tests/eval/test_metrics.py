from cue_speech.eval.metrics import compute_accuracy


def test_compute_accuracy_matches_exact_answers() -> None:
    rows = [
        {"answer": "Friday", "prediction": "Friday"},
        {"answer": "challenge", "prediction": "request"},
        {"answer": "interrupt", "prediction": "interrupt"},
    ]
    assert round(compute_accuracy(rows), 2) == 0.67
