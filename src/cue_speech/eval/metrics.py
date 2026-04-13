def compute_accuracy(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    correct = sum(1 for row in rows if row["answer"] == row["prediction"])
    return correct / len(rows)
