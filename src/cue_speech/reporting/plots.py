from pathlib import Path

import matplotlib.pyplot as plt


def plot_baselines(rows: list[dict], output_path: Path) -> None:
    names = [row["name"] for row in rows]
    values = [row["accuracy"] for row in rows]
    plt.figure(figsize=(7, 4))
    plt.bar(names, values)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()
