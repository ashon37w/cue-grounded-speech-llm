from pathlib import Path

import yaml

from cue_speech.eval.ablations import build_ablation_matrix
from cue_speech.eval.runner import evaluate_prediction_file


def main() -> None:
    _ = yaml.safe_load(Path("configs/eval/base.yaml").read_text(encoding="utf-8"))
    summary = {
        "ablations": build_ablation_matrix(),
        "metrics": evaluate_prediction_file("outputs/predictions/dev_predictions.jsonl"),
    }
    print(summary)


if __name__ == "__main__":
    main()
