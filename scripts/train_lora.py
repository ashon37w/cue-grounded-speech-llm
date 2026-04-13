from pathlib import Path

import yaml

from cue_speech.train.collator import TrainingCollator
from cue_speech.train.config import TrainConfig
from cue_speech.train.trainer import train_one_epoch


def main() -> None:
    config = TrainConfig.model_validate(
        yaml.safe_load(Path("configs/train/base.yaml").read_text(encoding="utf-8"))
    )
    collator = TrainingCollator(
        transcript_dropout_prob=config.transcript_dropout_prob,
        include_cues=config.include_cues,
    )
    summary = train_one_epoch(config, collator, "data/processed/public_train_with_cues.jsonl")
    print(summary)


if __name__ == "__main__":
    main()
