from cue_speech.train.dataset import load_samples


def train_one_epoch(config, collator, train_path: str) -> dict:
    samples = load_samples(train_path)
    batches = [collator([sample]) for sample in samples]
    return {
        "num_batches": len(batches),
        "model_id": config.model_id,
        "include_cues": config.include_cues,
    }
