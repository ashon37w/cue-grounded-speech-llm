from pydantic import BaseModel


class TrainConfig(BaseModel):
    model_id: str = "Qwen/Qwen2-Audio-7B-Instruct"
    lora_r: int = 8
    lora_alpha: int = 16
    learning_rate: float = 2e-4
    num_epochs: int = 1
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    transcript_dropout_prob: float = 0.3
    include_cues: bool = True
