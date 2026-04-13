from pydantic import BaseModel, Field


class TrainConfig(BaseModel):
    """Training configuration for LoRA adapter."""

    model_id: str = "Qwen/Qwen2-Audio-7B-Instruct"
    dtype: str = Field(default="bfloat16", description="Model dtype (float32, float16, bfloat16)")
    lora_r: int = Field(default=8, description="LoRA attention dimension (rank)")
    lora_alpha: int = Field(default=16, description="LoRA alpha parameter")
    learning_rate: float = Field(default=2e-4, description="Initial learning rate")
    num_epochs: int = Field(default=1, description="Number of training epochs")
    per_device_batch_size: int = Field(default=1, description="Batch size per device")
    gradient_accumulation_steps: int = Field(default=8, description="Gradient accumulation steps")
    max_grad_norm: float = Field(default=1.0, description="Maximum gradient norm for clipping")
    warmup_steps: int = Field(default=100, description="Number of warmup steps")
    transcript_dropout_prob: float = Field(default=0.3, description="Probability of dropping transcript")
    include_cues: bool = Field(default=True, description="Include cue tokens in prompts")
