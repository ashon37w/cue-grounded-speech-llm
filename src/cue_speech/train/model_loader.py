"""Model loading utilities for cue-grounded speech training."""
from typing import Optional, Union
import torch
from transformers import AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training

from cue_speech.models.backbone import BackboneConfig


def get_model_class_for_id(model_id: str):
    """Get the appropriate model class for the given model ID.

    Args:
        model_id: HuggingFace model identifier

    Returns:
        Model class to use for loading
    """
    from transformers import AutoModelForCausalLM

    # Qwen2-Audio models
    if "Qwen2-Audio" in model_id or "qwen2-audio" in model_id.lower():
        try:
            from transformers import Qwen2AudioForConditionalGeneration
            return Qwen2AudioForConditionalGeneration
        except ImportError:
            pass

    # MiniCPM-o models
    if "MiniCPM-o" in model_id:
        try:
            from transformers import MiniCPMOForCausalLM
            return MiniCPMOForCausalLM
        except ImportError:
            pass

    # Default to AutoModelForCausalLM
    return AutoModelForCausalLM


def get_device_map_for_memory(device: str = "cuda") -> Optional[dict]:
    """Get device map configuration for memory-efficient loading.

    Args:
        device: Target device ('cuda' or 'cpu')

    Returns:
        Device map dict or None for CPU
    """
    if device == "cuda" and torch.cuda.is_available():
        return "auto"
    return None


def get_dtype_for_model(dtype_str: str) -> torch.dtype:
    """Convert dtype string to torch dtype.

    Args:
        dtype_str: Dtype string ('float32', 'float16', 'bfloat16')

    Returns:
        Corresponding torch dtype
    """
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return dtype_map.get(dtype_str, torch.float16)


def get_lora_target_modules(model_id: str) -> list[str]:
    """Get LoRA target modules based on model architecture.

    Args:
        model_id: HuggingFace model identifier

    Returns:
        List of module names to apply LoRA to
    """
    # Audio models - full attention
    if "Qwen2-Audio" in model_id or "qwen2-audio" in model_id.lower():
        return ["q_proj", "v_proj", "k_proj", "o_proj"]

    # Qwen2.5 models (text-only) - standard attention
    if "Qwen2.5" in model_id or "Qwen2-7B" in model_id:
        return ["q_proj", "v_proj", "k_proj", "o_proj"]

    # Smaller models or specific architectures
    if "2.5B" in model_id or "mini" in model_id.lower() or "phi" in model_id.lower():
        return ["q_proj", "v_proj"]

    # Default for text models
    return ["q_proj", "v_proj", "k_proj", "o_proj"]


def load_model_for_training(
    config: BackboneConfig,
    use_8bit: bool = False,
    use_4bit: bool = True,
    resume_from_checkpoint: Optional[str] = None,
    use_gradient_checkpointing: bool = True,
) -> tuple:
    """Load model with LoRA for training.

    Args:
        config: Backbone configuration
        use_8bit: Whether to use 8-bit quantization
        use_4bit: Whether to use 4-bit quantization (default: True for memory efficiency)
        resume_from_checkpoint: Optional checkpoint path to resume from
        use_gradient_checkpointing: Enable gradient checkpointing to save memory

    Returns:
        tuple: (model, tokenizer, device)
            - model: LoRA-adapted model in training mode
            - tokenizer: The tokenizer (AutoTokenizer or equivalent)
            - device: Device string

    Raises:
        ImportError: If quantization libs not available when requested
    """
    print(f"Loading model: {config.model_id}")
    print(f"Device: {config.device}, Dtype: {config.dtype}")

    # Determine dtype
    dtype = get_dtype_for_model(config.dtype)

    # Load tokenizer - prefer AutoTokenizer for text-only models
    # Use AutoProcessor only if it's a true multimodal model
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id,
            trust_remote_code=True,
        )
        print("Tokenizer (AutoTokenizer) loaded successfully")
    except Exception as e:
        # Fallback to AutoProcessor for multimodal models
        processor = AutoProcessor.from_pretrained(
            config.model_id,
            trust_remote_code=True,
        )
        # If processor is actually a tokenizer (text-only model),
        # use it directly
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        if isinstance(processor, PreTrainedTokenizerBase):
            tokenizer = processor
            print("Tokenizer (via AutoProcessor) loaded successfully")
        else:
            tokenizer = processor.tokenizer
            print("Processor loaded successfully")

    # Prepare model loading kwargs
    load_kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
    }

    # Handle device mapping
    if config.device == "cuda" and torch.cuda.is_available():
        load_kwargs["device_map"] = get_device_map_for_memory("cuda")
    elif config.device == "cpu":
        load_kwargs["device_map"] = None
    else:
        load_kwargs["device_map"] = "auto"

    # Add quantization if requested
    if use_8bit:
        try:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
            )
            print("Using 8-bit quantization")
        except ImportError:
            print("Warning: bitsandbytes not available, skipping 8-bit quantization")
            use_8bit = False

    if use_4bit and not use_8bit:
        try:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
            )
            print("Using 4-bit NF4 quantization")
        except ImportError:
            print("Warning: bitsandbytes not available, skipping 4-bit quantization")
            use_4bit = False

    # Get appropriate model class
    model_class = get_model_class_for_id(config.model_id)
    print(f"Using model class: {model_class.__name__}")

    # Load base model
    print("Loading base model (this may take a while for first download)...")
    model = model_class.from_pretrained(
        config.model_id,
        **load_kwargs,
    )
    print("Base model loaded successfully")

    # Apply quantization preparation if needed
    if use_4bit or use_8bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=use_gradient_checkpointing)
    elif use_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")

    # Get appropriate target modules for LoRA
    target_modules = get_lora_target_modules(config.model_id)

    # Create LoRA configuration
    lora_config = LoraConfig(
        r=config.lora_r if hasattr(config, 'lora_r') else 8,
        lora_alpha=config.lora_alpha if hasattr(config, 'lora_alpha') else 16,
        target_modules=target_modules,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # Apply LoRA to model
    if resume_from_checkpoint:
        print(f"Loading from checkpoint: {resume_from_checkpoint}")
        # Resume from a PEFT checkpoint
        model = PeftModel.from_pretrained(model, resume_from_checkpoint)
    else:
        print("Applying LoRA configuration...")
        model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()

    return model, tokenizer, config.device


def load_model_for_inference(
    config: BackboneConfig,
    checkpoint_path: Optional[str] = None,
) -> tuple:
    """Load model for inference (optionally with LoRA weights).

    Args:
        config: Backbone configuration
        checkpoint_path: Optional path to LoRA checkpoint

    Returns:
        tuple: (model, processor, device)
    """
    print(f"Loading model for inference: {config.model_id}")

    # Load processor
    processor = AutoProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True,
    )

    # Determine dtype
    dtype = get_dtype_for_model(config.dtype)

    # Get appropriate model class
    model_class = get_model_class_for_id(config.model_id)

    # Load base model in inference mode (eval)
    load_kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
        "device_map": "auto" if config.device == "cuda" else None,
    }

    model = model_class.from_pretrained(
        config.model_id,
        **load_kwargs,
    )

    # Load LoRA weights if provided
    if checkpoint_path:
        print(f"Loading LoRA weights from: {checkpoint_path}")
        model = PeftModel.from_pretrained(model, checkpoint_path)
        model.eval()
    else:
        model.eval()

    return model, processor, config.device
