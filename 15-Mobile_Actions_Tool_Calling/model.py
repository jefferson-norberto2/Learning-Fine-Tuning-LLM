"""Carregamento do tokenizer e do modelo (QLoRA 4-bit ou full fine-tuning BF16)."""

from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

import config


def build_bnb_config() -> BitsAndBytesConfig:
    """Cria a configuracao de quantizacao 4-bit (NF4 + double quant)."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=config.BNB_QUANT_TYPE,
        bnb_4bit_compute_dtype=config.COMPUTE_DTYPE,
        bnb_4bit_use_double_quant=config.BNB_USE_DOUBLE_QUANT,
    )


def load_tokenizer(model_name: str = config.MODEL_NAME) -> PreTrainedTokenizerBase:
    """Carrega o tokenizer com padding a esquerda para geracao causal."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model_for_training(
    model_name: str = config.MODEL_NAME,
    use_qlora: bool = config.USE_QLORA,
) -> PreTrainedModel | PeftModel:
    """Carrega o modelo pronto para treino (QLoRA 4-bit ou full BF16)."""
    if use_qlora:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=build_bnb_config(),
            device_map="auto",
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model)
        peft_config = LoraConfig(
            r=config.LORA_R,
            lora_alpha=config.LORA_ALPHA,
            lora_dropout=config.LORA_DROPOUT,
            bias=config.LORA_BIAS,
            task_type=config.LORA_TASK_TYPE,
            target_modules=config.LORA_TARGET_MODULES,
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
        return model

    # Full fine-tuning (ideal para modelos compactos como FunctionGemma 270M)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=config.COMPUTE_DTYPE,
        device_map="auto",
    )
    model.config.use_cache = False
    total = sum(p.numel() for p in model.parameters())
    print(f"Full fine-tuning ativo || all params: {total:,} (100.00%)")
    return model
