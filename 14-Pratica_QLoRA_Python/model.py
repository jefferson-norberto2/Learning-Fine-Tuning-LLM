"""Carregamento do tokenizer, do modelo base quantizado (4-bit) e aplicacao de LoRA."""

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
    """Cria a configuracao de quantizacao 4-bit (NF4 + double quant) do QLoRA."""
    return BitsAndBytesConfig(
        load_in_4bit=config.BNB_LOAD_IN_4BIT,
        bnb_4bit_quant_type=config.BNB_QUANT_TYPE,
        bnb_4bit_compute_dtype=config.COMPUTE_DTYPE,
        bnb_4bit_use_double_quant=config.BNB_USE_DOUBLE_QUANT,
    )


def load_tokenizer(model_name: str = config.MODEL_NAME) -> PreTrainedTokenizerBase:
    """Carrega o tokenizer e define padding a esquerda com EOS como PAD."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_base_model(model_name: str = config.MODEL_NAME) -> PreTrainedModel:
    """Carrega o modelo causal em 4-bit com `use_cache=False` para treino."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=build_bnb_config(),
        device_map="auto",
    )
    model.config.use_cache = False
    return model


def load_tokenizer_and_model(
    model_name: str = config.MODEL_NAME,
) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """Atalho para carregar tokenizer e modelo base prontos para QLoRA."""
    return load_tokenizer(model_name), load_base_model(model_name)


def apply_lora(model: PreTrainedModel) -> tuple[PeftModel, LoraConfig]:
    """Prepara o modelo quantizado e acopla adaptadores LoRA treinaveis."""
    peft_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        bias=config.LORA_BIAS,
        task_type=config.LORA_TASK_TYPE,
        target_modules=config.LORA_TARGET_MODULES,
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model, peft_config
