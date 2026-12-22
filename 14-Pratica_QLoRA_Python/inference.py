"""Funcoes de inferencia e carregamento/fusao (merge) do adaptador LoRA.

Tambem pode ser executado diretamente para testar apenas o adaptador ja salvo:
    .venv/bin/python 14-Pratica_QLoRA_Python/inference.py
"""

from pathlib import Path
import torch
from peft import AutoPeftModelForCausalLM
from transformers import PreTrainedModel, PreTrainedTokenizerBase

import config
from data import build_prompt
from model import load_tokenizer


def generate_answer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    max_new_tokens: int = config.DEFAULT_MAX_NEW_TOKENS,
    repetition_penalty: float = config.DEFAULT_REPETITION_PENALTY,
) -> str:
    """Gera e retorna apenas os novos tokens produzidos pelo assistente."""
    prompt = build_prompt(question)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=config.MAX_SEQ_LENGTH,
    ).to(model.device)

    model.eval()
    prev_cache = model.config.use_cache
    model.config.use_cache = True
    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
    finally:
        model.config.use_cache = prev_cache

    new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def load_merged_model(adapter_dir: Path = config.ADAPTER_DIR) -> PreTrainedModel:
    """Carrega o adaptador LoRA salvo e funde os pesos no modelo base."""
    peft_model = AutoPeftModelForCausalLM.from_pretrained(
        adapter_dir,
        device_map="auto",
        dtype=config.COMPUTE_DTYPE,
    )
    return peft_model.merge_and_unload()


def test_merged_adapter(
    tokenizer: PreTrainedTokenizerBase,
    question: str = config.DEFAULT_QUESTION,
    adapter_dir: Path = config.ADAPTER_DIR,
    max_new_tokens: int = config.DEFAULT_MAX_NEW_TOKENS,
) -> str:
    """Carrega o modelo fundido, gera a resposta para `question` e a exibe."""
    merged_model = load_merged_model(adapter_dir)
    answer = generate_answer(
        merged_model,
        tokenizer,
        question,
        max_new_tokens=max_new_tokens,
    )
    print(f"Resposta do modelo fundido: {answer}")
    return answer


if __name__ == "__main__":
    tok = load_tokenizer()
    test_merged_adapter(tok, max_new_tokens=160)
