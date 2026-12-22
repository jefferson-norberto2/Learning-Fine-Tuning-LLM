"""Avaliacao funcional de tool calling (validade JSON, nome da funcao e argumentos).

Em function calling, olhar apenas a `loss` nao garante execucao correta.
Este modulo mede diretamente se a chamada gerada pode ser parseada e bate com o esperado.

Tambem pode ser rodado sozinho para avaliar o modelo salvo:
    .venv/bin/python 15-Mobile_Actions_Tool_Calling/evaluate.py
"""

import json
import re
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizerBase

import config
from data import load_mobile_actions_data
from model import build_bnb_config, load_tokenizer

# Padrao nativo de tool call usado por Qwen2.5 (<tool_call>{...}</tool_call>)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extrai chamadas de funcao JSON da saida do modelo."""
    matches = TOOL_CALL_RE.findall(text)
    if not matches:
        # Fallback: tenta parsear um JSON puro caso o template nao use tags <tool_call>
        stripped = text.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            matches = [stripped]

    parsed: list[dict[str, Any]] = []
    for raw in matches:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "name" in obj:
            parsed.append(
                {
                    "name": obj["name"],
                    "arguments": obj.get("arguments", {}),
                }
            )
    return parsed


def generate_raw(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    max_new_tokens: int = config.DEFAULT_MAX_NEW_TOKENS,
) -> str:
    """Gera a continuacao de um prompt ja formatado."""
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
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
    finally:
        model.config.use_cache = prev_cache

    new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=False)


def evaluate_tool_calling(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    eval_ds: Dataset,
    show_examples: int = 2,
) -> dict[str, float]:
    """Calcula medidas reais de function calling sobre `eval_ds`."""
    total = len(eval_ds)
    valid_json = 0
    correct_name = 0
    exact_match = 0

    for i, row in enumerate(eval_ds):
        expected = json.loads(row["expected_calls"])
        raw_out = generate_raw(model, tokenizer, row["prompt"])
        predicted = parse_tool_calls(raw_out)

        if predicted:
            valid_json += 1
            pred_names = [c["name"] for c in predicted]
            exp_names = [c["name"] for c in expected]
            if pred_names == exp_names:
                correct_name += 1
            if predicted == expected:
                exact_match += 1

        if i < show_examples:
            print(f"\n[Exemplo {i + 1}]")
            print(f"  Esperado : {expected}")
            print(f"  Previsto : {predicted if predicted else raw_out[:200]!r}")

    results = {
        "valid_json_rate": valid_json / total if total else 0.0,
        "function_name_accuracy": correct_name / total if total else 0.0,
        "exact_match_accuracy": exact_match / total if total else 0.0,
    }
    print(
        f"\nMedidas (n={total}): "
        f"JSON valido={results['valid_json_rate']:.1%} | "
        f"Funcao correta={results['function_name_accuracy']:.1%} | "
        f"Match exato (funcao+args)={results['exact_match_accuracy']:.1%}"
    )
    return results


def load_saved_model(
    model_dir: Path = config.ADAPTER_DIR,
    base_model_name: str = config.MODEL_NAME,
    use_qlora: bool = config.USE_QLORA,
) -> PreTrainedModel:
    """Carrega o modelo salvo (adaptador sobre base 4-bit ou modelo completo)."""
    if use_qlora:
        base = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=build_bnb_config(),
            device_map="auto",
        )
        return PeftModel.from_pretrained(base, model_dir)

    return AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=config.COMPUTE_DTYPE,
        device_map="auto",
    )


if __name__ == "__main__":
    tok = load_tokenizer()
    _, _, eval_full = load_mobile_actions_data(tok)
    saved_model = load_saved_model()
    evaluate_tool_calling(saved_model, tok, eval_full)
