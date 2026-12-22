"""Carregamento e preparacao do dataset `google/mobile-actions` para SFT.

Cada exemplo original contem:
- `metadata`: string indicando o split ('train' ou 'eval')
- `tools`: lista de definicoes de funcoes (JSON Schema)
- `messages`: historico com 'developer'/'system', 'user' e 'assistant' (`tool_calls`)

Geramos pares `prompt` / `completion` para o SFTTrainer calcular a loss apenas
sobre a resposta do assistente (chamada da funcao), sem decorar o schema de `tools`.
"""

import json
from typing import Any

from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase

import config


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normaliza `role='developer'` e garante `arguments` como dict.

    Templates como o do Qwen2.5 esperam `role='system'` e `arguments` como dict
    (nao string JSON) ao chamar `tokenizer.apply_chat_template(..., tools=...)`.
    """
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "")
        if role == "developer":
            role = "system"

        new_msg: dict[str, Any] = {"role": role}
        if msg.get("content") is not None:
            new_msg["content"] = msg["content"]

        tool_calls = msg.get("tool_calls")
        if tool_calls:
            fixed_calls = []
            for tc in tool_calls:
                fn = dict(tc.get("function", {}))
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        pass
                fn["arguments"] = args
                fixed_calls.append({"type": tc.get("type", "function"), "function": fn})
            new_msg["tool_calls"] = fixed_calls

        normalized.append(new_msg)
    return normalized


def _normalize_tools(tools: list[dict[str, Any]] | str) -> list[dict[str, Any]]:
    """Garante que `tools` seja uma lista de dicts Python."""
    if isinstance(tools, str):
        return json.loads(tools)
    return tools


def _extract_expected_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extrai a lista esperada de chamadas de funcao do ultimo turno do assistente."""
    calls = []
    for msg in reversed(messages):
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc["function"]
                calls.append({"name": fn["name"], "arguments": fn["arguments"]})
            break
    return calls


def _format_example(
    example: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Any] | None:
    """Converte um exemplo bruto em {'prompt', 'completion', 'expected_calls'}."""
    tools = _normalize_tools(example["tools"])
    messages = _normalize_messages(example["messages"])

    if not messages or messages[-1]["role"] != "assistant":
        return None

    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
    )
    if full_text.startswith(prompt_text):
        completion_text = full_text[len(prompt_text) :]
    else:
        completion_text = full_text

    return {
        "prompt": prompt_text,
        "completion": completion_text,
        "expected_calls": json.dumps(_extract_expected_calls(messages), ensure_ascii=False),
    }


def load_mobile_actions_data(
    tokenizer: PreTrainedTokenizerBase,
    dataset_name: str = config.DATASET_NAME,
    max_train_samples: int | None = config.MAX_TRAIN_SAMPLES,
    max_eval_samples: int | None = config.MAX_EVAL_SAMPLES,
    verbose: bool = True,
) -> tuple[Dataset, Dataset, Dataset]:
    """Carrega, separa via `metadata` e formata o dataset.

    Retorna:
        train_ds: apenas colunas ['prompt', 'completion'] (pronto para SFTTrainer).
        eval_loss_ds: apenas colunas ['prompt', 'completion'] (validacao no Trainer).
        eval_raw_ds: colunas ['prompt', 'completion', 'expected_calls'] (avaliacao funcional).
    """
    raw = load_dataset(dataset_name, split="train")

    def is_eval(row: dict[str, Any]) -> bool:
        return "eval" in str(row.get("metadata", "")).lower()

    train_raw = raw.filter(lambda r: not is_eval(r))
    eval_raw = raw.filter(is_eval)

    # Caso alguma revisao do dataset nao preencha `metadata`, faz split 90/10.
    if len(eval_raw) == 0:
        split = raw.train_test_split(test_size=0.1, seed=config.SEED)
        train_raw, eval_raw = split["train"], split["test"]

    train_raw = train_raw.shuffle(seed=config.SEED)
    eval_raw = eval_raw.shuffle(seed=config.SEED)

    if max_train_samples is not None:
        train_raw = train_raw.select(range(min(max_train_samples, len(train_raw))))
    if max_eval_samples is not None:
        eval_raw = eval_raw.select(range(min(max_eval_samples, len(eval_raw))))

    def build_dataset(split_ds: Dataset) -> Dataset:
        rows = []
        for ex in split_ds:
            formatted = _format_example(ex, tokenizer)
            if formatted is not None:
                rows.append(formatted)
        return Dataset.from_list(rows)

    train_full = build_dataset(train_raw)
    eval_full = build_dataset(eval_raw)

    train_ds = train_full.remove_columns(["expected_calls"])
    eval_loss_ds = eval_full.remove_columns(["expected_calls"])

    if verbose:
        print(f"Train exemplos: {len(train_ds)} | Eval exemplos: {len(eval_full)}")
        print(f"Amostra completion:\n{train_ds[0]['completion']}\n")

    return train_ds, eval_loss_ds, eval_full
