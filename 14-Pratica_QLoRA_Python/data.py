"""Carregamento e formatacao do dataset customizado em JSONL."""

from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset

import config


def format_chat(example: dict[str, Any]) -> dict[str, str]:
    """Converte uma conversa {'messages': [...]} para texto no padrao TinyLLaMA.

    Cada turno recebe os marcadores `<|role|>` e o token de parada `</s>`
    para ensinar o modelo tanto o formato de chat quanto o momento de parar.
    """
    lines = [
        f"<|{msg['role']}|>\n{msg['content']}</s>"
        for msg in example["messages"]
    ]
    return {"text": "\n".join(lines)}


def build_prompt(question: str) -> str:
    """Monta o prompt de inferencia esperando a resposta do assistente."""
    return f"<|user|>\n{question}</s>\n<|assistant|>\n"


def load_data(data_path: Path = config.DATA_PATH, verbose: bool = True) -> Dataset:
    """Carrega o JSONL e retorna um Dataset contendo apenas a coluna 'text'.

    A coluna original 'messages' e removida para que o SFTTrainer (TRL 0.29+)
    use `dataset_text_field="text"` em vez de exigir `tokenizer.chat_template`.
    """
    dataset = load_dataset("json", data_files=str(data_path), split="train")
    dataset = dataset.map(format_chat, remove_columns=dataset.column_names)

    if verbose:
        print(f"Dataset carregado: {len(dataset)} exemplos")
        print(f"Primeiro exemplo:\n{dataset[0]['text']}\n")

    return dataset
