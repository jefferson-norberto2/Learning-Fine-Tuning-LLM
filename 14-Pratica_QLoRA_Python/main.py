"""Ponto de entrada do pipeline QLoRA: baseline -> treino -> inferencia fundida.

Rode a partir da raiz do repositorio com:
    .venv/bin/python 14-Pratica_QLoRA_Python/main.py
"""

import config
from data import load_data
from inference import generate_answer, test_merged_adapter
from model import apply_lora, load_tokenizer_and_model
from train import train


def main() -> None:
    question = config.DEFAULT_QUESTION

    dataset = load_data()
    tokenizer, model = load_tokenizer_and_model()

    print("--- ANTES do fine-tuning ---")
    print(generate_answer(model, tokenizer, question))

    model, _ = apply_lora(model)
    train(model, tokenizer, dataset)

    print("\n--- DEPOIS do fine-tuning (modelo fundido) ---")
    test_merged_adapter(tokenizer, question)


if __name__ == "__main__":
    main()
