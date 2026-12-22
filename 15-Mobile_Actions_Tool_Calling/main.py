"""Ponto de entrada: baseline -> treino -> avaliacao funcional de tool calling.

Rode a partir da raiz do repositorio com:
    .venv/bin/python 15-Mobile_Actions_Tool_Calling/main.py
"""

from data import load_mobile_actions_data
from evaluate import evaluate_tool_calling
from model import load_model_for_training, load_tokenizer
from train import train


def main() -> None:
    tokenizer = load_tokenizer()
    train_ds, eval_loss_ds, eval_full_ds = load_mobile_actions_data(tokenizer)

    model = load_model_for_training()

    print("--- ANTES do fine-tuning ---")
    evaluate_tool_calling(model, tokenizer, eval_full_ds.select(range(min(20, len(eval_full_ds)))))

    train(model, tokenizer, train_ds, eval_loss_ds)

    print("\n--- DEPOIS do fine-tuning ---")
    evaluate_tool_calling(model, tokenizer, eval_full_ds)


if __name__ == "__main__":
    main()
