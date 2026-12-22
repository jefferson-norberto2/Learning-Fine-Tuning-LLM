# Mobile Actions — Fine-Tuning de Tool Calling (`google/mobile-actions`)

Projeto modular em Python para ajustar um modelo a converter comandos em linguagem natural em **chamadas de função estruturadas** usando o dataset [`google/mobile-actions`](https://huggingface.co/datasets/google/mobile-actions) (`cc-by-4.0`).

Configurado para caber confortavelmente na **RTX 4050 (5,64 GB VRAM)** com `transformers 4.57.6`, `peft 0.19.1`, `trl 0.29.1` e `bitsandbytes 0.49.2`.

## Estrutura dos arquivos

| Arquivo | Responsabilidade |
| :--- | :--- |
| `config.py` | Alternância entre **QLoRA 4-bit** (`Qwen2.5-1.5B/3B-Instruct`) e **full fine-tuning** (`FunctionGemma 270M`), caminhos e hiperparâmetros. |
| `data.py` | Carrega `google/mobile-actions`, normaliza `role='developer'` → `'system'` e `arguments` → `dict`, separa `train`/`eval` por `metadata` e gera pares `prompt`/`completion`. |
| `model.py` | Carrega `tokenizer` e modelo pronto para treino (`USE_QLORA=True` usa `BitsAndBytesConfig` 4-bit + `LoRA`). |
| `train.py` | `SFTConfig` com `completion_only_loss=True` (calcula loss só na chamada de função), validação por época e `load_best_model_at_end=True`. |
| `evaluate.py` | Extrai `<tool_call>` JSON e mede **JSON válido**, **função correta** e **match exato (função + argumentos)**. |
| `main.py` | Orquestra **baseline → treino → avaliação pós-treino**. |

## Como executar

A partir da raiz do repositório:

```bash
# Fluxo completo (baseline -> treino -> avaliacao funcional)
.venv/bin/python 15-Mobile_Actions_Tool_Calling/main.py

# Apenas avaliar o modelo/adaptador ja salvo
.venv/bin/python 15-Mobile_Actions_Tool_Calling/evaluate.py
```

## Dicas rápidas
- **Teste rápido primeiro:** `config.py` vem com `MAX_TRAIN_SAMPLES = 1000` e `MAX_EVAL_SAMPLES = 100`. Depois de validar que tudo rodou bem, mude para `None` para usar o dataset inteiro!
- **Trocar para `google/functiongemma-270m-it`:** aceite a licença do modelo no Hugging Face, troque `MODEL_NAME = "google/functiongemma-270m-it"` e `USE_QLORA = False` em `config.py`.
- **Português:** o dataset original é em inglês; para comandos em PT-BR, traduza ou adicione exemplos no mesmo schema `tools` + `messages`.
