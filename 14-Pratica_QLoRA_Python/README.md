# Prática QLoRA em Python (`TinyLLaMA 1.1B`)

Pipeline modular de fine-tuning com **QLoRA (4-bit `NF4` + `BFloat16`)** usando `transformers 4.57.6`, `peft 0.19.1`, `trl 0.29.1` e `bitsandbytes 0.49.2`.

## Estrutura dos arquivos

| Arquivo | Responsabilidade |
| :--- | :--- |
| `config.py` | Caminhos, modelo base e todos os hiperparâmetros (QLoRA, LoRA, SFT e geração). |
| `data.py` | Leitura do `dataset.jsonl`, formatação `<\|user\|>` / `<\|assistant\|>` e montagem de prompts. |
| `model.py` | `BitsAndBytesConfig` 4-bit, `tokenizer`, modelo base e aplicação de LoRA (`PEFT`). |
| `train.py` | Criação do `SFTConfig`, execução do `SFTTrainer` e salvamento do adaptador LoRA. |
| `inference.py` | Geração de respostas e carregamento/fusão do adaptador salvo (`merge_and_unload`). |
| `main.py` | Orquestra o fluxo completo: **antes** → **treino** → **depois** (modelo fundido). |
| `dataset.jsonl` | Exemplos customizados de treino no formato `{"messages": [...]}`. |

## Como executar

A partir da raiz do repositório:

```bash
# Pipeline completo (baseline -> treino -> teste do modelo fundido)
.venv/bin/python 14-Pratica_QLoRA_Python/main.py

# Apenas testar o adaptador LoRA já salvo em tinyllama_qlora_adapter/
.venv/bin/python 14-Pratica_QLoRA_Python/inference.py
```

O adaptador salvo em `tinyllama_qlora_adapter/` ocupa apenas **~25 MB** (contra **4,4 GB** do modelo base).
