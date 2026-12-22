"""Configuracoes centralizadas do projeto QLoRA (caminhos, modelo e hiperparametros)."""

from pathlib import Path
import torch

# Caminhos do projeto
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.jsonl"
TRAIN_OUTPUT_DIR = BASE_DIR / "train_dir"
ADAPTER_DIR = BASE_DIR / "tinyllama_qlora_adapter"

# Modelo base no Hugging Face Hub
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"

# Precisao numerica (RTX 40xx / Ada Lovelace tem suporte nativo a BFloat16)
COMPUTE_DTYPE = torch.bfloat16

# Hiperparametros de quantizacao 4-bit (QLoRA / bitsandbytes)
BNB_LOAD_IN_4BIT = True
BNB_QUANT_TYPE = "nf4"
BNB_USE_DOUBLE_QUANT = True

# Hiperparametros do adaptador LoRA (PEFT)
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_BIAS = "none"
LORA_TASK_TYPE = "CAUSAL_LM"
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# Hiperparametros de treinamento (SFTConfig / TRL 0.29.x)
MAX_SEQ_LENGTH = 512
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
NUM_TRAIN_EPOCHS = 25
LEARNING_RATE = 2e-4
LR_SCHEDULER_TYPE = "cosine"
OPTIMIZER = "paged_adamw_32bit"
GRADIENT_CHECKPOINTING = True
LOGGING_STEPS = 5
SAVE_STRATEGY = "no"
REPORT_TO = "none"

# Parametros padrao de geracao (inferencia)
DEFAULT_MAX_NEW_TOKENS = 80
DEFAULT_REPETITION_PENALTY = 1.15
DEFAULT_QUESTION = (
    "Meu Ollama no Docker caiu para 100% CPU depois de um daemon-reload. "
    "O que aconteceu?"
)
