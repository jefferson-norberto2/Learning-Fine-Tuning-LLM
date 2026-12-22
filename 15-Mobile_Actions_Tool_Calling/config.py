"""Configuracoes centralizadas para fine-tuning de tool calling (google/mobile-actions)."""

from pathlib import Path
import torch

# Caminhos do projeto
BASE_DIR = Path(__file__).resolve().parent
TRAIN_OUTPUT_DIR = BASE_DIR / "train_dir"
ADAPTER_DIR = BASE_DIR / "mobile_actions_model"

# Dataset no Hugging Face Hub (cc-by-4.0)
DATASET_NAME = "google/mobile-actions"

# Limite opcional de amostras para testes rapidos (None = dataset inteiro)
MAX_TRAIN_SAMPLES = 1000
MAX_EVAL_SAMPLES = 100

# Modelo base:
# - Padrao: Qwen2.5-1.5B-Instruct (aberto, suporte nativo a tools e bom em PT/EN)
# - Alternativa 3B: "Qwen/Qwen2.5-3B-Instruct" (com USE_QLORA=True na RTX 4050)
# - Alternativa dedicada (pode exigir aceitar licenca no HF):
#   "google/functiongemma-270m-it" (troque USE_QLORA=False para full fine-tuning!)
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# Modo de treino:
# - True  -> QLoRA 4-bit (NF4 + LoRA) para modelos 1.5B–3B na RTX 4050 (5,64 GB)
# - False -> Full fine-tuning em BFloat16 (recomendado para modelos ~270M)
USE_QLORA = True
COMPUTE_DTYPE = torch.bfloat16

# Quantizacao 4-bit (usada apenas quando USE_QLORA=True)
BNB_QUANT_TYPE = "nf4"
BNB_USE_DOUBLE_QUANT = True

# Hiperparametros LoRA (usados apenas quando USE_QLORA=True)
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
MAX_SEQ_LENGTH = 1024
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
NUM_TRAIN_EPOCHS = 2
LEARNING_RATE = 2e-4 if USE_QLORA else 2e-5
LR_SCHEDULER_TYPE = "cosine"
WARMUP_RATIO = 0.05
OPTIMIZER = "paged_adamw_8bit" if USE_QLORA else "adamw_torch"
GRADIENT_CHECKPOINTING = True
LOGGING_STEPS = 10
EVAL_STRATEGY = "epoch"
SAVE_STRATEGY = "epoch"
REPORT_TO = "none"
SEED = 42

# Inferencia / avaliacao
DEFAULT_MAX_NEW_TOKENS = 192
