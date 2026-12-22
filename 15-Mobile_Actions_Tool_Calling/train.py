"""Configuracao e execucao do SFTTrainer para tool calling (TRL 0.29.x)."""

from pathlib import Path

from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from trl import SFTConfig, SFTTrainer

import config


def build_sft_config() -> SFTConfig:
    """Cria SFTConfig com `completion_only_loss=True` e validacao por epoca.

    Com o dataset no formato ['prompt', 'completion'], a loss e calculada apenas
    sobre os tokens de `completion` (a chamada de funcao do assistente).
    """
    return SFTConfig(
        output_dir=str(config.TRAIN_OUTPUT_DIR),
        max_length=config.MAX_SEQ_LENGTH,
        completion_only_loss=True,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=config.NUM_TRAIN_EPOCHS,
        learning_rate=config.LEARNING_RATE,
        lr_scheduler_type=config.LR_SCHEDULER_TYPE,
        warmup_ratio=config.WARMUP_RATIO,
        optim=config.OPTIMIZER,
        fp16=False,
        bf16=True,
        gradient_checkpointing=config.GRADIENT_CHECKPOINTING,
        logging_steps=config.LOGGING_STEPS,
        eval_strategy=config.EVAL_STRATEGY,
        save_strategy=config.SAVE_STRATEGY,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=config.REPORT_TO,
        seed=config.SEED,
    )


def train(
    model: PreTrainedModel | PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    output_model_dir: Path = config.ADAPTER_DIR,
) -> SFTTrainer:
    """Executa o fine-tuning com validacao e salva o melhor checkpoint."""
    trainer = SFTTrainer(
        model=model,
        args=build_sft_config(),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.model.save_pretrained(output_model_dir)
    tokenizer.save_pretrained(output_model_dir)
    print(f"Modelo/adaptador salvo em: {output_model_dir}")
    return trainer
