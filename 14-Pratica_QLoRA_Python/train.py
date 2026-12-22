"""Configuracao e execucao do treinamento supervisionado (SFT) com TRL 0.29.x."""

from pathlib import Path
from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizerBase
from trl import SFTConfig, SFTTrainer

import config


def build_sft_config() -> SFTConfig:
    """Cria o SFTConfig com os hiperparametros centralizados em `config.py`.

    No TRL 0.29+, `dataset_text_field` e `max_length` ficam no SFTConfig.
    """
    return SFTConfig(
        output_dir=str(config.TRAIN_OUTPUT_DIR),
        dataset_text_field="text",
        max_length=config.MAX_SEQ_LENGTH,
        per_device_train_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=config.NUM_TRAIN_EPOCHS,
        learning_rate=config.LEARNING_RATE,
        lr_scheduler_type=config.LR_SCHEDULER_TYPE,
        optim=config.OPTIMIZER,
        fp16=False,
        bf16=True,
        gradient_checkpointing=config.GRADIENT_CHECKPOINTING,
        logging_steps=config.LOGGING_STEPS,
        save_strategy=config.SAVE_STRATEGY,
        report_to=config.REPORT_TO,
    )


def train(
    model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
    adapter_dir: Path = config.ADAPTER_DIR,
) -> SFTTrainer:
    """Executa o fine-tuning com SFTTrainer e salva apenas o adaptador LoRA.

    Como `model` ja foi envolvido por `get_peft_model`, nao passamos
    `peft_config` novamente para o `SFTTrainer`.
    """
    trainer = SFTTrainer(
        model=model,
        args=build_sft_config(),
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.model.save_pretrained(adapter_dir)
    print(f"Adaptador LoRA salvo em: {adapter_dir}")
    return trainer
