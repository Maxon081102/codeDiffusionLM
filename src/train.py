import argparse
import json
from pathlib import Path

from datasets import DatasetDict, load_from_disk
from transformers import (
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

from config import FullConfig, load_config
from data_loader import CodeParrotDataLoader
from model_registry import load_model_and_tokenizer


def load_or_prepare_dataset(cfg: FullConfig) -> DatasetDict:
    """
    Load tokenized dataset from disk or build it with the existing pipeline.
    Training with HuggingFace Trainer requires non-streaming datasets.
    """
    if cfg.data.streaming:
        raise ValueError("Streaming datasets are not supported by Trainer. Set data.streaming to false.")

    if cfg.data.dataset_path:
        dataset_path = Path(cfg.data.dataset_path)
        if dataset_path.exists():
            print(f"Loading tokenized dataset from {dataset_path}...")
            return load_from_disk(dataset_path)  # type: ignore[return-value]

    print("Dataset not found on disk. Building from raw CodeParrot splits...")
    loader = CodeParrotDataLoader(
        cache_dir=cfg.data.cache_dir,
        tokenizer_name=cfg.model.tokenizer,
    )
    prepared = loader.prepare_full_pipeline(
        num_train_samples=cfg.data.train_samples,
        num_val_samples=cfg.data.val_samples,
        save_path=cfg.data.dataset_path,
        streaming=False,
        max_length=cfg.data.max_length,
        num_proc=cfg.data.num_proc,
    )
    return prepared


def save_used_config(cfg: FullConfig, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "used_config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2)
    print(f"Saved resolved config to {config_path}")


def main(config_path: str):
    cfg = load_config(config_path)
    set_seed(cfg.experiment.seed)

    model, tokenizer = load_model_and_tokenizer(cfg)
    dataset_dict = load_or_prepare_dataset(cfg)

    train_dataset = dataset_dict["train"]
    eval_dataset = dataset_dict["validation"] if "validation" in dataset_dict else None

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=cfg.experiment.output_dir,
        run_name=cfg.experiment.name,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.training.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        num_train_epochs=cfg.training.num_train_epochs,
        max_steps=cfg.training.max_steps if cfg.training.max_steps else -1,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        warmup_steps=cfg.training.warmup_steps,
        logging_steps=cfg.training.logging_steps,
        evaluation_strategy="steps" if eval_dataset else "no",
        eval_steps=cfg.training.eval_steps if eval_dataset else None,
        save_steps=cfg.training.save_steps,
        save_total_limit=cfg.training.save_total_limit,
        fp16=cfg.training.fp16,
        bf16=cfg.training.bf16,
        gradient_checkpointing=cfg.training.gradient_checkpointing,
        dataloader_num_workers=cfg.data.num_proc,
        ddp_find_unused_parameters=cfg.training.ddp_find_unused_parameters,
        report_to=["tensorboard"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    save_used_config(cfg, Path(cfg.experiment.output_dir))
    trainer.train()
    trainer.save_model(cfg.experiment.output_dir)
    tokenizer.save_pretrained(cfg.experiment.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LLaDA or LLaMA model with a YAML config.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    args = parser.parse_args()
    main(args.config)

