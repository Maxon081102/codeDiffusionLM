from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    output_dir: str = "./outputs"
    seed: int = 42


@dataclass
class ModelConfig:
    family: str = "llama"  # "llama" (pretrained) | "llada" (from-scratch LLaMA-style)
    size: str = "tiny"  # arbitrary label for logging (e.g. tiny/small/medium)
    pretrained: Optional[str] = None  # required for family=llama
    tokenizer: str = "meta-llama/Llama-3.2-1B"
    dtype: str = "float16"
    gradient_checkpointing: bool = True
    # Architecture overrides for family=llada (from scratch)
    vocab_size: Optional[int] = None
    hidden_size: Optional[int] = None
    intermediate_size: Optional[int] = None
    num_hidden_layers: Optional[int] = None
    num_attention_heads: Optional[int] = None
    num_key_value_heads: Optional[int] = None
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    initializer_range: float = 0.02


@dataclass
class DataConfig:
    dataset_path: Optional[str] = None  # load_from_disk path; if None, pipeline will build
    cache_dir: str = "./data/cache"
    max_length: int = 2048
    streaming: bool = False
    train_samples: Optional[int] = None
    val_samples: Optional[int] = None
    num_proc: int = 4


@dataclass
class TrainingConfig:
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 1
    num_train_epochs: int = 1
    max_steps: Optional[int] = None
    learning_rate: float = 2e-4
    weight_decay: float = 0.1
    warmup_steps: int = 100
    logging_steps: int = 10
    eval_steps: int = 200
    save_steps: int = 200
    save_total_limit: int = 2
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True
    ddp_find_unused_parameters: bool = False


@dataclass
class FullConfig:
    experiment: ExperimentConfig
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _section_to_dataclass(section: Dict[str, Any], cls):
    safe_section = section or {}
    return cls(**safe_section)


def load_config(path: str) -> FullConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    model_section = raw.get("model", {})
    if "family" not in model_section:
        raise ValueError("Config must define `model.family` (e.g. llama or llada)")

    experiment = _section_to_dataclass(raw.get("experiment", {}), ExperimentConfig)
    model = _section_to_dataclass(model_section, ModelConfig)
    data = _section_to_dataclass(raw.get("data", {}), DataConfig)
    training = _section_to_dataclass(raw.get("training", {}), TrainingConfig)

    return FullConfig(
        experiment=experiment,
        model=model,
        data=data,
        training=training,
    )

