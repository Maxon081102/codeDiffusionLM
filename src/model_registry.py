from __future__ import annotations

from typing import Dict, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from llada.configuration_llada import LLaDAConfig
from llada.modeling_llada import LLaDAModelLM

from .config import FullConfig, ModelConfig


LLADA_PRESETS: Dict[str, Dict[str, int]] = {
    "tiny": {
        "hidden_size": 512,
        "intermediate_size": 1376,
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "max_position_embeddings": 1024,
    },
    "small": {
        "hidden_size": 768,
        "intermediate_size": 2048,
        "num_hidden_layers": 16,
        "num_attention_heads": 12,
        "num_key_value_heads": 4,
        "max_position_embeddings": 2048,
    },
    "medium": {
        "hidden_size": 1024,
        "intermediate_size": 2816,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "max_position_embeddings": 4096,
    },
}


DTYPE_MAP = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def resolve_dtype(name: str):
    normalized = name.lower()
    if normalized not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{name}', choose from {list(DTYPE_MAP.keys())}")
    return DTYPE_MAP[normalized]


def _ensure_pad_token(tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    return tokenizer


def build_llada_hf_config(model_cfg: ModelConfig, tokenizer) -> LLaDAConfig:
    # Map generic ModelConfig fields to LLaDA-specific names with size presets as fallbacks.
    preset = LLADA_PRESETS.get(model_cfg.size, {})

    def pick(key: str, default_value: int) -> int:
        override = getattr(model_cfg, key)
        return override if override is not None else preset.get(key, default_value)

    hidden_size = pick("hidden_size", 512)
    num_heads = pick("num_attention_heads", 8)
    num_kv_heads = pick("num_key_value_heads", num_heads)
    num_layers = pick("num_hidden_layers", 8)
    max_seq_len = pick("max_position_embeddings", 2048)
    mlp_hidden = model_cfg.intermediate_size or preset.get("intermediate_size")

    return LLaDAConfig(
        use_cache=not model_cfg.gradient_checkpointing,
        vocab_size=model_cfg.vocab_size or tokenizer.vocab_size,
        d_model=hidden_size,
        n_heads=num_heads,
        n_kv_heads=num_kv_heads,
        n_layers=num_layers,
        mlp_hidden_size=mlp_hidden,
        max_sequence_length=max_seq_len,
        rope_theta=model_cfg.rope_theta,
        initializer_range=model_cfg.initializer_range,
    )


def load_model_and_tokenizer(cfg: FullConfig) -> Tuple[torch.nn.Module, PreTrainedTokenizerBase]:
    model_family = cfg.model.family.lower()
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.tokenizer,
        use_fast=True,
    )
    tokenizer = _ensure_pad_token(tokenizer)

    if model_family == "llama":
        if not cfg.model.pretrained:
            raise ValueError("For family=llama you must specify `model.pretrained`.")
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model.pretrained,
            torch_dtype=resolve_dtype(cfg.model.dtype),
            use_cache=not cfg.training.gradient_checkpointing,
        )
        model.resize_token_embeddings(len(tokenizer))
    elif model_family == "llada":
        llada_config = build_llada_hf_config(cfg.model, tokenizer)
        model = LLaDAModelLM(llada_config, init_params=True)
        model.to(dtype=resolve_dtype(cfg.model.dtype))
        model.resize_token_embeddings(len(tokenizer))
    else:
        raise ValueError(f"Unknown model family '{cfg.model.family}'. Use llama or llada.")

    if cfg.model.gradient_checkpointing or cfg.training.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    else:
        model.config.use_cache = True

    tokenizer.model_max_length = cfg.data.max_length or tokenizer.model_max_length

    return model, tokenizer

