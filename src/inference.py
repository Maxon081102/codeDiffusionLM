import logging
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    max_new_tokens: int = 128
    steps: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    cfg_scale: float = 0.0
    block_length: int = 128
    remasking_strategy: str = "low_confidence"


@dataclass
class GenerationOutput:
    generated_text: str
    input_text: str
    full_text: str
    num_tokens_generated: int
    generation_time_ms: float
    tokens_per_second: float


def add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        return logits
    
    uniform = torch.rand_like(logits)
    uniform = torch.clamp(uniform, min=1e-10, max=1.0 - 1e-10)
    gumbel_noise = -torch.log(-torch.log(uniform))
    
    return logits + temperature * gumbel_noise


def get_num_transfer_tokens(
    mask_index: torch.Tensor,
    step: int,
    total_steps: int,
    remasking_strategy: str = "low_confidence",
) -> int:
    num_masked = mask_index.sum().item()
    
    if remasking_strategy == "uniform":
        tokens_per_step = num_masked / (total_steps - step)
        return max(1, int(tokens_per_step))
    else:
        ratio = (step + 1) / total_steps
        target_unmasked = int(ratio * num_masked)
        current_unmasked = (mask_index.shape[-1] - num_masked)
        return max(1, target_unmasked)


class LLaDAInference:
    
    def __init__(
        self,
        model_name: str = "inclusionAI/LLaDA-MoE-7B-A1B-Base",
        device: Optional[str] = None,
        dtype: torch.dtype = torch.bfloat16,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.load_in_8bit = load_in_8bit
        self.load_in_4bit = load_in_4bit
        
        self.model = None
        self.tokenizer = None
        self.mask_token_id = None
        
        logger.info(f"Initialized LLaDA inference for {model_name}")
        logger.info(f"Device: {self.device}, dtype: {self.dtype}")
    
    def load_model(self) -> None:
        logger.info(f"Loading model {self.model_name}...")
        start_time = time.time()
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        model_kwargs = {
            "trust_remote_code": True,
            "device_map": "auto" if self.device == "cuda" else None,
        }
        
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self.dtype,
                bnb_4bit_use_double_quant=True,
            )
        elif self.load_in_8bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
            )
        else:
            model_kwargs["torch_dtype"] = self.dtype
        
        self.model = AutoModel.from_pretrained(self.model_name, **model_kwargs)
        
        if not (self.load_in_4bit or self.load_in_8bit) and self.device != "auto":
            self.model = self.model.to(self.device)
        
        self.model.eval()
        
        self.mask_token_id = self.tokenizer.mask_token_id
        if self.mask_token_id is None:
            self.mask_token_id = self.tokenizer.pad_token_id
        if self.mask_token_id is None:
            self.mask_token_id = 126336
        
        load_time = time.time() - start_time
        logger.info(f"Model loaded in {load_time:.2f}s")
        logger.info(f"Mask token ID: {self.mask_token_id}")
    
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None
    
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> GenerationOutput:
        if not self.is_loaded():
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        config = config or GenerationConfig()
        start_time = time.time()
        
        input_ids = self.tokenizer.encode(
            prompt,
            return_tensors="pt",
            add_special_tokens=True,
        ).to(self.device)
        
        prompt_length = input_ids.shape[1]
        
        output_ids = self._diffusion_generate(
            input_ids=input_ids,
            max_new_tokens=config.max_new_tokens,
            steps=config.steps,
            temperature=config.temperature,
            cfg_scale=config.cfg_scale,
            block_length=config.block_length,
            remasking_strategy=config.remasking_strategy,
        )
        
        generation_time_ms = (time.time() - start_time) * 1000
        
        full_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        generated_text = self.tokenizer.decode(
            output_ids[0, prompt_length:],
            skip_special_tokens=True,
        )
        
        num_tokens = output_ids.shape[1] - prompt_length
        tokens_per_second = num_tokens / (generation_time_ms / 1000) if generation_time_ms > 0 else 0
        
        return GenerationOutput(
            generated_text=generated_text,
            input_text=prompt,
            full_text=full_text,
            num_tokens_generated=num_tokens,
            generation_time_ms=generation_time_ms,
            tokens_per_second=tokens_per_second,
        )
    
    def _diffusion_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        steps: int,
        temperature: float,
        cfg_scale: float,
        block_length: int,
        remasking_strategy: str,
    ) -> torch.Tensor:
        batch_size = input_ids.shape[0]
        prompt_length = input_ids.shape[1]
        device = input_ids.device
        
        gen_length = min(max_new_tokens, block_length)
        total_length = prompt_length + gen_length
        
        x = torch.full(
            (batch_size, total_length),
            self.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        x[:, :prompt_length] = input_ids
        
        prompt_mask = torch.zeros(batch_size, total_length, dtype=torch.bool, device=device)
        prompt_mask[:, :prompt_length] = True
        
        for step in range(steps):
            mask_index = (x == self.mask_token_id) & ~prompt_mask
            
            if not mask_index.any():
                break
            
            with torch.autocast(device_type=device.type if hasattr(device, 'type') else 'cuda', dtype=self.dtype):
                outputs = self.model(x)
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            
            if cfg_scale > 0:
                x_uncond = x.clone()
                x_uncond[:, :prompt_length] = self.mask_token_id
                
                with torch.autocast(device_type=device.type if hasattr(device, 'type') else 'cuda', dtype=self.dtype):
                    outputs_uncond = self.model(x_uncond)
                    logits_uncond = outputs_uncond.logits if hasattr(outputs_uncond, 'logits') else outputs_uncond[0]
                
                logits = logits_uncond + cfg_scale * (logits - logits_uncond)
            
            logits = add_gumbel_noise(logits, temperature)
            
            predicted_tokens = logits.argmax(dim=-1)
            
            probs = F.softmax(logits, dim=-1)
            confidence = probs.gather(-1, predicted_tokens.unsqueeze(-1)).squeeze(-1)
            
            confidence = confidence.masked_fill(~mask_index, float('inf'))
            
            num_to_unmask = get_num_transfer_tokens(
                mask_index,
                step,
                steps,
                remasking_strategy,
            )
            
            if remasking_strategy == "low_confidence":
                flat_confidence = confidence.view(batch_size, -1)
                flat_mask_index = mask_index.view(batch_size, -1)
                
                selection_scores = flat_confidence.clone()
                selection_scores[~flat_mask_index] = float('-inf')
                selection_scores = -selection_scores
                
                _, top_indices = selection_scores.topk(min(num_to_unmask, flat_mask_index.sum().item()), dim=-1)
                
                unmask_positions = torch.zeros_like(flat_mask_index)
                unmask_positions.scatter_(1, top_indices, True)
                unmask_positions = unmask_positions.view(batch_size, total_length)
                
            elif remasking_strategy == "random":
                flat_mask_index = mask_index.view(batch_size, -1)
                num_masked = flat_mask_index.sum().item()
                
                perm = torch.randperm(num_masked, device=device)[:min(num_to_unmask, num_masked)]
                
                masked_positions = flat_mask_index.nonzero()
                unmask_positions = torch.zeros_like(flat_mask_index)
                selected_positions = masked_positions[perm]
                unmask_positions[selected_positions[:, 0], selected_positions[:, 1]] = True
                unmask_positions = unmask_positions.view(batch_size, total_length)
                
            else:
                cumsum = mask_index.cumsum(dim=-1)
                unmask_positions = (cumsum <= num_to_unmask) & mask_index
            
            x = torch.where(unmask_positions, predicted_tokens, x)
        
        remaining_mask = (x == self.mask_token_id) & ~prompt_mask
        if remaining_mask.any():
            with torch.autocast(device_type=device.type if hasattr(device, 'type') else 'cuda', dtype=self.dtype):
                outputs = self.model(x)
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            
            logits = add_gumbel_noise(logits, temperature)
            predicted_tokens = logits.argmax(dim=-1)
            x = torch.where(remaining_mask, predicted_tokens, x)
        
        return x
    
    @torch.no_grad()
    def generate_batch(
        self,
        prompts: List[str],
        config: Optional[GenerationConfig] = None,
    ) -> List[GenerationOutput]:
        return [self.generate(prompt, config) for prompt in prompts]
    
    def get_model_info(self) -> dict:
        if not self.is_loaded():
            return {"loaded": False, "model_name": self.model_name}
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            "loaded": True,
            "model_name": self.model_name,
            "device": str(self.device),
            "dtype": str(self.dtype),
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "total_parameters_human": f"{total_params / 1e9:.2f}B",
            "mask_token_id": self.mask_token_id,
            "quantization": "4bit" if self.load_in_4bit else "8bit" if self.load_in_8bit else "none",
        }


_inference_engine: Optional[LLaDAInference] = None


def get_inference_engine(
    model_name: str = "inclusionAI/LLaDA-MoE-7B-A1B-Base",
    **kwargs,
) -> LLaDAInference:
    global _inference_engine
    
    if _inference_engine is None or _inference_engine.model_name != model_name:
        _inference_engine = LLaDAInference(model_name=model_name, **kwargs)
    
    return _inference_engine


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    engine = LLaDAInference(
        model_name="inclusionAI/LLaDA-MoE-7B-A1B-Base",
        load_in_4bit=True,
    )
    
    print("Loading model...")
    engine.load_model()
    
    print("\nModel info:")
    print(engine.get_model_info())
    
    prompt = "def fibonacci(n):"
    print(f"\nPrompt: {prompt}")
    
    config = GenerationConfig(
        max_new_tokens=64,
        steps=64,
        temperature=0.0,
    )
    
    output = engine.generate(prompt, config)
    
    print(f"\nGenerated text:\n{output.generated_text}")
    print(f"\nTokens: {output.num_tokens_generated}")
    print(f"Time: {output.generation_time_ms:.2f}ms")
    print(f"Speed: {output.tokens_per_second:.2f} tokens/s")
