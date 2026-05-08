"""Tiny transformers wrapper for Gemma 4 E2B-it.

bf16 on CUDA. Single-prompt generation with `n` returns for best-of-N rollouts.
Used by scripts/eval_policy.py and scripts/train_grpo.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from config import MODEL_ID  # noqa: E402


@dataclass
class GenCfg:
    temperature: float = 0.8
    top_p: float = 0.95
    max_new_tokens: int = 512


class LM:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        dtype=torch.bfloat16,
        device: str = "cuda",
        adapter_path: Optional[Path] = None,
        seed: int = 0,
    ):
        set_seed(seed)
        torch.manual_seed(seed)
        self.model_id = model_id
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map=device,
        )
        if adapter_path is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter_path))
        self.model.eval()

    @torch.inference_mode()
    def complete(self, prompt: str, cfg: GenCfg, n: int = 1) -> list[str]:
        msgs = [{"role": "user", "content": prompt}]
        chat = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
        )
        enc = self.tokenizer(chat, return_tensors="pt").to(self.device)
        prompt_len = enc.input_ids.shape[1]
        out = self.model.generate(
            **enc,
            do_sample=True,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_new_tokens=cfg.max_new_tokens,
            num_return_sequences=n,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        new_tokens = out[:, prompt_len:]
        return [self.tokenizer.decode(seq, skip_special_tokens=True) for seq in new_tokens]
