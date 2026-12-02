"""Standalone Qwen3-VL-4B text encoder wrapper for Krea 2.

Krea 2 conditions on a stack of 12 hidden-state layers pulled from
Qwen3-VL-4B-Instruct wrapped in a fixed instruction template, with the
34-token system prefix sliced off.
"""

from __future__ import annotations

import os
from typing import Sequence

import torch
from torch import Tensor

SELECT_LAYERS: tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)

PROMPT_TEMPLATE_ENCODE_PREFIX = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, "
    "texture, quantity, text, spatial relationships of the objects and "
    "background:<|im_end|>\n<|im_start|>user\n"
)
PROMPT_TEMPLATE_ENCODE_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
PROMPT_TEMPLATE_ENCODE_START_IDX = 34

DEFAULT_QWEN3_VL_REPO = "Qwen/Qwen3-VL-4B-Instruct"


class Krea2TextEncoder:
    """Loads Qwen3-VL-4B-Instruct (text tower only) and encodes prompts for Krea 2."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        suffix_tokenizer,
        max_length: int = 512,
        select_layers: Sequence[int] = SELECT_LAYERS,
        prefix_idx: int = PROMPT_TEMPLATE_ENCODE_START_IDX,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.suffix_tokenizer = suffix_tokenizer
        self.max_length = int(max_length)
        self.select_layers = tuple(select_layers)
        self.prefix_idx = int(prefix_idx)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str = DEFAULT_QWEN3_VL_REPO,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        max_length: int = 512,
        hf_token: str | None = None,
    ) -> "Krea2TextEncoder":
        from transformers import (
            AutoTokenizer,
            Qwen2TokenizerFast,
            Qwen3VLForConditionalGeneration,
        )

        token = hf_token or os.getenv("HF_TOKEN")
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, max_length=max_length, token=token
        )
        suffix_tokenizer = Qwen2TokenizerFast.from_pretrained(
            model_path, max_length=max_length, token=token
        )
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=dtype, token=token
        )
        # Drop vision tower for T2I to save VRAM and avoid slow bf16 Conv3d patch_embed
        if getattr(model.model, "visual", None) is not None:
            model.model.visual = None
        model.eval()
        model.requires_grad_(False)
        model.to(device)
        return cls(
            model=model,
            tokenizer=tokenizer,
            suffix_tokenizer=suffix_tokenizer,
            max_length=max_length,
        )

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def to(self, device: torch.device | str) -> "Krea2TextEncoder":
        self.model.to(device)
        return self

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> Tensor:
        """Encode a single prompt -> flattened (L, num_layers * hidden_dim) tensor."""
        device = self.device
        suffix_inputs = self.suffix_tokenizer(
            text=[PROMPT_TEMPLATE_ENCODE_SUFFIX], return_tensors="pt"
        ).to(device, non_blocking=True)
        suffix_ids = suffix_inputs["input_ids"]
        suffix_mask = suffix_inputs["attention_mask"].bool()

        text = PROMPT_TEMPLATE_ENCODE_PREFIX + prompt
        inputs = self.tokenizer(
            [text],
            truncation=True,
            return_length=False,
            return_overflowing_tokens=False,
            max_length=self.max_length + self.prefix_idx,
            return_tensors="pt",
        ).to(device, non_blocking=True)

        input_ids = torch.cat([inputs["input_ids"], suffix_ids], dim=1)
        mask = torch.cat([inputs["attention_mask"].bool(), suffix_mask], dim=1)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=mask,
            output_hidden_states=True,
        )
        # (1, L_full, num_layers, hidden) -> slice off system prefix -> (L, num_layers * hidden)
        stacked = torch.stack(
            [outputs.hidden_states[i] for i in self.select_layers], dim=2
        )
        sliced = stacked[0, self.prefix_idx :]
        return sliced.reshape(sliced.shape[0], -1).contiguous()

    @torch.no_grad()
    def encode_prompts(self, prompts: Sequence[str], cache_device: str = "cpu") -> list[Tensor]:
        return [self.encode_prompt(p).to(cache_device) for p in prompts]
