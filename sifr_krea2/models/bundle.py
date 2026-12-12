"""High-level loader assembling Krea 2 SingleStreamDiT, LoRA, Qwen3-VL, and Qwen-Image VAE."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch

from .lora import Krea2LoRAAdapter
from .mmdit import KREA2_MMDIT_CONFIG, SingleMMDiTConfig, SingleStreamDiT
from .sampler import Krea2Sampler
from .text_encoder import DEFAULT_QWEN3_VL_REPO, Krea2TextEncoder
from .vae import DEFAULT_QWEN_IMAGE_VAE_REPO, Krea2VAE


def resolve_mmdit_checkpoint(
    name_or_path: str,
    filename: str | None = None,
    hf_token: str | None = None,
) -> Path:
    """Resolve a local .safetensors file, directory, or HuggingFace repo ID."""
    path = Path(name_or_path)
    if path.is_file():
        return path
    if path.is_dir():
        if filename:
            candidate = path / filename
            if candidate.is_file():
                return candidate
            raise FileNotFoundError(f"Checkpoint {candidate} not found")
        files = sorted(path.glob("*.safetensors"))
        if len(files) == 1:
            return files[0]
        raise FileNotFoundError(
            f"Expected 1 .safetensors in {path}, found {[f.name for f in files]}"
        )
    import huggingface_hub

    fname = filename or (name_or_path.split("/")[-1].split("-")[-1].lower() + ".safetensors")
    token = hf_token or os.getenv("HF_TOKEN")
    downloaded = huggingface_hub.hf_hub_download(
        repo_id=name_or_path, filename=fname, token=token
    )
    return Path(downloaded)


@dataclass
class Krea2ModelBundle:
    transformer: SingleStreamDiT
    lora: Krea2LoRAAdapter
    text_encoder: Krea2TextEncoder | None
    vae: Krea2VAE | None
    sampler: Krea2Sampler

    @classmethod
    def load(
        cls,
        base_model_path: str,
        lora_path: str | Path | None = None,
        checkpoint_filename: str | None = None,
        text_encoder_path: str = DEFAULT_QWEN3_VL_REPO,
        vae_path: str = DEFAULT_QWEN_IMAGE_VAE_REPO,
        vae_subfolder: str | None = "vae",
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        lora_dtype: torch.dtype = torch.float32,
        lora_rank: int = 32,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        transformer_only: bool = False,
        gradient_checkpointing: bool = True,
        load_text_encoder: bool = True,
        load_vae: bool = True,
        max_text_length: int = 512,
        schedule_mu: float | None = None,
        experimental_int8: bool = False,
    ) -> "Krea2ModelBundle":
        ckpt_path = resolve_mmdit_checkpoint(base_model_path, filename=checkpoint_filename)
        config = SingleMMDiTConfig(**KREA2_MMDIT_CONFIG)
        transformer = SingleStreamDiT.from_safetensors(ckpt_path, dtype=dtype, config=config)
        if not experimental_int8:
            transformer.to(device)
        transformer.eval()
        if gradient_checkpointing:
            transformer.enable_gradient_checkpointing()

        if lora_path is not None:
            lora = Krea2LoRAAdapter.from_safetensors(
                transformer=transformer,
                lora_path=lora_path,
                lora_dtype=lora_dtype,
                dropout=lora_dropout,
                strict=True,
            )
        else:
            lora = Krea2LoRAAdapter.inject(
                transformer=transformer,
                rank=lora_rank,
                alpha=lora_alpha,
                lora_dtype=lora_dtype,
                dropout=lora_dropout,
                transformer_only=transformer_only,
            )

        if experimental_int8:
            from .int8 import quantize_frozen_linears

            count = quantize_frozen_linears(transformer.blocks)
            if not count:
                raise RuntimeError("No frozen transformer projections available for INT8")
            transformer.to(device)
            print(f"[SIFR] Experimental INT8 enabled for {count} frozen projections", flush=True)

        text_encoder = (
            Krea2TextEncoder.from_pretrained(
                text_encoder_path,
                dtype=dtype,
                device=device,
                max_length=max_text_length,
            )
            if load_text_encoder
            else None
        )
        vae = (
            Krea2VAE.from_pretrained(
                vae_path,
                subfolder=vae_subfolder,
                dtype=dtype,
                device=device,
            )
            if load_vae
            else None
        )
        sampler = Krea2Sampler(transformer=transformer, vae=vae, schedule_mu=schedule_mu)
        return cls(
            transformer=transformer,
            lora=lora,
            text_encoder=text_encoder,
            vae=vae,
            sampler=sampler,
        )
