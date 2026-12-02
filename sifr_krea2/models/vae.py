"""Standalone Qwen-Image VAE wrapper for Krea 2.

Krea 2 uses the 16-channel f8 Qwen-Image (Wan-style video) VAE with a singleton
temporal axis and per-channel latent normalization (latents_mean / latents_std).
Provides exact conversion between:
  - Flow-space latents (normalized, zero-mean unit-std, shape [B, 16, H/8, W/8])
  - ComfyUI SaveLatent tensors (unnormalized, shape [B, 16, H/8, W/8] or [B, 16, 1, H/8, W/8])
  - RGB images in [-1, 1] or PIL Images.
"""

from __future__ import annotations

import os
from typing import Sequence

import torch
from PIL import Image
from torch import Tensor

DEFAULT_QWEN_IMAGE_VAE_REPO = "Qwen/Qwen-Image"


class Krea2VAE:
    """Wrapper around diffusers' AutoencoderKLQwenImage with exact Krea 2 normalization."""

    scale_factor: int = 8

    def __init__(self, vae: torch.nn.Module):
        self.vae = vae
        self.vae.eval()
        self.vae.requires_grad_(False)

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str = DEFAULT_QWEN_IMAGE_VAE_REPO,
        subfolder: str | None = "vae",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        hf_token: str | None = None,
    ) -> "Krea2VAE":
        from diffusers import AutoencoderKLQwenImage

        token = hf_token or os.getenv("HF_TOKEN")
        kwargs: dict = {"torch_dtype": dtype, "token": token}
        if subfolder:
            kwargs["subfolder"] = subfolder
        vae = AutoencoderKLQwenImage.from_pretrained(repo_or_path, **kwargs)
        vae.to(device)
        return cls(vae)

    @property
    def device(self) -> torch.device:
        return next(self.vae.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.vae.parameters()).dtype

    def to(self, device: torch.device | str) -> "Krea2VAE":
        self.vae.to(device)
        return self

    def latent_stats(
        self, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
    ) -> tuple[Tensor, Tensor]:
        """Return (mean, std) tensors with shape (1, C, 1, 1)."""
        mean = torch.tensor(self.vae.config.latents_mean, device=device, dtype=dtype).view(
            1, -1, 1, 1
        )
        std = torch.tensor(self.vae.config.latents_std, device=device, dtype=dtype).view(
            1, -1, 1, 1
        )
        return mean, std

    def comfy_latent_to_flow(self, raw_latent: Tensor) -> Tensor:
        """Convert ComfyUI SaveLatent tensor to normalized flow-space latent [B, 16, H/8, W/8]."""
        x = raw_latent.float()
        if x.ndim == 5 and x.shape[2] == 1:
            x = x.squeeze(2)
        mean, std = self.latent_stats(device=x.device, dtype=torch.float32)
        return (x - mean) / std

    def flow_latent_to_comfy(self, flow_latent: Tensor) -> Tensor:
        """Convert normalized flow-space latent [B, 16, H/8, W/8] to unnormalized VAE/ComfyUI space."""
        x = flow_latent.float()
        mean, std = self.latent_stats(device=x.device, dtype=torch.float32)
        return x * std + mean

    @torch.no_grad()
    def encode_images(self, images: Tensor | Sequence[Tensor]) -> Tensor:
        """Encode RGB tensors in [-1, 1] -> normalized flow-space latents [B, 16, H/8, W/8]."""
        device, dtype = self.device, self.dtype
        if isinstance(images, Tensor):
            batch = images.to(device=device, dtype=dtype)
        else:
            batch = torch.stack([img.to(device=device, dtype=dtype) for img in images])
        if batch.ndim == 3:
            batch = batch.unsqueeze(0)
        latents = self.vae.encode(batch.unsqueeze(2)).latent_dist.sample().squeeze(2)
        mean, std = self.latent_stats(device=device, dtype=latents.dtype)
        return (latents - mean) / std

    @torch.no_grad()
    def decode_latents(
        self,
        flow_latents: Tensor,
        tiled: bool = False,
    ) -> Tensor:
        """Decode normalized flow-space latents [B, 16, H/8, W/8] -> RGB tensor in [-1, 1]."""
        device, dtype = self.device, self.dtype
        x = flow_latents.to(device=device, dtype=dtype)
        mean, std = self.latent_stats(device=device, dtype=dtype)
        x = (x * std + mean).unsqueeze(2)
        if tiled:
            self.vae.enable_tiling()
        try:
            decoded = self.vae.decode(x).sample.squeeze(2)
        finally:
            if tiled:
                self.vae.disable_tiling()
        return decoded

    @torch.no_grad()
    def decode_to_pil(
        self, flow_latents: Tensor, tiled: bool = False
    ) -> list[Image.Image]:
        """Decode normalized flow-space latents sequentially to PIL Images."""
        pil_images: list[Image.Image] = []
        for sample in flow_latents.split(1, dim=0):
            decoded = self.decode_latents(sample, tiled=tiled)[0]
            uint8 = (
                ((decoded.float().clamp(-1.0, 1.0) + 1.0) * 127.5)
                .round()
                .to(torch.uint8)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
            pil_images.append(Image.fromarray(uint8))
        return pil_images
