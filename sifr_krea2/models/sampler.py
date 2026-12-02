"""Standalone Krea 2 flow-matching velocity helper and Euler ODE sampler.

Flow-matching convention (matches Krea 2 Raw & Turbo):
  - t = 1 is pure Gaussian noise, t = 0 is clean data latent.
  - x_t = (1 - t) * x_clean + t * noise.
  - Velocity predicted by SingleStreamDiT: v(x_t, t) ~ noise - x_clean.
  - Euler step from t_curr -> t_prev (with t_prev < t_curr):
      x_{t_prev} = x_{t_curr} + (t_prev - t_curr) * v(x_{t_curr}, t_curr).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from einops import rearrange, repeat
from PIL import Image
from torch import Tensor

from .mmdit import SingleStreamDiT


def pad_text_features(
    features_list: Sequence[Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Right-pad per-sample (L_i, F) flattened text features to (B, L_max, F) + bool mask."""
    max_len = max(int(f.shape[0]) for f in features_list)
    feat_dim = int(features_list[0].shape[-1])
    batch_size = len(features_list)
    features = torch.zeros(batch_size, max_len, feat_dim, device=device, dtype=dtype)
    mask = torch.zeros(batch_size, max_len, device=device, dtype=torch.bool)
    for i, feat in enumerate(features_list):
        ln = int(feat.shape[0])
        features[i, :ln] = feat.to(device=device, dtype=dtype)
        mask[i, :ln] = True
    return features, mask


def prepare_sequence(
    img: Tensor, txtlen: int, patch: int, txtmask: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Patchify (B, C, H, W) latent and construct combined [text | image] 3D RoPE pos + mask."""
    b, _, h, w = img.shape
    h_, w_ = h // patch, w // patch
    imgids = torch.zeros((h_, w_, 3), device=img.device)
    imgids[..., 1] = torch.arange(h_, device=img.device)[:, None]
    imgids[..., 2] = torch.arange(w_, device=img.device)[None, :]
    imgpos = repeat(imgids, "h w three -> b (h w) three", b=b, three=3)
    imgmask = torch.ones(b, h_ * w_, device=img.device, dtype=torch.bool)
    img_tokens = rearrange(img, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)
    txtpos = torch.zeros(b, txtlen, 3, device=img.device)
    mask = torch.cat((txtmask.to(img.device).bool(), imgmask), dim=1)
    pos = torch.cat((txtpos, imgpos), dim=1)
    return img_tokens, pos, mask


def predict_velocity(
    model: SingleStreamDiT,
    latents: Tensor,
    t: Tensor,
    context: Tensor,
    text_mask: Tensor,
    unmasked: bool = False,
) -> Tensor:
    """Predict Krea 2 flow velocity (noise - clean) in unpacked (B, C, H, W) latent space."""
    patch = model.config.patch
    _, _, h, w = latents.shape
    num_layers = model.config.txtlayers
    ctx_4d = context.reshape(
        context.shape[0], context.shape[1], num_layers, context.shape[-1] // num_layers
    )
    img_tokens, pos, mask = prepare_sequence(latents, ctx_4d.shape[1], patch, text_mask)
    out = model(
        img=img_tokens,
        context=ctx_4d,
        t=t,
        pos=pos,
        mask=None if unmasked else mask,
    )
    return rearrange(
        out,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        ph=patch,
        pw=patch,
        h=h // patch,
        w=w // patch,
    )


def krea2_timesteps(
    seq_len: int,
    steps: int,
    min_res: int = 256,
    max_res: int = 1280,
    y1: float = 0.5,
    y2: float = 1.15,
    align: int = 16,
    sigma: float = 1.0,
    mu: float | None = None,
) -> list[float]:
    """Krea 2 resolution-aware exponential time-shifting schedule from t=1 -> t=0."""
    ts = torch.linspace(1.0, 0.0, steps + 1)
    if mu is None:
        x1 = (min_res // align) ** 2
        x2 = (max_res // align) ** 2
        slope = (y2 - y1) / (x2 - x1)
        mu = slope * seq_len + (y1 - slope * x1)
    shifted = math.exp(mu) / (math.exp(mu) + (1.0 / ts - 1.0) ** sigma)
    return shifted.tolist()


class Krea2Sampler:
    """Deterministic Euler ODE sampler for Krea 2 rollouts (SIFR requires no SDE likelihoods)."""

    def __init__(
        self,
        transformer: SingleStreamDiT,
        vae=None,
        vae_scale_factor: int = 8,
        schedule_min_res: int = 256,
        schedule_max_res: int = 1280,
        schedule_y1: float = 0.5,
        schedule_y2: float = 1.15,
        schedule_mu: float | None = None,
    ):
        self.transformer = transformer
        self.vae = vae
        self.vae_scale_factor = vae_scale_factor
        self.schedule_min_res = schedule_min_res
        self.schedule_max_res = schedule_max_res
        self.schedule_y1 = schedule_y1
        self.schedule_y2 = schedule_y2
        self.schedule_mu = schedule_mu

    @torch.no_grad()
    def sample_latents(
        self,
        cond_embeds: Sequence[Tensor],
        uncond_embeds: Sequence[Tensor] | None = None,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 50,
        guidance_scale: float = 3.5,
        seeds: Sequence[int] | None = None,
        initial_noise: Tensor | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Integrate the Krea 2 flow ODE from t=1 -> t=0 and return clean flow-space latents."""
        dev = torch.device(device) if device is not None else self.transformer.device
        dt = dtype if dtype is not None else self.transformer.dtype
        patch = self.transformer.config.patch
        c = self.transformer.config.channels
        lh, lw = height // self.vae_scale_factor, width // self.vae_scale_factor
        batch_size = len(cond_embeds)

        if initial_noise is not None:
            latents = initial_noise.to(device=dev, dtype=torch.float32)
        else:
            if seeds is not None:
                if len(seeds) != batch_size:
                    raise ValueError(f"Expected {batch_size} seeds, got {len(seeds)}")
                parts = []
                for s in seeds:
                    g = torch.Generator(device="cpu").manual_seed(int(s))
                    parts.append(torch.randn((1, c, lh, lw), generator=g, dtype=torch.float32))
                latents = torch.cat(parts, dim=0).to(device=dev)
            else:
                latents = torch.randn((batch_size, c, lh, lw), device=dev, dtype=torch.float32)

        cond_feats, cond_mask = pad_text_features(cond_embeds, dev, dt)
        # Note: Krea 2's CFG formula is v_cond + cfg_scale * (v_cond - v_uncond)
        # where cfg_scale = guidance_scale - 1.0 matches standard v_uncond + guidance_scale * (v_cond - v_uncond).
        do_cfg = guidance_scale > 1.0 and uncond_embeds is not None
        if do_cfg:
            uncond_feats, uncond_mask = pad_text_features(uncond_embeds, dev, dt)
        else:
            uncond_feats = uncond_mask = None

        can_omit_mask = batch_size > 1
        cond_unmasked = can_omit_mask and all(
            int(f.shape[0]) == int(cond_feats.shape[1]) for f in cond_embeds
        )
        uncond_unmasked = (
            can_omit_mask
            and do_cfg
            and all(int(f.shape[0]) == int(uncond_feats.shape[1]) for f in uncond_embeds)
        )

        gh, gw = lh // patch, lw // patch
        ts = krea2_timesteps(
            seq_len=gh * gw,
            steps=num_inference_steps,
            min_res=self.schedule_min_res,
            max_res=self.schedule_max_res,
            y1=self.schedule_y1,
            y2=self.schedule_y2,
            align=self.vae_scale_factor * patch,
            mu=self.schedule_mu,
        )

        for t_curr, t_prev in zip(ts[:-1], ts[1:]):
            t_tensor = torch.full((batch_size,), t_curr, device=dev, dtype=dt)
            v_cond = predict_velocity(
                self.transformer,
                latents.to(dt),
                t_tensor,
                cond_feats,
                cond_mask,
                unmasked=cond_unmasked,
            )
            if do_cfg:
                v_uncond = predict_velocity(
                    self.transformer,
                    latents.to(dt),
                    t_tensor,
                    uncond_feats,
                    uncond_mask,
                    unmasked=uncond_unmasked,
                )
                v = v_uncond + guidance_scale * (v_cond - v_uncond)
            else:
                v = v_cond
            latents = latents + (t_prev - t_curr) * v.float()

        return latents

    @torch.no_grad()
    def sample(
        self,
        cond_embeds: Sequence[Tensor],
        uncond_embeds: Sequence[Tensor] | None = None,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 50,
        guidance_scale: float = 3.5,
        seeds: Sequence[int] | None = None,
        tiled_vae: bool = False,
    ) -> tuple[list[Image.Image], Tensor]:
        """Sample clean flow-space latents and decode to PIL images."""
        if self.vae is None:
            raise RuntimeError("Krea2Sampler requires a Krea2VAE instance to decode PIL images")
        latents = self.sample_latents(
            cond_embeds=cond_embeds,
            uncond_embeds=uncond_embeds,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seeds=seeds,
        )
        images = self.vae.decode_to_pil(latents, tiled=tiled_vae)
        return images, latents
