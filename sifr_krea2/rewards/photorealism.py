"""Automated multi-reward photorealism ensemble for Krea 2 SIFR.

Combines complementary signals to improve photographic realism while preserving
prompt fidelity, visual quality, and natural image statistics:
  1. PickScore (yuvalkirstain/PickScore_v1): human preference & perceptual quality.
  2. CLIP Photorealism Contrastive Scorer: cosine margin between real photography
     anchor prompts and CGI/AI/plastic-render negative anchor prompts.
  3. CLIP Prompt Alignment: preserves prompt following so optimization does not
     ignore the text condition.
  4. Natural Image Statistics Scorer: lightweight pixel-space guard penalizing
     extreme clipping/oversaturation or over-smoothed/fried artifacts.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from .base import RewardOutput, RewardScorer

DEFAULT_POSITIVE_REALISM_PROMPTS: tuple[str, ...] = (
    "a candid raw photograph captured on a 35mm camera, natural lighting, realistic skin texture, authentic lens optics",
    "an unedited documentary photograph of a real person in natural ambient light, crisp focus, subtle film grain",
    "a true-to-life photograph taken with a DSLR lens, natural color science, realistic shadows and pores",
)

DEFAULT_NEGATIVE_REALISM_PROMPTS: tuple[str, ...] = (
    "3d render, CGI, plastic skin, airbrushed face, synthetic AI generated art, waxy texture",
    "digital illustration, overprocessed HDR, glossy artificial lighting, smooth doll-like skin",
    "video game screenshot, anime, cartoon, painting, heavily retouched beauty filter",
)


def _as_feature_tensor(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "image_embeds") and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, "text_embeds") and out.text_embeds is not None:
        return out.text_embeds
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    return out[0]


class PickScoreScorer(RewardScorer):
    """PickScore preference reward (Kirstain et al., 2023): primary preference reward in SIFR."""

    def __init__(
        self,
        model_id: str = "yuvalkirstain/PickScore_v1",
        processor_id: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.model_id = model_id
        self.processor_id = processor_id
        self.device = torch.device(device)
        self.dtype = dtype
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from transformers import AutoModel, AutoProcessor

            self._processor = AutoProcessor.from_pretrained(self.processor_id)
            self._model = AutoModel.from_pretrained(self.model_id).eval()
        self._model.to(device=self.device, dtype=self.dtype)

    def offload(self) -> None:
        if self._model is not None:
            self._model.to("cpu")

    @torch.no_grad()
    def score(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        round_dir: Path | None = None,
        manifest: dict | None = None,
    ) -> RewardOutput:
        self._ensure_loaded()
        scores: list[float] = []
        for img, prompt in zip(images, prompts, strict=True):
            img_inputs = self._processor(
                images=img, padding=True, truncation=True, max_length=77, return_tensors="pt"
            ).to(self.device)
            txt_inputs = self._processor(
                text=prompt, padding=True, truncation=True, max_length=77, return_tensors="pt"
            ).to(self.device)
            img_emb = _as_feature_tensor(self._model.get_image_features(**img_inputs)).float()
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            txt_emb = _as_feature_tensor(self._model.get_text_features(**txt_inputs)).float()
            txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            val = (self._model.logit_scale.exp().float() * (txt_emb @ img_emb.T)).squeeze().item()
            scores.append(val)
        return RewardOutput(scores=scores, components={"pickscore": scores}, weights={"pickscore": 1.0})


class _SharedCLIPBackend:
    """Lazy-loaded HuggingFace CLIP backbone shared by realism and prompt-alignment scorers."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-large-patch14",
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = dtype
        self._processor = None
        self._model = None

    def ensure_loaded(self) -> None:
        if self._model is None:
            from transformers import CLIPModel, CLIPProcessor

            self._processor = CLIPProcessor.from_pretrained(self.model_id)
            self._model = CLIPModel.from_pretrained(self.model_id).eval()
        self._model.to(device=self.device, dtype=self.dtype)

    def offload(self) -> None:
        if self._model is not None:
            self._model.to("cpu")

    @torch.no_grad()
    def encode_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        self.ensure_loaded()
        inputs = self._processor(images=list(images), return_tensors="pt").to(self.device)
        feats = _as_feature_tensor(self._model.get_image_features(**inputs)).float()
        return feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        self.ensure_loaded()
        inputs = self._processor(
            text=list(texts), padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)
        feats = _as_feature_tensor(self._model.get_text_features(**inputs)).float()
        return feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)


class CLIPPhotorealismScorer(RewardScorer):
    """Contrastive CLIP photorealism margin: sim(img, real_photo) - sim(img, cgi_ai_art)."""

    def __init__(
        self,
        backend: _SharedCLIPBackend | None = None,
        positive_prompts: Sequence[str] = DEFAULT_POSITIVE_REALISM_PROMPTS,
        negative_prompts: Sequence[str] = DEFAULT_NEGATIVE_REALISM_PROMPTS,
        device: str | torch.device = "cuda",
    ):
        self.backend = backend or _SharedCLIPBackend(device=device)
        self.positive_prompts = tuple(positive_prompts)
        self.negative_prompts = tuple(negative_prompts)

    def offload(self) -> None:
        self.backend.offload()

    @torch.no_grad()
    def score(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        round_dir: Path | None = None,
        manifest: dict | None = None,
    ) -> RewardOutput:
        img_feats = self.backend.encode_images(images)
        pos_feats = self.backend.encode_texts(self.positive_prompts)
        neg_feats = self.backend.encode_texts(self.negative_prompts)
        pos_sim = (img_feats @ pos_feats.T).mean(dim=-1)
        neg_sim = (img_feats @ neg_feats.T).mean(dim=-1)
        scores = (pos_sim - neg_sim).cpu().tolist()
        return RewardOutput(
            scores=scores, components={"clip_realism": scores}, weights={"clip_realism": 1.0}
        )


class CLIPPromptAlignmentScorer(RewardScorer):
    """CLIP cosine similarity between generated image and its conditioning prompt."""

    def __init__(
        self,
        backend: _SharedCLIPBackend | None = None,
        device: str | torch.device = "cuda",
    ):
        self.backend = backend or _SharedCLIPBackend(device=device)

    def offload(self) -> None:
        self.backend.offload()

    @torch.no_grad()
    def score(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        round_dir: Path | None = None,
        manifest: dict | None = None,
    ) -> RewardOutput:
        img_feats = self.backend.encode_images(images)
        txt_feats = self.backend.encode_texts(prompts)
        scores = (img_feats * txt_feats).sum(dim=-1).cpu().tolist()
        return RewardOutput(
            scores=scores, components={"clip_prompt": scores}, weights={"clip_prompt": 1.0}
        )


class NaturalImageStatsScorer(RewardScorer):
    """Lightweight CPU pixel-space naturalness guard.

    Penalizes common RL reward-hacking artifacts:
      - Over-saturation / clipped highlights & shadows
      - Over-smoothed (plastic) or hyper-sharpened (fried) high-frequency energy
    Returns a bounded score in [-2, 1] favoring natural photographic tonal & edge distributions.
    """

    def score(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        round_dir: Path | None = None,
        manifest: dict | None = None,
    ) -> RewardOutput:
        scores: list[float] = []
        for img in images:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
            # Clipping penalty: fraction of pixels pegged at 0 or 1 across channels
            clipped = float(((arr <= 0.005) | (arr >= 0.995)).mean())
            clip_pen = max(0.0, clipped - 0.05) * 4.0

            # Luminance & Laplacian sharpness (log energy centered around natural photo range)
            lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            lap = (
                -4.0 * lum[1:-1, 1:-1]
                + lum[:-2, 1:-1]
                + lum[2:, 1:-1]
                + lum[1:-1, :-2]
                + lum[1:-1, 2:]
            )
            lap_std = float(np.std(lap))
            log_sharp = math.log(max(lap_std, 1e-6))
            # Natural 1024px photographs typically have log(lap_std) around -3.2 to -1.8
            sharp_pen = max(0.0, abs(log_sharp - (-2.5)) - 0.9) * 0.6

            # Dynamic range utilization (penalize flat washed-out images)
            p5, p95 = float(np.percentile(lum, 5)), float(np.percentile(lum, 95))
            contrast = p95 - p5
            contrast_pen = max(0.0, 0.35 - contrast) * 2.0

            val = 1.0 - clip_pen - sharp_pen - contrast_pen
            scores.append(max(-2.0, min(1.0, val)))

        return RewardOutput(
            scores=scores, components={"naturalness": scores}, weights={"naturalness": 1.0}
        )


class CompositePhotorealismScorer(RewardScorer):
    """Combines multiple named RewardScorer instances with configurable weights."""

    def __init__(self, scorers: dict[str, tuple[RewardScorer, float]]):
        if not scorers:
            raise ValueError("CompositePhotorealismScorer requires at least one scorer")
        self.scorers = scorers

    def offload(self) -> None:
        for scorer, _ in self.scorers.values():
            scorer.offload()

    def score(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        round_dir: Path | None = None,
        manifest: dict | None = None,
    ) -> RewardOutput:
        components: dict[str, list[float]] = {}
        weights: dict[str, float] = {}
        weighted_sum = [0.0] * len(images)
        total_w = 0.0

        for name, (scorer, weight) in self.scorers.items():
            if weight == 0.0:
                continue
            out = scorer.score(images, prompts, round_dir=round_dir, manifest=manifest)
            components[name] = list(out.scores)
            weights[name] = float(weight)
            total_w += abs(float(weight))
            for i, v in enumerate(out.scores):
                weighted_sum[i] += float(weight) * float(v)

        if total_w > 0:
            weighted_sum = [v / total_w for v in weighted_sum]
        return RewardOutput(scores=weighted_sum, components=components, weights=weights)


def build_photorealism_scorer(reward_cfg) -> CompositePhotorealismScorer:
    """Factory creating the configured automated photorealism multi-reward ensemble."""
    scorers: dict[str, tuple[RewardScorer, float]] = {}
    clip_backend = (
        _SharedCLIPBackend(device=reward_cfg.reward_device)
        if (reward_cfg.use_clip_realism or reward_cfg.use_clip_prompt)
        else None
    )
    if reward_cfg.use_pickscore:
        scorers["pickscore"] = (
            PickScoreScorer(device=reward_cfg.reward_device),
            reward_cfg.pickscore_weight,
        )
    if reward_cfg.use_clip_realism:
        scorers["clip_realism"] = (
            CLIPPhotorealismScorer(backend=clip_backend),
            reward_cfg.clip_realism_weight,
        )
    if reward_cfg.use_clip_prompt:
        scorers["clip_prompt"] = (
            CLIPPromptAlignmentScorer(backend=clip_backend),
            reward_cfg.clip_prompt_weight,
        )
    if reward_cfg.use_naturalness:
        scorers["naturalness"] = (
            NaturalImageStatsScorer(),
            reward_cfg.naturalness_weight,
        )
    return CompositePhotorealismScorer(scorers)
