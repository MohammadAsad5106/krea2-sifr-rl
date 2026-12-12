"""Configuration dataclasses and YAML loader for standalone Krea 2 SIFR runs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelSettings:
    base_model_path: str = "Comfy-Org/Krea-2"
    checkpoint_filename: str | None = "diffusion_models/krea2_raw_bf16.safetensors"
    text_encoder_path: str = "Qwen/Qwen3-VL-4B-Instruct"
    vae_path: str = "Qwen/Qwen-Image"
    vae_subfolder: str | None = "vae"
    pretrained_lora_path: str | None = "krea2_SIFR_41500.safetensors"
    lora_rank: int = 32
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    transformer_only: bool = False
    dtype: str = "bf16"
    lora_dtype: str = "fp32"
    gradient_checkpointing: bool = True
    experimental_int8: bool = False
    low_vram: bool = True
    max_text_length: int = 512
    schedule_mu: float | None = None


@dataclass
class RolloutSettings:
    backend: str = "native"  # "native" or "comfyui"
    policy: str = "ema"  # "ema" (paper Algorithm 1 default) or "live"
    width: int = 1024
    height: int = 1024
    steps: int = 50
    guidance_scale: float = 3.5
    negative_prompt: str = ""
    samples_per_prompt: int = 4
    batch_size: int = 2
    tiled_vae: bool = False
    # ComfyUI backend options
    comfyui_url: str = "http://127.0.0.1:8188"
    comfyui_workflow_path: str | None = None
    comfyui_lora_dir: str | None = None
    comfyui_external_round_dir: str | None = None
    comfyui_verify_decode: bool = True


@dataclass
class RewardSettings:
    backend: str = "photorealism"  # "photorealism" or "human"
    # Automated photorealism multi-reward weights (used when backend == "photorealism")
    use_pickscore: bool = True
    pickscore_weight: float = 1.0
    use_clip_realism: bool = True
    clip_realism_weight: float = 1.0
    use_clip_prompt: bool = True
    clip_prompt_weight: float = 0.5
    use_naturalness: bool = True
    naturalness_weight: float = 0.25
    normalize_per_component: bool = True
    reward_device: str = "cuda"
    # Human-in-the-loop options (used when backend == "human")
    human_poll_interval: float = 2.0
    human_review_port: int | None = None


@dataclass
class SIFRAlgorithmSettings:
    # Core SIFR hyperparameters (Liao et al., arXiv:2611.09175)
    num_rounds: int = 10
    steps_per_round: int = 20  # S optimizer steps per round
    batch_size: int = 1
    gradient_accumulation: int = 1
    learning_rate: float = 3e-5
    weight_decay: float = 0.0
    optimizer: str = "adamw8bit"  # "adamw" or "adamw8bit"
    max_grad_norm: float = 1.0
    timestep_sampling: str = "uniform"  # "uniform" (paper default), "logit_normal", "shift"
    logit_mean: float = 0.0
    logit_std: float = 1.0
    flow_shift: float = 1.0
    advantage_eps: float = 1e-6
    advantage_clip: float | None = None

    # EMA reference constraint (Section 3.2 & Algorithm 1)
    reference_decay: float = 0.5  # beta = 0.5 (paper default)
    drift_ema_decay: float = 0.9
    budget_ratio: float = 0.01  # kappa
    lambda_init: float = 0.01
    lambda_min: float = 1e-3
    lambda_max: float = 10.0
    lambda_rate: float = 0.1  # tau

    # Optional second frozen-reference constraint (Section 3.1-3.2) to anchor
    # long RL runs to the initial LoRA.
    frozen_ref_enabled: bool = False
    frozen_budget_ratio: float = 0.05
    frozen_lambda_init: float = 0.005
    frozen_lambda_min: float = 1e-4
    frozen_lambda_max: float = 5.0
    frozen_lambda_rate: float = 0.05


@dataclass
class SIFRRunConfig:
    run_name: str = "krea2_sifr_photorealism"
    output_dir: str = "outputs"
    device: str = "cuda"
    seed: int = 42
    save_every_rounds: int = 1
    save_dtype: str = "bf16"
    trigger_word: str = ""
    prompts: list[str] = field(default_factory=list)
    model: ModelSettings = field(default_factory=ModelSettings)
    rollout: RolloutSettings = field(default_factory=RolloutSettings)
    reward: RewardSettings = field(default_factory=RewardSettings)
    sifr: SIFRAlgorithmSettings = field(default_factory=SIFRAlgorithmSettings)

    def validate(self) -> None:
        if not isinstance(self.model.experimental_int8, bool):
            raise ValueError("model.experimental_int8 must be a boolean")
        if not self.prompts or any(not isinstance(p, str) or not p.strip() for p in self.prompts):
            raise ValueError("prompts must be a non-empty list of non-empty strings")
        if any(size <= 0 or size % 16 != 0 for size in (self.rollout.width, self.rollout.height)):
            raise ValueError("rollout.width and rollout.height must be positive multiples of 16")
        for name, value in (
            ("save_every_rounds", self.save_every_rounds),
            ("rollout.batch_size", self.rollout.batch_size),
            ("rollout.steps", self.rollout.steps),
            ("sifr.batch_size", self.sifr.batch_size),
            ("sifr.gradient_accumulation", self.sifr.gradient_accumulation),
            ("sifr.steps_per_round", self.sifr.steps_per_round),
            ("sifr.num_rounds", self.sifr.num_rounds),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.rollout.samples_per_prompt < 2:
            raise ValueError("rollout.samples_per_prompt must be >= 2")
        if self.rollout.policy not in ("ema", "live"):
            raise ValueError("rollout.policy must be 'ema' or 'live'")
        if self.rollout.backend not in ("native", "comfyui"):
            raise ValueError("rollout.backend must be 'native' or 'comfyui'")
        if self.reward.backend not in ("photorealism", "human"):
            raise ValueError("reward.backend must be 'photorealism' or 'human'")
        if not (0.0 <= self.sifr.reference_decay < 1.0):
            raise ValueError("sifr.reference_decay must be in [0, 1)")
        if not (0.0 <= self.sifr.drift_ema_decay < 1.0):
            raise ValueError("sifr.drift_ema_decay must be in [0, 1)")
        if not (self.sifr.lambda_min <= self.sifr.lambda_init <= self.sifr.lambda_max):
            raise ValueError("sifr.lambda_init must be within [lambda_min, lambda_max]")
        if not math.isfinite(self.sifr.learning_rate) or self.sifr.learning_rate <= 0:
            raise ValueError("sifr.learning_rate must be positive and finite")


def _update_dataclass(obj: Any, values: dict[str, Any] | None) -> None:
    if not values:
        return
    for key, val in values.items():
        if not hasattr(obj, key):
            raise ValueError(f"Unknown config field {key!r} for {type(obj).__name__}")
        setattr(obj, key, val)


def load_config(path: str | Path) -> SIFRRunConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = SIFRRunConfig()
    for top_key in (
        "run_name",
        "output_dir",
        "device",
        "seed",
        "save_every_rounds",
        "save_dtype",
        "trigger_word",
        "prompts",
    ):
        if top_key in raw:
            setattr(cfg, top_key, raw[top_key])
    _update_dataclass(cfg.model, raw.get("model"))
    _update_dataclass(cfg.rollout, raw.get("rollout"))
    _update_dataclass(cfg.reward, raw.get("reward"))
    _update_dataclass(cfg.sifr, raw.get("sifr"))
    cfg.validate()
    return cfg
