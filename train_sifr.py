"""CLI entrypoint for standalone Krea 2 SIFR reinforcement learning.

Usage:
  python train_sifr.py --config configs/krea2_photorealism_sifr.yaml
  python train_sifr.py --verify-lora krea2_SIFR_41500.safetensors
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from sifr_krea2.models.bundle import Krea2ModelBundle
from sifr_krea2.models.lora import Krea2LoRAAdapter, file_sha256, inspect_lora_safetensors
from sifr_krea2.models.mmdit import KREA2_MMDIT_CONFIG, SingleMMDiTConfig, SingleStreamDiT
from sifr_krea2.rewards.human import HumanRatingScorer
from sifr_krea2.rewards.photorealism import build_photorealism_scorer
from sifr_krea2.sifr.config import load_config
from sifr_krea2.sifr.trainer import SIFRTrainer, _resolve_dtype


def verify_lora_compatibility(lora_path: str | Path) -> None:
    """Verify a Krea 2 LoRA safetensors file maps 100% cleanly onto SingleStreamDiT (zero RAM base)."""
    lora_path = Path(lora_path)
    info = inspect_lora_safetensors(lora_path)
    sha = file_sha256(lora_path)
    print(f"LoRA file:   {lora_path}")
    print(f"SHA-256:     {sha}")
    print(f"Tensors:     {info['num_tensors']} ({info['num_modules']} modules)")
    print(f"Ranks:       {info['ranks']}")
    print(f"Base ver:    {info['metadata'].get('ss_base_model_version', 'unknown')}")

    with torch.device("meta"):
        model = SingleStreamDiT(SingleMMDiTConfig(**KREA2_MMDIT_CONFIG))
    adapter = Krea2LoRAAdapter.from_safetensors(model, lora_path, lora_dtype=torch.float32, strict=True)
    print(
        f"Verified:    100% match across all {len(adapter.modules)} modules "
        f"({adapter.num_trainable_parameters():,} trainable LoRA parameters)."
    )


def run_training(config_path: str | Path) -> None:
    cfg = load_config(config_path)
    lora_path = cfg.model.pretrained_lora_path
    if lora_path is not None and not Path(lora_path).is_file():
        raise FileNotFoundError(
            f"LoRA file {lora_path!r} was not found. Set model.pretrained_lora_path "
            "to a local safetensors file, or set it to null to initialize a new LoRA."
        )
    dtype = _resolve_dtype(cfg.model.dtype)
    lora_dtype = _resolve_dtype(cfg.model.lora_dtype)

    print(f"[SIFR] Loading Krea 2 bundle for run {cfg.run_name!r} on {cfg.device}...", flush=True)
    bundle = Krea2ModelBundle.load(
        base_model_path=cfg.model.base_model_path,
        lora_path=cfg.model.pretrained_lora_path,
        checkpoint_filename=cfg.model.checkpoint_filename,
        text_encoder_path=cfg.model.text_encoder_path,
        vae_path=cfg.model.vae_path,
        vae_subfolder=cfg.model.vae_subfolder,
        device=cfg.device,
        dtype=dtype,
        lora_dtype=lora_dtype,
        lora_rank=cfg.model.lora_rank,
        lora_alpha=cfg.model.lora_alpha,
        lora_dropout=cfg.model.lora_dropout,
        transformer_only=cfg.model.transformer_only,
        gradient_checkpointing=cfg.model.gradient_checkpointing,
        load_text_encoder=True,
        load_vae=True,
        max_text_length=cfg.model.max_text_length,
        schedule_mu=cfg.model.schedule_mu,
        experimental_int8=cfg.model.experimental_int8,
    )
    print(
        f"[SIFR] Loaded LoRA ({len(bundle.lora.modules)} modules, "
        f"{bundle.lora.num_trainable_parameters():,} trainable params).",
        flush=True,
    )

    prompts = (
        [
            p if cfg.trigger_word in p else f"{cfg.trigger_word}, {p}"
            for p in cfg.prompts
        ]
        if cfg.trigger_word
        else list(cfg.prompts)
    )
    print(f"[SIFR] Pre-encoding {len(prompts)} prompts with Qwen3-VL...", flush=True)
    prompt_embeds = bundle.text_encoder.encode_prompts(prompts, cache_device="cpu")
    negative_embed = (
        bundle.text_encoder.encode_prompt(cfg.rollout.negative_prompt).cpu()
        if cfg.rollout.guidance_scale > 1.0
        else None
    )
    if cfg.model.low_vram and bundle.text_encoder is not None:
        bundle.text_encoder.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if cfg.reward.backend == "photorealism":
        scorer = build_photorealism_scorer(cfg.reward)
    elif cfg.reward.backend == "human":
        scorer = HumanRatingScorer(poll_interval=cfg.reward.human_poll_interval)
    else:
        raise ValueError(f"Unsupported reward backend: {cfg.reward.backend!r}")

    trainer = SIFRTrainer(
        config=cfg,
        transformer=bundle.transformer,
        lora=bundle.lora,
        sampler=bundle.sampler,
        reward_scorer=scorer,
        prompt_embeds=prompt_embeds,
        negative_embed=negative_embed,
        vae=bundle.vae,
        prompts=prompts,
    )
    history = trainer.train()
    print(f"[SIFR] Completed {len(history)} rounds. Final artifacts in {trainer.run_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Krea 2 SIFR RL trainer")
    parser.add_argument("--config", type=str, help="Path to SIFR YAML config file")
    parser.add_argument(
        "--verify-lora",
        type=str,
        default=None,
        help="Verify LoRA safetensors compatibility with Krea 2 SingleStreamDiT and exit",
    )
    args = parser.parse_args()

    if args.verify_lora:
        verify_lora_compatibility(args.verify_lora)
        return
    if not args.config:
        parser.error("Provide either --config <yaml> or --verify-lora <safetensors>")
    run_training(args.config)


if __name__ == "__main__":
    main()
