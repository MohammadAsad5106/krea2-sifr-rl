"""Standalone SIFR Trainer implementing Algorithm 1 of Liao et al. (arXiv:2611.09175).

Algorithm 1 (SIFR with an EMA step constraint, plus optional frozen-ref anchor):
  Require: Reward model r; trainable Krea 2 LoRA velocity field v_{theta^(0)}.
  Initialize theta_ref^(0) <- theta^(0), optional theta_fix <- theta^(0),
  budget delta (calibrated on round 0), and lambda^(0) > 0.
  For round k = 0, 1, 2, ...:
    1. Roll out clean latents X_1 <- ODESolve(v_ref^(k)) [or v_live if policy='live'].
    2. Evaluate rewards r(X_1) and compute group-normalized signed advantages A(X_1).
    3. Measure baseline RF loss (round 0 -> calibrate delta = kappa * L_RF) and cache
       v_ref^(k)(X_t, t) on a deterministic held-out noise/timestep probe.
    4. Run S optimizer steps minimizing Eq. (8):
         L^(k)(theta, lambda^(k)) = E[ A(X_1) * ||v_theta - v_target||^2
                                     + lambda^(k) * ||v_theta - v_ref^(k)||^2
                                     + (optional) lambda_fix^(k) * ||v_theta - v_fix||^2 ]
    5. Measure velocity drift D^(k) = E[ ||v_{theta^(k+1)} - v_ref^(k)||^2 ] on the
       same held-out noise/timestep probe; update D_ema^(k) and lambda^(k+1) via Eq. (9).
    6. Update EMA reference: theta_ref^(k+1) <- beta * theta_ref^(k) + (1 - beta) * theta^(k+1).
    7. Atomically save resume checkpoint + ComfyUI-compatible LoRA .safetensors + metrics.
"""

from __future__ import annotations

import gc
import json
import math
import uuid
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, Iterator, Sequence

import torch
from PIL import Image
from torch import Tensor

from ..models.lora import Krea2LoRAAdapter, file_sha256
from ..models.mmdit import SingleStreamDiT
from ..models.sampler import Krea2Sampler, pad_text_features, predict_velocity
from ..rewards.base import RewardOutput, RewardScorer
from ..rollout.comfyui import ComfyUIRolloutAdapter, load_comfyui_round
from .config import SIFRRunConfig
from .objective import (
    LagrangeDriftController,
    compute_multi_reward_advantages,
    compute_signed_advantages,
    sample_flow_batch,
    sifr_lagrangian_loss,
    update_ema_weights,
    velocity_mse,
)


def _atomic_write(path: Path, writer: Callable) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            writer(tmp)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: dict) -> None:
    raw = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write(path, lambda f: f.write(raw))


def _resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {name!r}; expected one of {list(mapping)}")
    return mapping[key]


def _build_optimizer(
    params: Sequence[torch.nn.Parameter], name: str, lr: float, weight_decay: float
) -> torch.optim.Optimizer:
    key = name.lower()
    if key == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if key == "adamw8bit":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
        except ImportError:
            print(
                "[SIFR] bitsandbytes not installed; falling back to torch.optim.AdamW",
                flush=True,
            )
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer {name!r}; expected 'adamw' or 'adamw8bit'")


def _flush_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class SIFRTrainer:
    """Self-contained SIFR RL trainer for Krea 2 LoRAs (zero ai-toolkit dependencies)."""

    def __init__(
        self,
        config: SIFRRunConfig,
        transformer: SingleStreamDiT,
        lora: Krea2LoRAAdapter,
        sampler: Krea2Sampler,
        reward_scorer: RewardScorer,
        prompt_embeds: Sequence[Tensor],
        negative_embed: Tensor | None = None,
        vae=None,
        prompts: Sequence[str] | None = None,
    ):
        config.validate()
        self.config = config
        self.transformer = transformer
        self.lora = lora
        self.sampler = sampler
        self.reward_scorer = reward_scorer
        self.vae = vae

        self.device = torch.device(config.device)
        self.model_dtype = _resolve_dtype(config.model.dtype)
        self.save_dtype = _resolve_dtype(config.save_dtype)

        if prompts is not None:
            self.prompts = list(prompts)
        elif config.trigger_word:
            trig = config.trigger_word.strip()
            self.prompts = [
                p if trig in p else f"{trig}, {p}" for p in config.prompts
            ]
        else:
            self.prompts = list(config.prompts)

        self.prompt_embeds = [e.detach().cpu() for e in prompt_embeds]
        if len(self.prompt_embeds) != len(self.prompts):
            raise ValueError(
                f"Expected {len(self.prompts)} prompt_embeds, got {len(self.prompt_embeds)}"
            )
        self.negative_embed = negative_embed.detach().cpu() if negative_embed is not None else None

        self.run_dir = Path(config.output_dir) / config.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.run_dir / "sifr_checkpoint.pt"
        self.metrics_path = self.run_dir / "metrics.jsonl"

        self.optimizer = _build_optimizer(
            self.lora.parameters(),
            name=config.sifr.optimizer,
            lr=config.sifr.learning_rate,
            weight_decay=config.sifr.weight_decay,
        )

        # Initialize EMA reference theta_ref^(0) <- theta^(0) and optional frozen anchor
        self.ema_reference: dict[str, Tensor] = self.lora.snapshot()
        self.frozen_reference: dict[str, Tensor] | None = (
            self.lora.snapshot() if config.sifr.frozen_ref_enabled else None
        )

        self.ema_controller = LagrangeDriftController(
            budget_ratio=config.sifr.budget_ratio,
            lambda_init=config.sifr.lambda_init,
            lambda_min=config.sifr.lambda_min,
            lambda_max=config.sifr.lambda_max,
            lambda_rate=config.sifr.lambda_rate,
            drift_ema_decay=config.sifr.drift_ema_decay,
        )
        self.frozen_controller: LagrangeDriftController | None = (
            LagrangeDriftController(
                budget_ratio=config.sifr.frozen_budget_ratio,
                lambda_init=config.sifr.frozen_lambda_init,
                lambda_min=config.sifr.frozen_lambda_min,
                lambda_max=config.sifr.frozen_lambda_max,
                lambda_rate=config.sifr.frozen_lambda_rate,
                drift_ema_decay=config.sifr.drift_ema_decay,
            )
            if config.sifr.frozen_ref_enabled
            else None
        )

        self.completed_rounds: int = 0
        self.global_step: int = 0
        self.run_id: str = uuid.uuid4().hex
        self.history: list[dict] = []

        self._maybe_resume()

    def _maybe_resume(self) -> None:
        if not self.checkpoint_path.is_file():
            return
        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if state.get("experimental_int8", False) != self.config.model.experimental_int8:
            raise ValueError("Checkpoint INT8 mode differs from model.experimental_int8. Use a new run_name.")
        self.lora.load_snapshot(state["live"])
        self.ema_reference = state["ema_reference"]
        if self.frozen_reference is not None and state.get("frozen_reference") is not None:
            self.frozen_reference = state["frozen_reference"]
        self.optimizer.load_state_dict(state["optimizer"])
        self.ema_controller.load_state_dict(state["ema_controller"])
        if self.frozen_controller is not None and state.get("frozen_controller") is not None:
            self.frozen_controller.load_state_dict(state["frozen_controller"])
        self.completed_rounds = int(state["completed_rounds"])
        self.global_step = int(state["global_step"])
        self.run_id = str(state["run_id"])
        print(
            f"[SIFR] Resumed run {self.config.run_name!r} at round {self.completed_rounds} "
            f"(global_step={self.global_step}, lambda={self.ema_controller.multiplier:.4g})",
            flush=True,
        )

    def _save_checkpoint(self, round_idx: int) -> Path:
        state = {
            "run_id": self.run_id,
            "completed_rounds": self.completed_rounds,
            "global_step": self.global_step,
            "experimental_int8": self.config.model.experimental_int8,
            "live": self.lora.snapshot(),
            "ema_reference": self.ema_reference,
            "frozen_reference": self.frozen_reference,
            "optimizer": self.optimizer.state_dict(),
            "ema_controller": self.ema_controller.state_dict(),
            "frozen_controller": (
                self.frozen_controller.state_dict() if self.frozen_controller is not None else None
            ),
        }
        _atomic_write(self.checkpoint_path, lambda f: torch.save(state, f))
        return self.checkpoint_path

    def export_lora(
        self,
        tag: str,
        use_ema: bool = False,
        extra_metadata: dict[str, str] | None = None,
    ) -> Path:
        """Export current live (or EMA) LoRA weights in ComfyUI/Kohya safetensors format."""
        out_path = self.run_dir / "loras" / f"{self.config.run_name}_{tag}.safetensors"
        weights = self.ema_reference if use_ema else None
        meta = {
            "sifr.run_name": self.config.run_name,
            "sifr.round": str(self.completed_rounds),
            "sifr.step": str(self.global_step),
            "sifr.experimental_int8": str(self.config.model.experimental_int8).lower(),
            "sifr.policy": "ema" if use_ema else "live",
        }
        if extra_metadata:
            meta.update(extra_metadata)
        return self.lora.save_safetensors(
            out_path, dtype=self.save_dtype, weights=weights, extra_metadata=meta
        )

    def _round_generator(self, round_idx: int, salt: int) -> torch.Generator:
        seed = (self.config.seed + round_idx * 1_000_003 + salt) % (2**63)
        return torch.Generator(device="cpu").manual_seed(seed)

    def _autocast_ctx(self):
        if self.device.type == "cuda" and self.model_dtype in (torch.bfloat16, torch.float16):
            return torch.amp.autocast(device_type="cuda", dtype=self.model_dtype)
        return nullcontext()

    def _predict_batch(
        self,
        noisy: Tensor,
        t: Tensor,
        prompt_indices: Sequence[int],
    ) -> Tensor:
        embeds = [self.prompt_embeds[idx] for idx in prompt_indices]
        cond_feats, cond_mask = pad_text_features(embeds, self.device, self.model_dtype)
        with self._autocast_ctx():
            return predict_velocity(
                self.transformer,
                noisy.to(device=self.device, dtype=self.model_dtype),
                t.to(device=self.device, dtype=self.model_dtype),
                cond_feats,
                cond_mask,
            )

    @torch.no_grad()
    def _rollout_native(
        self, round_idx: int, round_dir: Path, round_id: str
    ) -> tuple[list[Image.Image], Tensor, dict]:
        rcfg = self.config.rollout
        total = len(self.prompts) * rcfg.samples_per_prompt
        manifest = {
            "round_id": round_id,
            "run_id": self.run_id,
            "round": round_idx,
            "step": self.global_step,
            "policy": rcfg.policy,
            "samples": [],
        }
        all_images: list[Image.Image] = []
        all_latents: list[Tensor] = []

        policy_ctx = (
            self.lora.use_weights(self.ema_reference)
            if rcfg.policy == "ema"
            else nullcontext()
        )
        with policy_ctx:
            for group_idx, prompt in enumerate(self.prompts):
                for offset in range(0, rcfg.samples_per_prompt, rcfg.batch_size):
                    count = min(rcfg.batch_size, rcfg.samples_per_prompt - offset)
                    start_idx = group_idx * rcfg.samples_per_prompt + offset
                    seeds = [
                        (self.config.seed + round_idx * total * 17 + start_idx + j) % (2**63)
                        for j in range(count)
                    ]
                    cond = [self.prompt_embeds[group_idx]] * count
                    uncond = (
                        [self.negative_embed] * count
                        if (self.negative_embed is not None and rcfg.guidance_scale > 1.0)
                        else None
                    )
                    if self.vae is not None:
                        imgs, lats = self.sampler.sample(
                            cond_embeds=cond,
                            uncond_embeds=uncond,
                            height=rcfg.height,
                            width=rcfg.width,
                            num_inference_steps=rcfg.steps,
                            guidance_scale=rcfg.guidance_scale,
                            seeds=seeds,
                            tiled_vae=rcfg.tiled_vae,
                        )
                    else:
                        lats = self.sampler.sample_latents(
                            cond_embeds=cond,
                            uncond_embeds=uncond,
                            height=rcfg.height,
                            width=rcfg.width,
                            num_inference_steps=rcfg.steps,
                            guidance_scale=rcfg.guidance_scale,
                            seeds=seeds,
                        )
                        imgs = [
                            Image.new("RGB", (rcfg.width, rcfg.height))
                            for _ in range(count)
                        ]

                    all_latents.append(lats.detach().cpu())
                    for j, (im, s) in enumerate(zip(imgs, seeds, strict=True)):
                        sample_id = f"sample-{start_idx + j:04d}"
                        im.save(round_dir / f"{sample_id}.png")
                        all_images.append(im)
                        manifest["samples"].append(
                            {
                                "id": sample_id,
                                "group": group_idx,
                                "prompt": prompt,
                                "seed": str(s),
                            }
                        )

        latents_tensor = torch.cat(all_latents, dim=0)
        _atomic_write(round_dir / "rollouts.pt", lambda f: torch.save(latents_tensor, f))
        _atomic_write_json(round_dir / "manifest.json", manifest)
        return all_images, latents_tensor, manifest

    def _rollout_round(
        self, round_idx: int, round_dir: Path
    ) -> tuple[list[Image.Image], Tensor, dict]:
        round_dir.mkdir(parents=True, exist_ok=True)
        round_id = uuid.uuid4().hex
        rcfg = self.config.rollout

        if rcfg.backend == "native":
            return self._rollout_native(round_idx, round_dir, round_id)

        if rcfg.backend == "comfyui":
            if self.vae is None:
                raise RuntimeError("ComfyUI rollout backend requires a Krea2VAE for latent conversion")
            if rcfg.comfyui_external_round_dir and round_idx == 0:
                seed_sha = (
                    file_sha256(self.config.model.pretrained_lora_path)
                    if self.config.model.pretrained_lora_path
                    else None
                )
                return load_comfyui_round(
                    source_dir=rcfg.comfyui_external_round_dir,
                    vae=self.vae,
                    expected_prompts=self.prompts,
                    samples_per_prompt=rcfg.samples_per_prompt,
                    width=rcfg.width,
                    height=rcfg.height,
                    expected_adapter_sha256=seed_sha,
                    verify_decode=rcfg.comfyui_verify_decode,
                )
            if not rcfg.comfyui_workflow_path or not rcfg.comfyui_lora_dir:
                raise ValueError(
                    "Live ComfyUI rollouts require rollout.comfyui_workflow_path and rollout.comfyui_lora_dir"
                )
            export_path = self.export_lora(
                tag=f"rollout_r{round_idx:04d}", use_ema=(rcfg.policy == "ema")
            )
            adapter = ComfyUIRolloutAdapter(
                server_url=rcfg.comfyui_url,
                workflow_path=rcfg.comfyui_workflow_path,
                comfy_lora_dir=rcfg.comfyui_lora_dir,
                vae=self.vae,
                verify_decode=rcfg.comfyui_verify_decode,
            )
            return adapter.rollout_round(
                lora_export_path=export_path,
                prompts=self.prompts,
                samples_per_prompt=rcfg.samples_per_prompt,
                base_seed=self.config.seed,
                round_dir=round_dir,
                round_id=round_id,
                step=self.global_step,
                width=rcfg.width,
                height=rcfg.height,
            )

        raise ValueError(f"Unsupported rollout backend: {rcfg.backend!r}")

    def _probe_batches(
        self, rollout_latents: Tensor, round_idx: int
    ) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
        """Replay identical noise and timesteps for each policy in the round."""
        gen = self._round_generator(round_idx, salt=2**40)
        scfg = self.config.sifr
        group_size = self.config.rollout.samples_per_prompt

        for chunk in torch.arange(len(rollout_latents)).split(scfg.batch_size):
            noisy, t, target = sample_flow_batch(
                rollout_latents[chunk],
                generator=gen,
                device=self.device,
                timestep_sampling=scfg.timestep_sampling,
                logit_mean=scfg.logit_mean,
                logit_std=scfg.logit_std,
                shift=scfg.flow_shift,
            )
            prompt_idxs = [int(i) // group_size for i in chunk.tolist()]
            pred = self._predict_batch(noisy, t, prompt_idxs).detach().cpu()
            yield chunk, pred, target

    @staticmethod
    def _mean_error(errors: list[Tensor]) -> float:
        value = torch.cat(errors).mean().item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite velocity MSE during SIFR drift/budget measurement")
        return value

    @torch.no_grad()
    def _reference_probe(self, rollout_latents: Tensor, round_idx: int) -> tuple[Tensor, float]:
        predictions, errors = [], []
        for _, pred, target in self._probe_batches(rollout_latents, round_idx):
            predictions.append(pred)
            errors.append(velocity_mse(pred, target.cpu()))
        return torch.cat(predictions), self._mean_error(errors)

    @torch.no_grad()
    def _measure_drifts(
        self, rollout_latents: Tensor, round_idx: int, ema: Tensor, frozen: Tensor | None
    ) -> tuple[float, float | None]:
        """Compare both references against a single pass of live predictions."""
        ema_errors, frozen_errors = [], []
        for chunk, pred, _ in self._probe_batches(rollout_latents, round_idx):
            ema_errors.append(velocity_mse(pred, ema[chunk]))
            if frozen is not None:
                frozen_errors.append(velocity_mse(pred, frozen[chunk]))
        frozen_drift = self._mean_error(frozen_errors) if frozen is not None else None
        return self._mean_error(ema_errors), frozen_drift

    def _training_batches(self, num_samples: int, round_idx: int) -> Iterator[Tensor]:
        """Shuffle once per cycle, retaining the short final batch."""
        cycle = 0
        while True:
            perm = torch.randperm(num_samples, generator=self._round_generator(round_idx, salt=cycle))
            yield from perm.split(self.config.sifr.batch_size)
            cycle += 1

    def _compute_advantages(self, reward_out: RewardOutput) -> Tensor:
        scfg = self.config.sifr
        rcfg = self.config.reward
        group_size = self.config.rollout.samples_per_prompt
        if len(reward_out.components) > 1 and rcfg.normalize_per_component:
            return compute_multi_reward_advantages(
                component_rewards=reward_out.components,
                weights=reward_out.weights,
                group_size=group_size,
                eps=scfg.advantage_eps,
                normalize_per_component=True,
                clip=scfg.advantage_clip,
            )
        return compute_signed_advantages(
            rewards=reward_out.scores,
            group_size=group_size,
            eps=scfg.advantage_eps,
            clip=scfg.advantage_clip,
        )

    def run_round(self, round_idx: int) -> dict:
        """Execute one full SIFR round (Algorithm 1) and return round diagnostics."""
        scfg = self.config.sifr
        group_size = self.config.rollout.samples_per_prompt
        round_dir = self.run_dir / f"round-{round_idx:06d}"

        self.transformer.eval()
        self.lora.set_multiplier(1.0)

        # 1. Roll out clean latents X_1 and decoded images
        images, rollout_latents, manifest = self._rollout_round(round_idx, round_dir)
        sample_prompts = [s["prompt"] for s in manifest["samples"]]

        # 2. Score rollouts & compute group-normalized signed advantages A(X_1)
        reward_out = self.reward_scorer.score(
            images, sample_prompts, round_dir=round_dir, manifest=manifest
        )
        self.reward_scorer.offload()
        _flush_cuda()

        advantages = self._compute_advantages(reward_out)
        mean_reward = float(sum(reward_out.scores) / len(reward_out.scores))
        _atomic_write_json(
            round_dir / "rewards.json",
            {
                "round_id": manifest["round_id"],
                "mean_reward": mean_reward,
                "scores": reward_out.scores,
                "components": reward_out.components,
                "advantages": [float(a) for a in advantages.tolist()],
            },
        )

        # 3. Probe reference predictions v_ref^(k) (and calibrate round-0 budget delta)
        with self.lora.use_weights(self.ema_reference):
            ema_ref_preds, baseline_rf_loss = self._reference_probe(rollout_latents, round_idx)
        if self.ema_controller.budget is None:
            self.ema_controller.calibrate_budget(baseline_rf_loss)

        frozen_ref_preds: Tensor | None = None
        if self.frozen_reference is not None and self.frozen_controller is not None:
            # At initialization both references are snapshots of the same LoRA.
            if round_idx == 0:
                frozen_ref_preds, frozen_baseline_loss = ema_ref_preds, baseline_rf_loss
            else:
                with self.lora.use_weights(self.frozen_reference):
                    frozen_ref_preds, frozen_baseline_loss = self._reference_probe(
                        rollout_latents, round_idx
                    )
            if self.frozen_controller.budget is None:
                self.frozen_controller.calibrate_budget(frozen_baseline_loss)

        # 4. Run S optimizer steps on SIFR Lagrangian Eq. (8)
        batches = self._training_batches(len(rollout_latents), round_idx)
        grad_accum = scfg.gradient_accumulation

        step_losses: list[float] = []
        step_signed: list[float] = []
        step_drifts: list[float] = []
        step_fix_drifts: list[float] = []

        lam_ema = float(self.ema_controller.multiplier)
        lam_fix = float(self.frozen_controller.multiplier) if self.frozen_controller else 0.0

        for step_offset in range(scfg.steps_per_round):
            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_signed = 0.0
            accum_drift = 0.0
            accum_fix = 0.0

            step_batches = [next(batches) for _ in range(grad_accum)]
            step_samples = sum(len(batch) for batch in step_batches)
            for micro, indices in enumerate(step_batches):
                micro_idx = step_offset * grad_accum + micro
                weight = len(indices) / step_samples

                noisy, t, target = sample_flow_batch(
                    rollout_latents[indices],
                    generator=self._round_generator(round_idx, salt=2**32 + micro_idx),
                    device=self.device,
                    timestep_sampling=scfg.timestep_sampling,
                    logit_mean=scfg.logit_mean,
                    logit_std=scfg.logit_std,
                    shift=scfg.flow_shift,
                )
                prompt_idxs = [int(i) // group_size for i in indices.tolist()]

                # Detached reference velocity predictions
                with self.lora.use_weights(self.ema_reference), torch.no_grad():
                    v_ref = self._predict_batch(noisy, t, prompt_idxs)

                v_fix_ref = None
                if self.frozen_reference is not None and lam_fix > 0.0:
                    if round_idx == 0:
                        v_fix_ref = v_ref
                    else:
                        with self.lora.use_weights(self.frozen_reference), torch.no_grad():
                            v_fix_ref = self._predict_batch(noisy, t, prompt_idxs)

                # Live velocity prediction (with grad through LoRA parameters)
                v_pred = self._predict_batch(noisy, t, prompt_idxs)
                loss, signed_l, drift_l, fix_l = sifr_lagrangian_loss(
                    v_pred=v_pred,
                    v_target=target,
                    v_ref=v_ref,
                    advantages=advantages[indices],
                    lam=lam_ema,
                    v_fix_ref=v_fix_ref,
                    lam_fix=lam_fix,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Nonfinite SIFR loss at round={round_idx}, step={self.global_step}"
                    )
                (loss * weight).backward()
                accum_loss += float(loss.item()) * weight
                accum_signed += float(signed_l.item()) * weight
                accum_drift += float(drift_l.item()) * weight
                accum_fix += float(fix_l.item()) * weight

            if scfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.lora.parameters(), scfg.max_grad_norm)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.global_step += 1

            step_losses.append(accum_loss)
            step_signed.append(accum_signed)
            step_drifts.append(accum_drift)
            step_fix_drifts.append(accum_fix)

        # 5. Measure post-update drift D^(k) and update Lagrange multiplier(s) via Eq. (9)
        measured_drift, measured_fix_drift = self._measure_drifts(
            rollout_latents, round_idx, ema_ref_preds, frozen_ref_preds
        )
        ema_ctrl_stats = self.ema_controller.step(measured_drift)

        fix_ctrl_stats: dict[str, float] | None = None
        if self.frozen_controller is not None and measured_fix_drift is not None:
            fix_ctrl_stats = self.frozen_controller.step(measured_fix_drift)

        # 6. Update EMA reference: theta_ref^(k+1) <- beta * theta_ref^(k) + (1 - beta) * theta^(k+1)
        update_ema_weights(
            self.ema_reference, self.lora.named_parameters(), decay=scfg.reference_decay
        )
        self.completed_rounds = round_idx + 1

        # 7. Persist checkpoint, LoRA export, and metrics
        self._save_checkpoint(round_idx)
        exported_path: str | None = None
        if (
            self.completed_rounds % self.config.save_every_rounds == 0
            or self.completed_rounds == scfg.num_rounds
        ):
            p = self.export_lora(
                tag=f"round{self.completed_rounds:04d}_step{self.global_step:06d}",
                use_ema=False,
                extra_metadata={
                    "sifr.mean_reward": f"{mean_reward:.6f}",
                    "sifr.drift": f"{measured_drift:.6g}",
                    "sifr.lambda": f"{ema_ctrl_stats['lambda']:.6g}",
                },
            )
            exported_path = str(p)

        record = {
            "round": round_idx,
            "completed_rounds": self.completed_rounds,
            "global_step": self.global_step,
            "mean_reward": mean_reward,
            "reward_components": {
                k: float(sum(v) / len(v)) for k, v in reward_out.components.items()
            },
            "mean_loss": float(sum(step_losses) / len(step_losses)),
            "mean_signed_loss": float(sum(step_signed) / len(step_signed)),
            "mean_step_drift": float(sum(step_drifts) / len(step_drifts)),
            "ema_drift": ema_ctrl_stats["drift"],
            "ema_drift_ema": ema_ctrl_stats["drift_ema"],
            "ema_budget": ema_ctrl_stats["budget"],
            "ema_lambda_used": lam_ema,
            "ema_lambda_next": ema_ctrl_stats["lambda"],
            "mean_step_frozen_drift": (
                sum(step_fix_drifts) / len(step_fix_drifts) if fix_ctrl_stats else None
            ),
            "frozen_drift": fix_ctrl_stats["drift"] if fix_ctrl_stats else None,
            "frozen_lambda_next": fix_ctrl_stats["lambda"] if fix_ctrl_stats else None,
            "exported_lora": exported_path,
        }
        self.history.append(record)
        with self.metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(record) + "\n")

        print(
            f"[SIFR Round {round_idx + 1}/{scfg.num_rounds} | step {self.global_step}] "
            f"reward={mean_reward:.4f} loss={record['mean_loss']:.4f} "
            f"drift={ema_ctrl_stats['drift']:.4g}/{ema_ctrl_stats['budget']:.4g} "
            f"lambda={lam_ema:.4g}->{ema_ctrl_stats['lambda']:.4g}",
            flush=True,
        )
        return record

    def train(self) -> list[dict]:
        """Run all remaining SIFR rounds up to config.sifr.num_rounds."""
        for round_idx in range(self.completed_rounds, self.config.sifr.num_rounds):
            self.run_round(round_idx)
        return self.history
