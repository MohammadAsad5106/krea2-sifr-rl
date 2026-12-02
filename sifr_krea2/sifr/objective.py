"""Mathematical core of SIFR: Stable Signed Flow Reinforcement (Liao et al., arXiv:2611.09175).

Equations implemented faithfully:
  - Eq. (1): Rectified Flow MSE objective (with Krea 2's t=1 noise -> t=0 clean convention,
             which is mathematically identical under t -> 1 - t and v -> -v).
  - Eq. (4): Group-normalized signed advantages A(X_1) = (r(X_1) - mu_r) / (sigma_r + eps).
  - Eq. (7)-(8): Constrained signed flow regression & Lagrangian with velocity drift
                 D(v_theta, v_ref) = ||v_theta(X_t, t) - v_ref(X_t, t)||^2, plus optional
                 second frozen-reference constraint D(v_theta, v_fix_ref).
  - Section 3.2 & Eq. (9): Drift budget calibration delta = kappa * L_RF(theta^(0)) and
                           log-space Lagrange multiplier feedback update:
                           log lambda^(k+1) = clip(log lambda^(k) + tau * clip(D_ema^(k)/delta - 1, -1, 1),
                                                   log lambda_min, log lambda_max).
  - Algorithm 1: Round-based EMA reference update theta_ref^(k+1) = beta * theta_ref^(k) + (1 - beta) * theta^(k+1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import Tensor


def compute_signed_advantages(
    rewards: Sequence[float] | Tensor,
    group_size: int,
    eps: float = 1e-6,
    clip: float | None = None,
) -> Tensor:
    """Compute per-prompt group-normalized signed advantages (SIFR Eq. 4).

    Args:
        rewards: 1D sequence/tensor of length (num_prompts * group_size), ordered by prompt group.
        group_size: Number of rollouts per prompt (G >= 2).
        eps: Numerical stability constant in denominator (sigma_r + eps).
        clip: Optional symmetric clipping bound [-clip, +clip] (None = unclipped, paper default).

    Returns:
        1D float32 tensor of signed advantages with zero mean per prompt group.
        When all rewards in a group are equal, advantages for that group are identically 0.
    """
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2 for signed advantages, got {group_size}")
    r = torch.as_tensor(rewards, dtype=torch.float32).flatten()
    if r.numel() == 0 or r.numel() % group_size != 0:
        raise ValueError(
            f"Reward count ({r.numel()}) must be a positive multiple of group_size ({group_size})"
        )
    if not torch.isfinite(r).all():
        raise FloatingPointError("Nonfinite rewards encountered in compute_signed_advantages")

    groups = r.reshape(-1, group_size)
    mean = groups.mean(dim=1, keepdim=True)
    # Population std (correction=0) matches GRPO / SIFR convention
    std = groups.std(dim=1, correction=0, keepdim=True)
    adv = (groups - mean) / (std + eps)
    if clip is not None:
        adv = adv.clamp(-abs(clip), abs(clip))
    return adv.flatten()


def compute_multi_reward_advantages(
    component_rewards: Mapping[str, Sequence[float] | Tensor],
    weights: Mapping[str, float],
    group_size: int,
    eps: float = 1e-6,
    normalize_per_component: bool = True,
    clip: float | None = None,
) -> Tensor:
    """Combine multiple reward signals into signed advantages.

    When ``normalize_per_component=True`` (recommended when rewards have different scales,
    e.g. PickScore ~22, Aesthetic ~6, CLIP ~0.3), each component is group-normalized first
    and combined via weighted sum, then optionally clipped.
    When ``normalize_per_component=False``, computes the weighted raw sum first and then
    applies Eq. (4) group normalization.
    """
    if not component_rewards:
        raise ValueError("component_rewards must be non-empty")
    total_weight = sum(abs(float(weights.get(k, 1.0))) for k in component_rewards)
    if total_weight <= 0:
        raise ValueError("Sum of reward weights must be positive")

    if normalize_per_component:
        combined: Tensor | None = None
        for name, values in component_rewards.items():
            w = float(weights.get(name, 1.0))
            if w == 0.0:
                continue
            comp_adv = compute_signed_advantages(values, group_size=group_size, eps=eps)
            combined = w * comp_adv if combined is None else combined + w * comp_adv
        assert combined is not None
        combined = combined / total_weight
        if clip is not None:
            combined = combined.clamp(-abs(clip), abs(clip))
        return combined

    raw_sum: Tensor | None = None
    for name, values in component_rewards.items():
        w = float(weights.get(name, 1.0))
        t = torch.as_tensor(values, dtype=torch.float32).flatten()
        raw_sum = w * t if raw_sum is None else raw_sum + w * t
    assert raw_sum is not None
    return compute_signed_advantages(raw_sum, group_size=group_size, eps=eps, clip=clip)


def sample_flow_batch(
    clean_latents: Tensor,
    generator: torch.Generator | None,
    device: torch.device,
    timestep_sampling: str = "uniform",
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    shift: float = 1.0,
    t_eps: float = 1e-4,
) -> tuple[Tensor, Tensor, Tensor]:
    """Construct noisy interpolants x_t and velocity targets for Krea 2 flow regression.

    Krea 2 convention:
      - t = 1 is pure Gaussian noise, t = 0 is clean latent.
      - x_t = (1 - t) * x_clean + t * noise
      - v_target = noise - x_clean

    Args:
        clean_latents: Tensor of shape (B, C, H, W) in normalized flow latent space.
        generator: Optional CPU torch.Generator for reproducible noise & timestep draws.
        device: Target compute device.
        timestep_sampling: 'uniform' (SIFR paper default), 'logit_normal', or 'shift'.
        logit_mean: Mean for logit-normal sampling.
        logit_std: Std for logit-normal sampling.
        shift: Flow time-shift factor (used when timestep_sampling == 'shift' or shift != 1.0).
        t_eps: Clamp margin away from exact 0 and 1.

    Returns:
        (noisy_latents, timesteps, velocity_target) all float32 on ``device``.
    """
    batch_size = clean_latents.shape[0]
    noise = torch.randn(clean_latents.shape, dtype=torch.float32, generator=generator).to(device)

    if timestep_sampling == "uniform":
        t = torch.rand(batch_size, dtype=torch.float32, generator=generator)
    elif timestep_sampling == "logit_normal":
        u = torch.randn(batch_size, dtype=torch.float32, generator=generator)
        t = torch.sigmoid(logit_mean + logit_std * u)
    elif timestep_sampling == "shift":
        u = torch.rand(batch_size, dtype=torch.float32, generator=generator)
        t = (shift * u) / (1.0 + (shift - 1.0) * u)
    else:
        raise ValueError(f"Unsupported timestep_sampling={timestep_sampling!r}")

    if shift != 1.0 and timestep_sampling != "shift":
        t = (shift * t) / (1.0 + (shift - 1.0) * t)

    t = t.clamp(t_eps, 1.0 - t_eps).to(device)
    clean = clean_latents.to(device=device, dtype=torch.float32)
    t_view = t.reshape(-1, 1, 1, 1)
    noisy = (1.0 - t_view) * clean + t_view * noise
    target = noise - clean
    return noisy, t, target


def velocity_mse(prediction: Tensor, target: Tensor) -> Tensor:
    """Per-sample mean squared velocity error ||v_pred - v_target||^2 averaged over non-batch dims."""
    return (prediction.float() - target.float()).square().flatten(1).mean(dim=1)


def sifr_lagrangian_loss(
    v_pred: Tensor,
    v_target: Tensor,
    v_ref: Tensor,
    advantages: Tensor,
    lam: float,
    v_fix_ref: Tensor | None = None,
    lam_fix: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute the SIFR Lagrangian objective (Eq. 8).

    L(theta, lambda) = E[ A(X_1) * ||v_theta - v_target||^2
                        + lambda * ||v_theta - v_ref||^2
                        + lambda_fix * ||v_theta - v_fix_ref||^2 ]

    Note: v_ref and v_fix_ref MUST be detached (stop-gradient).

    Returns:
        (total_loss, signed_loss, ema_drift, fix_drift)
    """
    adv = advantages.to(device=v_pred.device, dtype=torch.float32)
    rf_err = velocity_mse(v_pred, v_target)
    signed_loss = (adv * rf_err).mean()
    ema_drift = velocity_mse(v_pred, v_ref.detach()).mean()
    total_loss = signed_loss + float(lam) * ema_drift

    if v_fix_ref is not None and lam_fix > 0.0:
        fix_drift = velocity_mse(v_pred, v_fix_ref.detach()).mean()
        total_loss = total_loss + float(lam_fix) * fix_drift
    else:
        fix_drift = torch.zeros((), device=v_pred.device, dtype=torch.float32)

    return total_loss, signed_loss, ema_drift, fix_drift


@dataclass
class LagrangeDriftController:
    """Adaptive log-space Lagrange multiplier controller for SIFR (Section 3.2, Eq. 9).

    Maintains:
      - Fixed drift budget delta = kappa * baseline_rf_loss (calibrated at round 0)
      - Exponential moving average of measured round drift D_ema
      - Positive multiplier lambda in [lambda_min, lambda_max] updated via:
          log lambda^(k+1) = clip(log lambda^(k) + tau * clip(D_ema^(k)/delta - 1, -1, 1),
                                  log lambda_min, log lambda_max)
    """

    budget_ratio: float = 0.01  # kappa
    lambda_init: float = 0.01
    lambda_min: float = 1e-3
    lambda_max: float = 10.0
    lambda_rate: float = 0.1  # tau
    drift_ema_decay: float = 0.9
    budget: float | None = None
    drift_ema: float | None = None
    multiplier: float | None = None

    def __post_init__(self) -> None:
        if self.multiplier is None:
            self.multiplier = float(self.lambda_init)
        if not (self.lambda_min <= self.multiplier <= self.lambda_max):
            raise ValueError(
                f"lambda_init ({self.multiplier}) must lie within [{self.lambda_min}, {self.lambda_max}]"
            )
        if not (0.0 <= self.drift_ema_decay < 1.0):
            raise ValueError(f"drift_ema_decay must be in [0, 1), got {self.drift_ema_decay}")
        if self.budget_ratio <= 0.0 or self.lambda_rate <= 0.0:
            raise ValueError("budget_ratio and lambda_rate must be positive")

    def calibrate_budget(self, baseline_rf_loss: float) -> float:
        """Initialize the fixed drift budget delta = kappa * baseline_rf_loss on round 0."""
        if not math.isfinite(baseline_rf_loss) or baseline_rf_loss < 0.0:
            raise FloatingPointError(f"Invalid baseline_rf_loss: {baseline_rf_loss}")
        if self.budget is None:
            self.budget = max(self.budget_ratio * float(baseline_rf_loss), 1e-12)
        return self.budget

    def step(self, measured_drift: float) -> dict[str, float]:
        """Update D_ema and multiplier lambda using SIFR Eq. (9)."""
        if self.budget is None:
            raise RuntimeError("Budget not calibrated; call calibrate_budget() first")
        if not math.isfinite(measured_drift) or measured_drift < 0.0:
            raise FloatingPointError(f"Nonfinite or negative measured_drift: {measured_drift}")

        if self.drift_ema is None:
            self.drift_ema = float(measured_drift)
        else:
            self.drift_ema = (
                self.drift_ema_decay * self.drift_ema
                + (1.0 - self.drift_ema_decay) * float(measured_drift)
            )

        ratio = self.drift_ema / self.budget
        clipped_err = max(-1.0, min(1.0, ratio - 1.0))
        log_lam = math.log(float(self.multiplier)) + self.lambda_rate * clipped_err
        log_lam = max(math.log(self.lambda_min), min(math.log(self.lambda_max), log_lam))
        self.multiplier = math.exp(log_lam)

        return {
            "drift": float(measured_drift),
            "drift_ema": float(self.drift_ema),
            "budget": float(self.budget),
            "drift_to_budget": float(ratio),
            "lambda": float(self.multiplier),
        }

    def state_dict(self) -> dict[str, float | None]:
        return {
            "budget_ratio": self.budget_ratio,
            "lambda_init": self.lambda_init,
            "lambda_min": self.lambda_min,
            "lambda_max": self.lambda_max,
            "lambda_rate": self.lambda_rate,
            "drift_ema_decay": self.drift_ema_decay,
            "budget": self.budget,
            "drift_ema": self.drift_ema,
            "multiplier": self.multiplier,
        }

    def load_state_dict(self, state: Mapping[str, float | None]) -> None:
        self.budget = state["budget"]
        self.drift_ema = state["drift_ema"]
        self.multiplier = float(state["multiplier"])


@torch.no_grad()
def update_ema_weights(
    reference_weights: dict[str, Tensor],
    live_weights: Mapping[str, Tensor],
    decay: float = 0.5,
) -> None:
    """In-place round-based EMA reference update (Algorithm 1):
    theta_ref^(k+1) <- beta * theta_ref^(k) + (1 - beta) * theta^(k+1).
    """
    if not (0.0 <= decay < 1.0):
        raise ValueError(f"EMA decay beta must be in [0, 1), got {decay}")
    alpha = 1.0 - decay
    for name, ref_tensor in reference_weights.items():
        live_tensor = live_weights[name].detach().to(device=ref_tensor.device, dtype=ref_tensor.dtype)
        ref_tensor.lerp_(live_tensor, alpha)
