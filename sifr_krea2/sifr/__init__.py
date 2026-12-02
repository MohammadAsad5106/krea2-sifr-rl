"""Core SIFR (Stable Signed Flow Reinforcement) algorithm and trainer."""

from .config import SIFRRunConfig, load_config
from .objective import (
    LagrangeDriftController,
    compute_multi_reward_advantages,
    compute_signed_advantages,
    sample_flow_batch,
    sifr_lagrangian_loss,
    update_ema_weights,
    velocity_mse,
)
from .trainer import SIFRTrainer

__all__ = [
    "SIFRRunConfig",
    "load_config",
    "LagrangeDriftController",
    "compute_signed_advantages",
    "compute_multi_reward_advantages",
    "sample_flow_batch",
    "velocity_mse",
    "sifr_lagrangian_loss",
    "update_ema_weights",
    "SIFRTrainer",
]
