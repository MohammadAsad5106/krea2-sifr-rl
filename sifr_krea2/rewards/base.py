"""Base reward scorer protocol for SIFR."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from PIL import Image


@dataclass
class RewardOutput:
    """Per-sample reward scores and optional component breakdown for multi-reward SIFR."""

    scores: list[float]
    components: dict[str, list[float]] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)


class RewardScorer(ABC):
    """Abstract base class for SIFR reward models (automated or human-in-the-loop)."""

    @abstractmethod
    def score(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        round_dir: Path | None = None,
        manifest: dict | None = None,
    ) -> RewardOutput:
        """Score a batch of generated images paired with their prompts."""

    def offload(self) -> None:
        """Optionally move reward models to CPU between rounds to free GPU VRAM."""
        return None
