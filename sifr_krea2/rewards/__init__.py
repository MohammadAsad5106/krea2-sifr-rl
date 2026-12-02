"""Pluggable reward scorers for SIFR photorealism optimization."""

from .base import RewardOutput, RewardScorer
from .human import HumanRatingScorer
from .photorealism import (
    CLIPPhotorealismScorer,
    CLIPPromptAlignmentScorer,
    CompositePhotorealismScorer,
    NaturalImageStatsScorer,
    PickScoreScorer,
    build_photorealism_scorer,
)

__all__ = [
    "RewardOutput",
    "RewardScorer",
    "HumanRatingScorer",
    "PickScoreScorer",
    "CLIPPhotorealismScorer",
    "CLIPPromptAlignmentScorer",
    "NaturalImageStatsScorer",
    "CompositePhotorealismScorer",
    "build_photorealism_scorer",
]
