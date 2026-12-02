"""Standalone SIFR (Stable Signed Flow Reinforcement) training pipeline for Krea 2 LoRAs.

Implements Stable Signed Flow Reinforcement (Liao et al., arXiv:2611.09175)
with native Krea 2 SingleStreamDiT, Qwen3-VL text conditioning, Qwen-Image VAE,
and Kohya/ComfyUI-compatible LoRA checkpoints. Zero external training-framework
dependencies (no ai-toolkit).
"""

__version__ = "0.1.0"
