# Standalone SIFR for Krea 2 LoRA Photorealism

Self-contained implementation of **SIFR: Stable Signed Flow Reinforcement** ([Liao et al., arXiv:2611.09175](https://arxiv.org/abs/2611.09175)) for optimizing Krea 2 LoRAs (`name-of-lora-000008.safetensors`) for photorealism, with **zero dependency on `ai-toolkit`**.

## Architecture

```
sifr_krea2/
  models/
    mmdit.py         # Standalone Krea 2 SingleStreamDiT (28 blocks, 6144 dim, 48Q/12KV GQA, 3D RoPE)
    lora.py          # Native LoRA injection, exact 264-module Kohya/ComfyUI safetensors loader & exporter
    text_encoder.py  # Qwen3-VL-4B-Instruct 12-layer stacked conditioning (vision tower dropped for T2I)
    vae.py           # Qwen-Image 16-channel f8 VAE + ComfyUI SaveLatent <-> flow-space conversion
    sampler.py       # Deterministic Krea 2 Euler flow-matching ODE sampler (t: 1 -> 0, v = noise - clean)
    bundle.py        # End-to-end Krea2ModelBundle loader
  sifr/
    objective.py     # Faithful SIFR Eq. (1), (4), (7)-(9), LagrangeDriftController, EMA reference update
    config.py        # Validated dataclass config & YAML loader
    trainer.py       # Algorithm 1 SIFRTrainer with atomic checkpointing, resume, and ComfyUI LoRA export
  rewards/
    base.py          # RewardScorer interface
    photorealism.py  # Multi-reward ensemble (PickScore + CLIP Photorealism + CLIP Prompt + Naturalness)
    human.py         # Standalone human-in-the-loop scores.json backend
  rollout/
    comfyui.py       # ComfyUI server & pre-rendered round importer with SHA-256 + VAE decode verification
configs/
  krea2_photorealism_sifr.yaml
train_sifr.py        # CLI entry point (--config / --verify-lora)
modal_sifr_krea2.py  # Standalone Modal A100-80GB runner (no ai-toolkit)
tests/
  test_sifr_krea2.py # Unit & integration test suite
```

## Mathematical Fidelity to SIFR (arXiv:2611.09175)

1. **Group-normalized signed advantages (Eq. 4):**
   $$A(X_1) = \frac{r(X_1) - \mu_r}{\sigma_r + \epsilon}$$
   computed per prompt group (with per-component normalization for multi-reward photorealism training).
2. **Constrained signed flow Lagrangian (Eq. 7–8):**
   $$\mathcal{L}^{(k)}(\theta, \lambda^{(k)}) = \mathbb{E}_{\theta_{\text{ref}}^{(k)}}\Big[A(X_1)\|v_\theta(X_t, t) - (\epsilon - X_1)\|^2 + \lambda^{(k)}\|v_\theta(X_t, t) - v_{\text{ref}}^{(k)}(X_t, t)\|^2\Big]$$
   plus an optional second frozen-reference constraint $\lambda_{\text{fix}}^{(k)}\|v_\theta - v_{\text{ref}}^{\text{fix}}\|^2$ anchoring to the seed LoRA (`name-of-lora-000008.safetensors`) to preserve subject identity and diversity over long runs.
3. **Budget calibration & log-space multiplier feedback (Section 3.2, Eq. 9):**
   $$\delta = \kappa\,\mathbb{E}_{\theta^{(0)}}\big[\|v_{\theta^{(0)}}(X_t, t) - (\epsilon - X_1)\|^2\big]$$
   $$\log\lambda^{(k+1)} = \operatorname{clip}\!\left(\log\lambda^{(k)} + \tau\operatorname{clip}\!\left(\frac{D_{\text{ema}}^{(k)}}{\delta} - 1, -1, 1\right), \log\lambda_{\min}, \log\lambda_{\max}\right)$$
4. **Round-based EMA reference update (Algorithm 1):**
   $$\theta_{\text{ref}}^{(k+1)} \leftarrow \beta\,\theta_{\text{ref}}^{(k)} + (1 - \beta)\,\theta^{(k+1)}, \quad \beta = 0.5.$$

## Quick Start

Verify exact 264-module compatibility of `name-of-lora-000008.safetensors` with Krea 2 `SingleStreamDiT`:

```bash
python train_sifr.py --verify-lora name-of-lora-000008.safetensors
```

Run the unit & end-to-end test suite:

```bash
python -m pytest -v tests/test_sifr_krea2.py
```

Run local GPU training (requires an A100/L40S-class GPU for 12B Krea 2 Raw):

```bash
python train_sifr.py --config configs/krea2_photorealism_sifr.yaml
```

Or launch on Modal (A100-80GB, zero `ai-toolkit`):

```bash
modal run modal_sifr_krea2.py --config-path configs/krea2_photorealism_sifr.yaml
```
