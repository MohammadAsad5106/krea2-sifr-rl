# Krea 2 SIFR

This project applies **Stable Signed Flow Reinforcement (SIFR)** to Krea 2 LoRA post-training, with a focus on photographic portraits. The trainer generates several images per prompt, learns from their relative scores, and limits how far the model moves between rounds. It keeps the Krea 2 base frozen and updates the LoRA.

[Download the published LoRA on Hugging Face](https://huggingface.co/Chippo/krea2-sifr-rl) · [Read the SIFR paper](https://arxiv.org/abs/2611.09175)

## Sample comparisons

The panels show eight portrait scenes across Krea 2 + RL LoRA, GPT Image 2.6, and Nano Banana 2.1.

> For the full framing and detail, view the [native-resolution PNGs on Hugging Face](https://huggingface.co/Chippo/krea2-sifr-rl#native-resolution-pngs). Each download preserves the source pixels and dimensions with image metadata stripped. [Full-resolution WebP copies](samples/README.md)

![Side-by-side portrait comparison, panel 1](samples/comparison-01.webp)

![Side-by-side portrait comparison, panel 2](samples/comparison-02.webp)

## How SIFR works

SIFR gives a flow model a direct signal to move away from low-scoring samples. The paper combines that signal with a constraint on how much the model's predictions can drift from a reference. The authors evaluate the method on SD3.5 Medium, FLUX.2 Klein, and Cosmos 3 Super. [Liao et al., *Stable Signed Flow Reinforcement*](https://arxiv.org/abs/2611.09175)

1. **Generate and score a group.** Sample several outputs per prompt and standardize their rewards within that group. Above-average samples get positive advantages and below-average samples get negative advantages. A tied group contributes zero reward signal.
2. **Update the LoRA.** Use the signed advantages to weight a flow-matching loss. A positive advantage reduces prediction error on a sample. A negative advantage pushes the prediction away from that target.
3. **Measure drift.** Compare the current model's predicted velocity with a reference built from an exponential moving average of adapter weights. Increase the penalty when measured drift exceeds the budget, then update the reference for the next round.

The training recipe can also anchor updates to a frozen copy of the initial LoRA. This gives the trainer a second reference over longer runs. [Objective implementation](sifr_krea2/sifr/objective.py) · [Training loop](sifr_krea2/sifr/trainer.py)

## Run locally

Use Python 3.10 or newer and a CUDA GPU with BF16 support. Install the PyTorch and torchvision builds that match your CUDA environment, then install the project.

```bash
python -m pip install -e ".[dev,bnb]"
```

Accept the model license on Hugging Face, sign in, and download the rank-32 adapter to the repo root. The file check verifies that the adapter's modules and tensor shapes match Krea 2 without loading the base weights.

```bash
hf auth login
hf download Chippo/krea2-sifr-rl krea2_SIFR_41500.safetensors --local-dir .
python train_sifr.py --verify-lora krea2_SIFR_41500.safetensors
python train_sifr.py --config configs/krea2_photorealism_sifr.yaml
```

The launcher loads Krea 2 Raw, the Qwen3-VL text encoder, and the Qwen-Image VAE. Set `model.pretrained_lora_path` to use a different local adapter. Set it to `null` to initialize a fresh LoRA and use the configured rank and alpha. Adjust the prompt list and set `trigger_word` for the adapter you are training. [Training config](configs/krea2_photorealism_sifr.yaml) · [Krea 2 Raw](https://huggingface.co/krea/Krea-2-Raw)

| Setting | Effect |
| --- | --- |
| `rollout.samples_per_prompt` | Number of images compared within each prompt group |
| `rollout.batch_size` | Number of images sampled together. Lower it to reduce GPU memory use during generation. |
| `sifr.num_rounds` and `sifr.steps_per_round` | Number of rounds and optimizer updates per round |
| `sifr.batch_size` | Number of rollouts per training microbatch and drift probe batch. Lower it to reduce activation memory. |
| `sifr.gradient_accumulation` | Microbatches per optimizer update. A short final microbatch contributes in proportion to its sample count. |
| `sifr.budget_ratio` | Allowed drift relative to the initial flow-matching loss |
| `save_every_rounds` | How often to export an adapter. The final round also exports an adapter. |

For example, with eight rollouts, `sifr.batch_size: 3` and `sifr.gradient_accumulation: 3`, one update uses all eight samples in groups of 3, 3, and 2. The trainer reshuffles after each pass through the rollouts. Changing the microbatch size can change the sampled noise and timesteps.

When the frozen reference is enabled, the trainer reuses the EMA predictions in the first round because both references start from the same weights. After each round’s updates, it evaluates the live model once per probe batch and compares those predictions with both references. In `metrics.jsonl`, `mean_step_frozen_drift` tracks drift during optimization and `frozen_drift` measures it on the held-out probe after the update.

### Experimental INT8 LoRA training

Set `model.experimental_int8: true` in the YAML and choose a new `run_name`. Keep `model.dtype: bf16` and `model.lora_dtype: fp32`. This works independently of the optimizer, including AdamW and AdamW8bit. No additional package is required.

The loader packs frozen linear weights in the main transformer blocks on CPU before GPU transfer. Each output channel has a separate scale. Forward and backward passes unpack one projection at a time for floating-point computation. This reduces persistent weight storage but adds computation and still requires enough host memory to load the original checkpoint. The text encoder, VAE and LoRA stay in floating point.

Resume with the same INT8 setting. Exports remain standard LoRA files. Quantization can change predictions, so compare fixed-seed samples on your intended deployment base before using an adapter.

### Choose a reward

The default `reward.backend: photorealism` combines PickScore, prompt alignment, a CLIP realism score, and image statistics. Each component has its own weight. Per-component normalization lets the trainer combine scores that come from different scales.

To rate the images yourself, set `reward.backend: human`. Open the images in the new round directory, fill in `ratings.template.json` with a score from 1 to 5 for every sample ID, and save the result as `scores.json` in the same directory. Keep the supplied `round_id`. Training continues once the scores validate. [Reward implementation](sifr_krea2/rewards/)

### Run on Modal

Install the Modal CLI and authenticate. Create the `krea2-sifr-training` volume and add a secret named `huggingface-secret` with the `HF_TOKEN` key. Upload the adapter and start training from the repository root.

```bash
modal volume create krea2-sifr-training
modal volume put krea2-sifr-training krea2_SIFR_41500.safetensors inputs/krea2_SIFR_41500.safetensors
modal run modal_sifr_krea2.py --config-path configs/krea2_photorealism_sifr.yaml
```

### Outputs and verification

Local runs write sample images and per-round scores under `outputs/<run_name>/`. Look in `loras/` for adapter exports and `metrics.jsonl` for reward, loss, and drift measurements. To continue from the saved checkpoint, use the same run name and output directory. Use a new run name to start a separate run. Modal writes its outputs to the training volume.

```bash
python -m pytest -q
```
