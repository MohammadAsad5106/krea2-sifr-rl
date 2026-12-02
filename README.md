# Krea 2 SIFR

A PyTorch trainer for post-training Krea 2 LoRAs on photographic portraits, with an emphasis on Indian portraiture. SIFR scores generated images within each prompt group and limits how far each update can move the model. Use automatic image rewards or provide your own ratings.

[Download `krea2_SIFR_41448.safetensors` on Hugging Face](https://huggingface.co/Chippo/krea2-sifr-rl/blob/main/krea2_SIFR_41448.safetensors)

## Samples

These portraits use the published adapter with Krea 2 Turbo and additional adapters. See the [full gallery](samples/).

| | | | |
| --- | --- | --- | --- |
| ![Night balcony](samples/portrait-01.webp) | ![Sunlit lattice](samples/portrait-02.webp) | ![Window-light portrait](samples/portrait-03.webp) | ![Night street portrait](samples/portrait-04.webp) |

## Run

Use Python 3.10+ and a CUDA GPU. Set `model.pretrained_lora_path` in the config to the path of the downloaded adapter. The 512 px smoke test ran on an H200 at about 32 GiB of allocated GPU memory.

```bash
python -m pip install -e ".[dev,bnb]"
python train_sifr.py --verify-lora krea2_SIFR_41448.safetensors
python train_sifr.py --config configs/krea2_sifr_smoke.yaml
```

Use [the full training config](configs/krea2_photorealism_sifr.yaml) to change prompts, rewards, and training length. Set `reward.backend: human` to score each round with its `ratings.template.json` and submit the completed file as `scores.json`. Runs write metrics, checkpoints, and adapter exports under `outputs/`.

```bash
python -m pytest -q
```

[Stable Signed Flow Reinforcement paper](https://arxiv.org/abs/2611.09175) · [Krea 2 base model](https://huggingface.co/krea/Krea-2-Raw)
