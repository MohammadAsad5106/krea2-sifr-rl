# Krea 2 SIFR

A PyTorch trainer for post-training Krea 2 LoRAs on photographic portraits, with an emphasis on Indian portraiture. SIFR scores generated images within each prompt group and limits how far each update can move the model. Use automatic image rewards or provide your own ratings.

[Download `krea2_SIFR_41500.safetensors` on Hugging Face](https://huggingface.co/Chippo/krea2-sifr-rl/blob/main/krea2_SIFR_41500.safetensors)

## Sample comparisons

Eight portrait scenes across Krea 2 Turbo, Krea 2 Turbo with the published adapter and additional adapters, GPT Image 2.6, and Nano Banana 2.1. The two Krea columns share the same positive prompt in each row. The other columns are matched by scene. Sampling and post-processing differ across the supplied runs, so the panels compare complete setups. [Individual portraits](samples/)

![Four-setup comparison of night balcony, sunlit lattice, window-light, and night street portraits](samples/comparison-01.webp)

![Four-setup comparison of sunlit doorway, lantern market, historic archway, and stone pavilion portraits](samples/comparison-02.webp)

## How SIFR works

Stable Signed Flow Reinforcement addresses a problem in reward-based fine-tuning of flow models. Positive reward weights encourage the model to fit strong samples. Over repeated rounds, this can concentrate the image distribution and reduce diversity. The paper adds a direct signal to move away from weak samples and controls how far the model can move in each round. [Liao et al., *Stable Signed Flow Reinforcement*](https://arxiv.org/abs/2611.09175)

1. Generate several images for each prompt and standardize their rewards within that group. Above-average samples get positive advantages. Below-average samples get negative advantages. A tied group gives zero reward signal.
2. Train on a signed flow-matching loss using those advantages. The sign determines whether the update reduces or increases prediction error on a sample.
3. Penalize changes in the model’s predicted velocity relative to a reference. An adaptive multiplier strengthens the penalty when measured drift exceeds the target budget. The reference moves with an exponential average of the adapter weights.

In this implementation, the Krea 2 base stays frozen and the updates train the LoRA. You can score each group by hand or use automatic rewards for preference, prompt alignment, and photographic realism. The paper evaluates SIFR on SD3.5 Medium, FLUX.2 Klein, and Cosmos 3 Super. The panels here are examples from Krea 2 runs. [Objective implementation](sifr_krea2/sifr/objective.py) · [Paper results](https://arxiv.org/abs/2611.09175)

## Run

Use Python 3.10+ and a CUDA GPU. Set `model.pretrained_lora_path` in the config to the path of the downloaded adapter. The 512 px smoke test ran on an H200 at about 32 GiB of allocated GPU memory.

```bash
python -m pip install -e ".[dev,bnb]"
python train_sifr.py --verify-lora krea2_SIFR_41500.safetensors
python train_sifr.py --config configs/krea2_sifr_smoke.yaml
```

Use [the full training config](configs/krea2_photorealism_sifr.yaml) to change prompts, rewards, and training length. Set `reward.backend: human` to score each round with its `ratings.template.json` and submit the completed file as `scores.json`. Runs write metrics, checkpoints, and adapter exports under `outputs/`.

```bash
python -m pytest -q
```

[Krea 2 base model](https://huggingface.co/krea/Krea-2-Raw)
