"""Standalone Modal GPU launcher for Krea 2 SIFR (zero ai-toolkit dependency).

Usage:
  modal run modal_sifr_krea2.py --config-path configs/krea2_photorealism_sifr.yaml
"""

from __future__ import annotations

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
VOLUME_NAME = "krea2-sifr-training"
VOLUME_ROOT = Path("/results")

app = modal.App("krea2-standalone-sifr")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch>=2.6.0",
        "torchvision",
        "diffusers>=0.32.0",
        "transformers>=4.49.0",
        "accelerate",
        "safetensors",
        "einops",
        "pyyaml",
        "pillow",
        "numpy",
        "tqdm",
        "huggingface_hub",
        "bitsandbytes",
    )
    .add_local_dir(ROOT / "sifr_krea2", "/app/sifr_krea2")
    .add_local_dir(ROOT / "configs", "/app/configs")
    .add_local_file(ROOT / "train_sifr.py", "/app/train_sifr.py")
)


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=6 * 60 * 60,
    volumes={"/results": volume},
)
def run_remote(config_rel_path: str, lora_volume_rel_path: str = "inputs/name-of-lora-000008.safetensors"):
    import os
    import sys
    import yaml

    sys.path.insert(0, "/app")
    os.chdir("/app")

    from train_sifr import run_training

    cfg_path = Path("/app") / config_rel_path
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["output_dir"] = str(VOLUME_ROOT)
    raw["model"]["pretrained_lora_path"] = str(VOLUME_ROOT / lora_volume_rel_path)
    resolved_cfg = VOLUME_ROOT / f"{raw['run_name']}_resolved.yaml"
    resolved_cfg.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    run_training(resolved_cfg)
    volume.commit()


@app.local_entrypoint()
def main(
    config_path: str = "configs/krea2_photorealism_sifr.yaml",
    lora_volume_path: str = "inputs/name-of-lora-000008.safetensors",
):
    run_remote.remote(config_path, lora_volume_path)
