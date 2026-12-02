"""Standalone Modal GPU launcher for Krea 2 SIFR (zero ai-toolkit dependency).

Usage:
  modal run modal_sifr_krea2.py --config-path configs/krea2_sifr_smoke.yaml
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
    .apt_install("git")
    .uv_pip_install(
        "torch==2.13.0",
        "torchvision==0.28.0",
        index_url="https://download.pytorch.org/whl/cu130",
    )
    .uv_pip_install(
        "git+https://github.com/huggingface/diffusers.git@c943837899b16cbae2f619b8dd4f7bb6f07dd81a",
        "transformers==5.5.3",
        "huggingface_hub>=0.30.0",
        "accelerate",
        "safetensors",
        "einops",
        "pyyaml",
        "pillow",
        "numpy",
        "tqdm",
        "hf_transfer",
        "bitsandbytes",
        "sentencepiece",
        "protobuf",
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "HF_HOME": "/results/hf_cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
    .add_local_dir(ROOT / "sifr_krea2", "/app/sifr_krea2", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "configs", "/app/configs")
    .add_local_file(ROOT / "train_sifr.py", "/app/train_sifr.py")
)


@app.function(
    image=image,
    gpu=["A100-80GB", "H100"],
    cpu=8,
    memory=65536,
    timeout=6 * 60 * 60,
    volumes={"/results": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_remote(
    config_rel_path: str,
    lora_volume_rel_path: str = "inputs/name-of-lora-000008.safetensors",
    num_rounds: int | None = None,
    steps_per_round: int | None = None,
    run_name: str | None = None,
):
    import json
    import os
    import sys
    import time

    import torch
    import yaml

    sys.path.insert(0, "/app")
    os.chdir("/app")

    # Quick environment & import check before loading large weights
    from diffusers import AutoencoderKLQwenImage  # noqa: F401
    from transformers import Qwen3VLForConditionalGeneration  # noqa: F401
    from sifr_krea2.models.lora import Krea2LoRAAdapter, file_sha256
    from sifr_krea2.models.mmdit import KREA2_MMDIT_CONFIG, SingleMMDiTConfig, SingleStreamDiT
    from train_sifr import run_training

    assert torch.cuda.is_available(), "CUDA GPU is required"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[Modal SIFR] GPU: {gpu_name} ({vram_gb:.1f} GB), PyTorch: {torch.__version__}", flush=True)

    lora_path = VOLUME_ROOT / lora_volume_rel_path
    if not lora_path.is_file():
        raise FileNotFoundError(f"Seed LoRA missing on volume: {lora_path}")
    seed_sha = file_sha256(lora_path)
    print(f"[Modal SIFR] Seed LoRA: {lora_path} (SHA-256: {seed_sha})", flush=True)

    cfg_path = Path("/app") / config_rel_path
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if run_name:
        raw["run_name"] = run_name
    if num_rounds is not None:
        raw["sifr"]["num_rounds"] = int(num_rounds)
    if steps_per_round is not None:
        raw["sifr"]["steps_per_round"] = int(steps_per_round)
    raw["output_dir"] = str(VOLUME_ROOT)
    raw["model"]["pretrained_lora_path"] = str(lora_path)

    resolved_cfg = VOLUME_ROOT / f"{raw['run_name']}_resolved.yaml"
    resolved_cfg.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    volume.commit()

    t0 = time.monotonic()
    run_training(resolved_cfg)
    elapsed = time.monotonic() - t0
    volume.commit()

    # Post-run verification: inspect metrics and confirm exported LoRA reloads strictly with new digest
    run_dir = VOLUME_ROOT / raw["run_name"]
    metrics_lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    records = [json.loads(line) for line in metrics_lines]
    last = records[-1]
    exported = Path(last["exported_lora"])
    exported_sha = file_sha256(exported)
    assert exported_sha != seed_sha, "Exported LoRA digest did not change after SIFR updates!"

    with torch.device("meta"):
        check_model = SingleStreamDiT(SingleMMDiTConfig(**KREA2_MMDIT_CONFIG))
    reloaded = Krea2LoRAAdapter.from_safetensors(check_model, exported, strict=True)
    peak_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)

    summary = {
        "gpu": gpu_name,
        "elapsed_seconds": round(elapsed, 1),
        "peak_vram_gb": round(peak_mem_gb, 2),
        "seed_sha256": seed_sha,
        "exported_lora": str(exported),
        "exported_sha256": exported_sha,
        "verified_modules": len(reloaded.modules),
        "rounds": records,
    }
    print("[Modal SIFR] VERIFICATION SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    config_path: str = "configs/krea2_sifr_smoke.yaml",
    lora_volume_path: str = "inputs/name-of-lora-000008.safetensors",
    num_rounds: int | None = None,
    steps_per_round: int | None = None,
    run_name: str | None = None,
):
    result = run_remote.remote(
        config_path,
        lora_volume_path,
        num_rounds=num_rounds,
        steps_per_round=steps_per_round,
        run_name=run_name,
    )
    print("Done:", result["exported_lora"], "peak VRAM:", result["peak_vram_gb"], "GB")
