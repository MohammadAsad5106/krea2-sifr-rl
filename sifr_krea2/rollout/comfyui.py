"""Standalone ComfyUI rollout adapter for Krea 2 SIFR.

Supports two modes:
  1. Importing an externally rendered ComfyUI round folder (e.g. rendered via
     Modal ComfyUI worker), verifying PNG/latent SHA-256 digests, converting
     ComfyUI unnormalized latents to Krea 2 flow-space latents via
     ``(raw - latents_mean) / latents_std``, and optionally verifying VAE decode
     round-trip error against the ComfyUI PNG.
  2. Submitting a pinned ComfyUI API workflow directly to a running ComfyUI
     HTTP server (POST /prompt, polling /history/{prompt_id}) using a freshly
     exported digest-named LoRA file so ComfyUI never serves a cached adapter.
"""

from __future__ import annotations

import copy
import json
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from torch import Tensor

from ..models.lora import file_sha256


def load_comfyui_round(
    source_dir: str | Path,
    vae,
    expected_prompts: Sequence[str],
    samples_per_prompt: int,
    width: int,
    height: int,
    expected_adapter_sha256: str | None = None,
    verify_decode: bool = True,
    max_decode_mae: float = 0.03,
) -> tuple[list[Image.Image], Tensor, dict]:
    """Load, validate, and convert a ComfyUI round directory into PIL images + flow latents."""
    src = Path(source_dir)
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    if expected_adapter_sha256 and manifest.get("adapter_sha256") != expected_adapter_sha256:
        raise ValueError(
            f"ComfyUI round adapter_sha256 ({manifest.get('adapter_sha256')}) does not match "
            f"expected adapter ({expected_adapter_sha256})"
        )
    samples = manifest["samples"]
    expected_count = len(expected_prompts) * samples_per_prompt
    if len(samples) != expected_count:
        raise ValueError(
            f"ComfyUI manifest has {len(samples)} samples, expected {expected_count}"
        )

    images: list[Image.Image] = []
    flow_latents: list[Tensor] = []

    for idx, sample in enumerate(samples):
        sample_id = f"sample-{idx:04d}"
        group = idx // samples_per_prompt
        if (sample["id"], sample["group"], sample["prompt"]) != (
            sample_id,
            group,
            expected_prompts[group],
        ):
            raise ValueError(f"Sample identity mismatch at index {idx} ({sample_id})")

        png_path = src / f"{sample_id}.png"
        latent_path = src / f"{sample_id}.latent"
        if "png_sha256" in sample and file_sha256(png_path) != sample["png_sha256"]:
            raise ValueError(f"PNG SHA-256 mismatch for {sample_id}")
        if "latent_sha256" in sample and file_sha256(latent_path) != sample["latent_sha256"]:
            raise ValueError(f"Latent SHA-256 mismatch for {sample_id}")

        with Image.open(png_path) as im:
            if im.size != (width, height):
                raise ValueError(f"Unexpected PNG size {im.size} for {sample_id}")
            rgb_im = im.convert("RGB")
        images.append(rgb_im)

        raw = load_file(str(latent_path))["latent_tensor"].float()
        flow_lat = vae.comfy_latent_to_flow(raw)
        expected_shape = (1, 16, height // 8, width // 8)
        if tuple(flow_lat.shape) != expected_shape or not torch.isfinite(flow_lat).all():
            raise ValueError(
                f"Invalid converted latent for {sample_id}: shape={tuple(flow_lat.shape)}"
            )
        flow_latents.append(flow_lat.cpu())

        if verify_decode and idx == 0:
            decoded = vae.decode_latents(flow_lat)[0]
            pixels = decoded.float().clamp(-1.0, 1.0).add(1.0).mul(0.5).permute(1, 2, 0).cpu()
            target = torch.from_numpy(np.asarray(rgb_im).copy()).float() / 255.0
            mae = float((pixels - target).abs().mean().item())
            if mae >= max_decode_mae:
                raise ValueError(
                    f"ComfyUI->Krea2 VAE decode round-trip failed: MAE={mae:.4f} >= {max_decode_mae}"
                )
            print(f"[ComfyUI Rollout] Verified latent->PNG decode round-trip (MAE={mae:.6f})", flush=True)

    return images, torch.cat(flow_latents, dim=0), manifest


class ComfyUIRolloutAdapter:
    """Submits a Krea 2 API workflow to a running ComfyUI server and collects images + latents."""

    def __init__(
        self,
        server_url: str,
        workflow_path: str | Path,
        comfy_lora_dir: str | Path,
        vae,
        verify_decode: bool = True,
        timeout_seconds: int = 900,
    ):
        self.server_url = server_url.rstrip("/")
        self.base_workflow = json.loads(Path(workflow_path).read_text(encoding="utf-8"))
        self.comfy_lora_dir = Path(comfy_lora_dir)
        self.vae = vae
        self.verify_decode = verify_decode
        self.timeout_seconds = timeout_seconds

    def _http_json(self, path: str, payload: dict | None = None) -> dict:
        url = f"{self.server_url}{path}"
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url, data=data, headers={"Content-Type": "application/json"}, method="POST"
            )
        else:
            req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _http_bytes(self, path: str) -> bytes:
        with urllib.request.urlopen(f"{self.server_url}{path}", timeout=60) as resp:
            return resp.read()

    def rollout_round(
        self,
        lora_export_path: Path,
        prompts: Sequence[str],
        samples_per_prompt: int,
        base_seed: int,
        round_dir: Path,
        round_id: str,
        step: int,
        width: int = 1024,
        height: int = 1024,
    ) -> tuple[list[Image.Image], Tensor, dict]:
        """Copy digest-named LoRA into ComfyUI's loras dir, render all samples, return images + latents."""
        self.comfy_lora_dir.mkdir(parents=True, exist_ok=True)
        adapter_sha = file_sha256(lora_export_path)
        comfy_lora_name = f"{lora_export_path.stem}_{adapter_sha[:12]}.safetensors"
        shutil.copyfile(lora_export_path, self.comfy_lora_dir / comfy_lora_name)

        round_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "round_id": round_id,
            "step": step,
            "adapter_sha256": adapter_sha,
            "lora_name": comfy_lora_name,
            "samples": [],
        }

        total = len(prompts) * samples_per_prompt
        for group_idx, prompt in enumerate(prompts):
            for local_idx in range(samples_per_prompt):
                idx = group_idx * samples_per_prompt + local_idx
                sample_id = f"sample-{idx:04d}"
                seed = (base_seed + step * total + idx) % (2**63)
                graph = copy.deepcopy(self.base_workflow)
                graph["2"]["inputs"]["width"] = width
                graph["2"]["inputs"]["height"] = height
                graph["3"]["inputs"]["seed"] = seed
                graph["9"]["inputs"]["lora_name"] = comfy_lora_name
                graph["10"]["inputs"]["value"] = prompt
                graph["12"]["inputs"]["filename_prefix"] = f"sifr/{round_id}/{sample_id}"
                graph["13"]["inputs"]["filename_prefix"] = f"sifr/{round_id}/{sample_id}"

                resp = self._http_json("/prompt", {"prompt": graph})
                prompt_id = resp["prompt_id"]
                deadline = time.monotonic() + self.timeout_seconds
                history = None
                while time.monotonic() < deadline:
                    hist_all = self._http_json(f"/history/{prompt_id}")
                    if prompt_id in hist_all:
                        history = hist_all[prompt_id]
                        break
                    time.sleep(2.0)
                if history is None:
                    raise TimeoutError(f"ComfyUI timed out on {sample_id} ({prompt_id})")
                if history["status"]["status_str"] != "success":
                    raise RuntimeError(f"ComfyUI failed on {sample_id}: {history['status']}")

                img_item = history["outputs"]["12"]["images"][0]
                lat_item = history["outputs"]["13"]["latents"][0]
                png_bytes = self._http_bytes(
                    f"/view?filename={img_item['filename']}&subfolder={img_item['subfolder']}&type={img_item['type']}"
                )
                lat_bytes = self._http_bytes(
                    f"/view?filename={lat_item['filename']}&subfolder={lat_item['subfolder']}&type={lat_item['type']}"
                )
                png_path = round_dir / f"{sample_id}.png"
                lat_path = round_dir / f"{sample_id}.latent"
                png_path.write_bytes(png_bytes)
                lat_path.write_bytes(lat_bytes)
                manifest["samples"].append(
                    {
                        "id": sample_id,
                        "group": group_idx,
                        "prompt": prompt,
                        "seed": str(seed),
                        "round_id": round_id,
                        "prompt_id": prompt_id,
                        "png_sha256": file_sha256(png_path),
                        "latent_sha256": file_sha256(lat_path),
                    }
                )

        (round_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return load_comfyui_round(
            source_dir=round_dir,
            vae=self.vae,
            expected_prompts=prompts,
            samples_per_prompt=samples_per_prompt,
            width=width,
            height=height,
            expected_adapter_sha256=adapter_sha,
            verify_decode=self.verify_decode,
        )
