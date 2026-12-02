"""Render the prepared step-zero review on Modal, preserving exact ComfyUI latents."""
import hashlib
import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
RUN = "krea2_comfy_rl_v1"
ROUND = "round-000000000"
REVISION = "588feaf955b08b9ac4723eeb751752ab045dba71"
SEED_SHA = "4ce3a21f2dd52c2fbe2bd794714d0141f0ec65b2970de343d70b2b72bfa795ef"
COMFY = Path("/opt/ComfyUI")
VOLUME = Path("/results")
app = modal.App("krea2-comfy-rollout")
volume = modal.Volume.from_name("krea2-sifr-training")
base = modal.Image.debian_slim(python_version="3.12")
cpu_image = base.uv_pip_install("huggingface_hub")
gpu_image = (
    base.apt_install("git", "libgl1", "libglib2.0-0", "ffmpeg")
    .uv_pip_install("torch==2.13.0", "torchvision==0.28.0", "torchaudio==2.11.0",
                    index_url="https://download.pytorch.org/whl/cu130")
    .run_commands("git init -q /opt/ComfyUI && cd /opt/ComfyUI && git fetch -q --depth 1 https://github.com/Comfy-Org/ComfyUI 3b9177116cf537d4b31b5d09662743767dc60fa6 && git checkout -q FETCH_HEAD",
                  "cd /opt/ComfyUI && test $(git rev-parse HEAD) = 3b9177116cf537d4b31b5d09662743767dc60fa6",
                  "uv pip install --system -r /opt/ComfyUI/requirements.txt")
).add_local_file(ROOT / "seeded_batch.py", "/opt/ComfyUI/custom_nodes/seeded_batch.py")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@app.function(image=cpu_image, volumes={"/results": volume}, timeout=1800)
def provision(graph):
    from huggingface_hub import hf_hub_download
    files = {"diffusion_models": graph["5"]["inputs"]["unet_name"],
             "text_encoders": graph["6"]["inputs"]["clip_name"], "vae": graph["7"]["inputs"]["vae_name"]}
    adapter = VOLUME / "inputs" / graph["9"]["inputs"]["lora_name"]
    if digest(adapter) != SEED_SHA:
        raise ValueError("Seed adapter SHA-256 mismatch")
    for folder, name in files.items():
        hf_hub_download("Comfy-Org/Krea-2", f"{folder}/{name}", revision=REVISION,
                        local_dir=VOLUME / "models" / REVISION)
    volume.commit()
    return files


@app.function(image=gpu_image, gpu="L40S", cpu=8, memory=57344, volumes={"/results": volume}, timeout=7200,
              max_containers=1)
def render(payloads, files, folder=ROUND, max_batch=3):
    import requests
    import torch
    from PIL import Image
    from safetensors.torch import load_file

    volume.reload()
    graph = payloads[0]["prompt"]
    for model_dir, name in files.items():
        (COMFY / "models" / model_dir / name).symlink_to(VOLUME / "models" / REVISION / model_dir / name)
    adapter = graph["9"]["inputs"]["lora_name"]
    (COMFY / "models/loras" / adapter).symlink_to(VOLUME / "inputs" / adapter)
    review = VOLUME / RUN / folder
    review.mkdir(parents=True, exist_ok=True)
    outputs = Path("/tmp/comfy-output")
    endpoint = "http://127.0.0.1:8188"
    identity = hashlib.sha256(json.dumps(payloads, sort_keys=True).encode()).hexdigest()
    metadata = {"round_id": identity, "step": 0, "adapter_sha256": SEED_SHA,
                "model_revision": REVISION, "comfy_revision": "3b9177116cf537d4b31b5d09662743767dc60fa6", "samples": []}
    with (review / "comfy.log").open("a", buffering=1) as log, subprocess.Popen(
        [sys.executable, "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188", "--output-directory",
         str(outputs), "--disable-auto-launch", "--preview-method", "none", "--disable-metadata"],
        cwd=COMFY, stdout=log, stderr=subprocess.STDOUT) as server:
        try:
            for _ in range(240):
                if server.poll() is not None:
                    raise RuntimeError("ComfyUI exited at startup")
                try:
                    if requests.get(endpoint+"/system_stats", timeout=3).ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("ComfyUI startup timed out")
            batch_end = 0
            for i, payload in enumerate(payloads):
                graph = payload["prompt"]
                sample = f"sample-{i:04d}"
                marker = review / (sample + ".json")
                if marker.exists():
                    row = json.loads(marker.read_text())
                    if row["round_id"] != identity or any(digest(review / (sample+ext)) != row[key]
                        for ext,key in ((".png","png_sha256"),(".latent","latent_sha256"))):
                        raise ValueError(f"Inconsistent saved sample {sample}")
                else:
                    if i >= batch_end:
                        batch_start = i
                        batch_end = i + 1
                        while (batch_end < min(i+max_batch, len(payloads)) and batch_end//4 == i//4
                               and not (review / f"sample-{batch_end:04d}.json").exists()):
                            batch_end += 1
                        size = batch_end - i
                        grouped = copy.deepcopy(graph)
                        grouped["2"]["inputs"]["batch_size"] = size
                        grouped["3"]["class_type"] = "SeededBatchSampler"
                        for node in ("4","12","13"):
                            del grouped[node]
                        for j in range(size):
                            original = payloads[i+j]["prompt"]
                            assert original["3"]["inputs"]["seed"] == graph["3"]["inputs"]["seed"]+j
                            ids = [str(100+4*j+n) for n in range(4)]
                            grouped[ids[0]] = dict(class_type="LatentFromBatch", inputs=dict(samples=["3",0],batch_index=j,length=1))
                            grouped[ids[1]] = dict(class_type="VAEDecode",inputs=dict(samples=[ids[0],0],vae=["7",0]))
                            grouped[ids[2]] = dict(class_type="SaveImage",inputs=dict(images=[ids[1],0],filename_prefix=original["12"]["inputs"]["filename_prefix"]))
                            grouped[ids[3]] = dict(class_type="SaveLatent",inputs=dict(samples=[ids[0],0],filename_prefix=original["13"]["inputs"]["filename_prefix"]))
                        response = requests.post(endpoint+"/prompt", json={"prompt":grouped}, timeout=30)
                        print(f"Submitted sampling batch of {size} starting at {sample}", flush=True)
                    if not response.ok:
                        raise RuntimeError(response.text[:4000])
                    pid = response.json()["prompt_id"]
                    deadline = time.monotonic() + 900
                    print(f"Sampling {i+1}/{len(payloads)} on {torch.cuda.get_device_name()} ({pid})", flush=True)
                    while time.monotonic() < deadline and server.poll() is None:
                        history = requests.get(endpoint+"/history/"+pid, timeout=10).json().get(pid)
                        if history:
                            break
                        time.sleep(2)
                    else:
                        raise RuntimeError("Sampler stopped or exceeded its per-image timeout")
                    if history["status"]["status_str"] != "success":
                        raise RuntimeError(str(history["status"]["messages"])[-5000:])
                    for node, kind, ext in ((str(102+4*(i-batch_start)),"images",".png"),(str(103+4*(i-batch_start)),"latents",".latent")):
                        item, = history["outputs"][node][kind]
                        shutil.copyfile(outputs / item["subfolder"] / item["filename"], review / (sample+ext))
                    with Image.open(review / (sample+".png")) as png:
                        assert png.size == (1024,1024)
                        png.verify()
                    latent = load_file(review / (sample+".latent"))["latent_tensor"]
                    assert latent.shape in ((1,16,128,128),(1,16,1,128,128)) and torch.isfinite(latent).all()
                    warnings = [line for line in (review/"comfy.log").read_text(errors="replace").splitlines()
                                if "lora key not loaded" in line.lower() or "not loaded" in line.lower() and "lora_unet" in line.lower()]
                    if warnings:
                        raise RuntimeError("Adapter target mismatch: "+str(warnings[:3]))
                    row = dict(id=sample, group=i//4, sampling_batch_size=size, seed=str(graph["3"]["inputs"]["seed"]),
                               prompt=graph["10"]["inputs"]["value"], round_id=identity, prompt_id=pid,
                               png_sha256=digest(review/(sample+".png")), latent_sha256=digest(review/(sample+".latent")))
                    marker.write_text(json.dumps(row))
                    volume.commit()
                metadata["samples"].append(row)
            (review/"manifest.json").write_text(json.dumps(metadata, indent=2))
            volume.commit()
        except BaseException:
            print((review/"comfy.log").read_text(errors="replace")[-6500:], flush=True)
            raise
        finally:
            server.terminate()
            volume.commit()
    return len(metadata["samples"])


@app.local_entrypoint()
def main(mode: str = "original"):
    payloads = [json.loads(line) for line in (ROOT/ROUND/"requests.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(payloads) == 20
    folder, max_batch = ROUND, 3
    if mode == "diagnose":
        base_graph = payloads[0]["prompt"]
        payloads = []
        for empty, strength, cfg in [(True, 1, 4), (False, 0, 4), (True, 1, 1)]:
            g = copy.deepcopy(base_graph)
            if empty:
                g["8"] = {"class_type":"CLIPTextEncode","inputs":{"text":"","clip":["6",0]}}
            g["9"]["inputs"]["strength_model"] = strength
            g["3"]["inputs"]["cfg"] = cfg
            payloads.append({"prompt":g})
        folder, max_batch = "quality-controls", 1
    elif mode == "empty-negative":
        folder = "corrected/round-000000000"
        for payload in payloads:
            payload["prompt"]["8"] = {"class_type":"CLIPTextEncode","inputs":{"text":"","clip":["6",0]}}
    elif mode != "original":
        raise ValueError(mode)
    files = provision.remote(payloads[0]["prompt"])
    print("Verified image/latent pairs:", render.remote(payloads, files, folder, max_batch))
