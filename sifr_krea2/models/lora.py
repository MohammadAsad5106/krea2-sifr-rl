"""Native Krea 2 LoRA injection, checkpoint loading, and ComfyUI/Kohya export.

Matches the exact Kohya/Ostris/ComfyUI safetensors LoRA format used by Krea 2
(e.g. ``name-of-lora-000008.safetensors``):
  - Module ``blocks.0.attn.wq`` -> key prefix ``lora_unet_blocks_0_attn_wq``
  - Tensors: ``<prefix>.lora_down.weight`` (rank, in_features),
             ``<prefix>.lora_up.weight`` (out_features, rank),
             ``<prefix>.alpha`` (scalar tensor).

Supports fast in-memory policy switching between live weights (theta),
EMA reference weights (theta_ref), and optional frozen reference weights
(theta_fix) without duplicating the frozen 12B base transformer.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def module_name_to_lora_key(module_name: str, prefix: str = "lora_unet_") -> str:
    """Convert a PyTorch dotted module path (e.g. 'blocks.0.attn.wq') to Kohya key prefix."""
    return prefix + module_name.replace(".", "_")


def inspect_lora_safetensors(path: str | Path) -> dict:
    """Read safetensors header without loading tensor payloads into RAM."""
    path = Path(path)
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    metadata = header.pop("__metadata__", {})
    prefixes = sorted(
        {
            k[: -len(".lora_down.weight")]
            for k in header
            if k.endswith(".lora_down.weight")
        }
    )
    ranks = sorted(
        {
            int(header[f"{p}.lora_down.weight"]["shape"][0])
            for p in prefixes
            if f"{p}.lora_down.weight" in header
        }
    )
    return {
        "path": str(path),
        "num_tensors": len(header),
        "num_modules": len(prefixes),
        "prefixes": prefixes,
        "ranks": ranks,
        "metadata": metadata,
    }


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with trainable low-rank adapters A (down) and B (up)."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float,
        lora_dtype: torch.dtype = torch.float32,
        dropout: float = 0.0,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.multiplier = 1.0
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        device = base_layer.weight.device
        # Initialize on CPU if base layer is on meta device (useful for dry-run tests)
        param_device = torch.device("cpu") if device.type == "meta" else device
        self.lora_down = nn.Linear(
            self.in_features, self.rank, bias=False, device=param_device, dtype=lora_dtype
        )
        self.lora_up = nn.Linear(
            self.rank, self.out_features, bias=False, device=param_device, dtype=lora_dtype
        )
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.multiplier == 0.0:
            return base_out
        lora_x = self.dropout(x).to(dtype=self.lora_down.weight.dtype)
        delta = self.lora_up(self.lora_down(lora_x)) * (self.scale * self.multiplier)
        return base_out + delta.to(dtype=base_out.dtype)


def _set_submodule(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _get_submodule(root: nn.Module, path: str) -> nn.Module:
    cur = root
    for part in path.split("."):
        cur = getattr(cur, part)
    return cur


class Krea2LoRAAdapter:
    """Manages all LoRA modules injected into a Krea 2 SingleStreamDiT.

    Handles:
      - Discovering and wrapping all target nn.Linear layers (264 modules for
        full Krea 2 transformer LoRAs including blocks, txtfusion, txtmlp,
        tmlp, tproj, first, and last.linear).
      - Exact loading & verification from existing Kohya/ComfyUI safetensors.
      - Exporting updated safetensors with exact key layout and metadata.
      - Fast CPU-backed snapshots & context-managed weight swapping for SIFR
        EMA reference and optional frozen reference passes.
    """

    def __init__(
        self,
        transformer: nn.Module,
        modules: dict[str, LoRALinear],
        rank: int,
        alpha: float,
        source_metadata: dict[str, str] | None = None,
    ):
        self.transformer = transformer
        self.modules = modules  # module_name (e.g. "blocks.0.attn.wq") -> LoRALinear
        self.rank = rank
        self.alpha = alpha
        self.source_metadata = dict(source_metadata or {})

    @classmethod
    def target_linear_names(
        cls, transformer: nn.Module, transformer_only: bool = False
    ) -> list[str]:
        """Return sorted dotted names of all target nn.Linear layers in SingleStreamDiT."""
        names: list[str] = []
        for name, mod in transformer.named_modules():
            if isinstance(mod, nn.Linear):
                if transformer_only and not name.startswith("blocks."):
                    continue
                names.append(name)
            elif isinstance(mod, LoRALinear):
                if transformer_only and not name.startswith("blocks."):
                    continue
                names.append(name)
        return sorted(names)

    @classmethod
    def inject(
        cls,
        transformer: nn.Module,
        rank: int = 32,
        alpha: float = 32.0,
        lora_dtype: torch.dtype = torch.float32,
        dropout: float = 0.0,
        transformer_only: bool = False,
        target_names: list[str] | None = None,
    ) -> "Krea2LoRAAdapter":
        """Freeze transformer base weights and wrap target nn.Linear layers with LoRALinear."""
        transformer.requires_grad_(False)
        names = (
            list(target_names)
            if target_names is not None
            else cls.target_linear_names(transformer, transformer_only=transformer_only)
        )
        wrapped: dict[str, LoRALinear] = {}
        for name in names:
            sub = _get_submodule(transformer, name)
            if not isinstance(sub, nn.Linear):
                raise TypeError(f"Target module {name!r} is {type(sub).__name__}, expected nn.Linear")
            lora_mod = LoRALinear(
                sub, rank=rank, alpha=alpha, lora_dtype=lora_dtype, dropout=dropout
            )
            _set_submodule(transformer, name, lora_mod)
            wrapped[name] = lora_mod
        return cls(transformer=transformer, modules=wrapped, rank=rank, alpha=alpha)

    @classmethod
    def from_safetensors(
        cls,
        transformer: nn.Module,
        lora_path: str | Path,
        lora_dtype: torch.dtype = torch.float32,
        dropout: float = 0.0,
        strict: bool = True,
    ) -> "Krea2LoRAAdapter":
        """Inject LoRA modules matching the exact targets in an existing safetensors file and load weights."""
        lora_path = Path(lora_path)
        info = inspect_lora_safetensors(lora_path)
        all_linears = cls.target_linear_names(transformer, transformer_only=False)
        key_to_module = {module_name_to_lora_key(n): n for n in all_linears}

        matched_names: list[str] = []
        unknown_prefixes: list[str] = []
        for prefix in info["prefixes"]:
            if prefix in key_to_module:
                matched_names.append(key_to_module[prefix])
            else:
                unknown_prefixes.append(prefix)

        if strict and unknown_prefixes:
            raise KeyError(
                f"LoRA file {lora_path} contains {len(unknown_prefixes)} keys that do not match "
                f"any Linear in SingleStreamDiT: {unknown_prefixes[:5]}"
            )
        if not matched_names:
            raise RuntimeError(f"No LoRA keys in {lora_path} matched SingleStreamDiT")

        # Read rank and alpha from the file (supports per-module rank/alpha if they ever differ)
        transformer.requires_grad_(False)
        wrapped: dict[str, LoRALinear] = {}
        default_rank = info["ranks"][0] if info["ranks"] else 32
        default_alpha = float(info["metadata"].get("ss_network_alpha", default_rank))

        with safe_open(str(lora_path), framework="pt", device="cpu") as f:
            keys_set = set(f.keys())
            for name in matched_names:
                prefix = module_name_to_lora_key(name)
                down_w = f.get_tensor(f"{prefix}.lora_down.weight")
                up_w = f.get_tensor(f"{prefix}.lora_up.weight")
                alpha_key = f"{prefix}.alpha"
                alpha_val = float(f.get_tensor(alpha_key).item()) if alpha_key in keys_set else default_alpha
                rank_val = int(down_w.shape[0])

                sub = _get_submodule(transformer, name)
                if not isinstance(sub, nn.Linear):
                    raise TypeError(f"Module {name!r} is not nn.Linear")
                if down_w.shape[1] != sub.in_features or up_w.shape[0] != sub.out_features:
                    raise ValueError(
                        f"Shape mismatch for {name}: base=({sub.out_features}, {sub.in_features}), "
                        f"lora_down={tuple(down_w.shape)}, lora_up={tuple(up_w.shape)}"
                    )
                lora_mod = LoRALinear(
                    sub,
                    rank=rank_val,
                    alpha=alpha_val,
                    lora_dtype=lora_dtype,
                    dropout=dropout,
                )
                with torch.no_grad():
                    lora_mod.lora_down.weight.copy_(down_w.to(device=lora_mod.lora_down.weight.device, dtype=lora_dtype))
                    lora_mod.lora_up.weight.copy_(up_w.to(device=lora_mod.lora_up.weight.device, dtype=lora_dtype))
                _set_submodule(transformer, name, lora_mod)
                wrapped[name] = lora_mod

        return cls(
            transformer=transformer,
            modules=wrapped,
            rank=default_rank,
            alpha=default_alpha,
            source_metadata=info["metadata"],
        )

    def named_parameters(self) -> dict[str, nn.Parameter]:
        params: dict[str, nn.Parameter] = {}
        for name, mod in self.modules.items():
            params[f"{name}.lora_down.weight"] = mod.lora_down.weight
            params[f"{name}.lora_up.weight"] = mod.lora_up.weight
        return params

    def parameters(self) -> list[nn.Parameter]:
        return list(self.named_parameters().values())

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_multiplier(self, multiplier: float) -> None:
        for mod in self.modules.values():
            mod.multiplier = float(multiplier)

    @torch.no_grad()
    def snapshot(self) -> dict[str, torch.Tensor]:
        """Return a detached CPU copy of all LoRA weights."""
        return {
            name: param.detach().to(device="cpu", copy=True)
            for name, param in self.named_parameters().items()
        }

    @torch.no_grad()
    def load_snapshot(self, weights: Mapping[str, torch.Tensor]) -> None:
        """Copy a CPU/GPU snapshot into the live LoRA parameters in-place."""
        params = self.named_parameters()
        if set(weights.keys()) != set(params.keys()):
            missing = set(params.keys()) - set(weights.keys())
            extra = set(weights.keys()) - set(params.keys())
            raise KeyError(
                f"Snapshot key mismatch: {len(missing)} missing, {len(extra)} extra"
            )
        for name, param in params.items():
            param.copy_(weights[name].to(device=param.device, dtype=param.dtype))

    @contextmanager
    def use_weights(self, weights: Mapping[str, torch.Tensor]) -> Iterator[None]:
        """Temporarily swap live LoRA parameters to ``weights`` (e.g. EMA or frozen ref)."""
        live = self.snapshot()
        try:
            self.load_snapshot(weights)
            yield
        finally:
            self.load_snapshot(live)

    def to_safetensors_dict(
        self,
        dtype: torch.dtype = torch.bfloat16,
        weights: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Build a Kohya/ComfyUI-compatible state dict for saving."""
        tensors: dict[str, torch.Tensor] = {}
        for name, mod in self.modules.items():
            prefix = module_name_to_lora_key(name)
            if weights is None:
                down = mod.lora_down.weight.detach()
                up = mod.lora_up.weight.detach()
            else:
                down = weights[f"{name}.lora_down.weight"].detach()
                up = weights[f"{name}.lora_up.weight"].detach()
            tensors[f"{prefix}.lora_down.weight"] = down.to(device="cpu", dtype=dtype).contiguous()
            tensors[f"{prefix}.lora_up.weight"] = up.to(device="cpu", dtype=dtype).contiguous()
            tensors[f"{prefix}.alpha"] = torch.tensor(mod.alpha, dtype=dtype)
        return tensors

    def save_safetensors(
        self,
        output_path: str | Path,
        dtype: torch.dtype = torch.bfloat16,
        weights: Mapping[str, torch.Tensor] | None = None,
        extra_metadata: dict[str, str] | None = None,
    ) -> Path:
        """Atomically save LoRA weights in ComfyUI/Kohya safetensors format."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tensors = self.to_safetensors_dict(dtype=dtype, weights=weights)
        meta = dict(self.source_metadata)
        meta.update(
            {
                "ss_base_model_version": "krea2",
                "ss_network_dim": str(self.rank),
                "ss_network_alpha": str(self.alpha),
                "modelspec.date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
                "sifr.framework": "sifr_krea2",
            }
        )
        if extra_metadata:
            meta.update({str(k): str(v) for k, v in extra_metadata.items()})
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        save_file(tensors, str(tmp_path), metadata=meta)
        tmp_path.replace(output_path)
        return output_path
