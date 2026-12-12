"""Experimental weight-only INT8 storage for frozen transformer blocks."""

import torch
from torch import nn
from torch.nn import functional as F


class _FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, packed, scale, bias):
        # Save only the compressed weights. Ordinary linear autograd would retain
        # every dequantized matrix until the backward pass.
        ctx.save_for_backward(packed, scale)
        return F.linear(x, packed.to(x.dtype) * scale.to(x.dtype), bias)

    @staticmethod
    def backward(ctx, grad_output):
        packed, scale = ctx.saved_tensors
        weight = packed.to(grad_output.dtype) * scale.to(grad_output.dtype)
        return grad_output @ weight, None, None, None


class FrozenInt8Linear(nn.Module):
    """Symmetric quantization with one scale per output channel."""

    def __init__(self, layer: nn.Linear):
        super().__init__()
        if any(p.requires_grad for p in layer.parameters()):
            raise ValueError("INT8 conversion requires a frozen linear layer")
        weight = layer.weight.detach().float()
        peak = weight.abs().amax(dim=1, keepdim=True)
        scale = torch.where(peak == 0, 1.0, peak / 127)
        packed = (weight / scale).round().clamp_(-127, 127).to(torch.int8)
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", layer.bias.detach() if layer.bias is not None else None)

    def forward(self, x):
        return _FrozenLinear.apply(x, self.packed, self.scale, self.bias)


def quantize_frozen_linears(module: nn.Module) -> int:
    """Replace frozen projections in place after LoRA injection, before GPU transfer."""
    count = 0
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            if not any(p.requires_grad for p in child.parameters()):
                setattr(module, name, FrozenInt8Linear(child))
                count += 1
        else:
            count += quantize_frozen_linears(child)
    return count
