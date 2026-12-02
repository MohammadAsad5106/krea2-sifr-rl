import torch
import comfy.sample
from nodes import KSampler


class SeededBatchSampler(KSampler):
    """Euler sampling with the same independent initial noise as each singleton request."""

    def sample(self, model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise=1.0):
        if sampler_name != "euler":
            raise ValueError("This independent-seed batching path supports deterministic Euler sampling")
        latent = comfy.sample.fix_empty_latent_channels(model, latent_image["samples"],
                    latent_image.get("downscale_ratio_spacial"), latent_image.get("downscale_ratio_temporal"))
        noise = torch.cat([comfy.sample.prepare_noise(row, seed + i) for i, row in enumerate(latent.split(1))])
        result = comfy.sample.sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative,
                                    latent, denoise=denoise, seed=seed)
        return ({"samples": result},)


NODE_CLASS_MAPPINGS = {"SeededBatchSampler": SeededBatchSampler}
