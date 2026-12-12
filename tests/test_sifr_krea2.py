"""Comprehensive unit and integration tests for standalone sifr_krea2."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from safetensors import safe_open

from sifr_krea2.models.lora import (
    Krea2LoRAAdapter,
    file_sha256,
    inspect_lora_safetensors,
    module_name_to_lora_key,
)
from sifr_krea2.models.mmdit import KREA2_MMDIT_CONFIG, SingleMMDiTConfig, SingleStreamDiT
from sifr_krea2.models.sampler import Krea2Sampler, krea2_timesteps, pad_text_features, predict_velocity
from sifr_krea2.rewards.base import RewardOutput, RewardScorer
from sifr_krea2.rewards.photorealism import NaturalImageStatsScorer
from sifr_krea2.sifr.config import SIFRRunConfig, load_config
from sifr_krea2.sifr.objective import (
    LagrangeDriftController,
    compute_multi_reward_advantages,
    compute_signed_advantages,
    sample_flow_batch,
    sifr_lagrangian_loss,
    update_ema_weights,
    velocity_mse,
)
from sifr_krea2.sifr.trainer import SIFRTrainer

REPO_ROOT = Path(__file__).resolve().parent.parent
SEED_LORA = REPO_ROOT / "krea2_SIFR_41500.safetensors"
EXPECTED_SEED_SHA = "4ce3a21f2dd52c2fbe2bd794714d0141f0ec65b2970de343d70b2b72bfa795ef"


def _tiny_mmdit_config() -> SingleMMDiTConfig:
    """Compact SingleStreamDiT config (same architecture, fast on CPU)."""
    return SingleMMDiTConfig(
        features=64,
        tdim=32,
        txtdim=32,
        heads=4,
        kvheads=2,
        multiplier=2,
        layers=2,
        patch=2,
        channels=4,
        txtheads=2,
        txtkvheads=2,
        txtlayers=2,
    )


class _DeterministicLatentRewardScorer(RewardScorer):
    """Deterministic reward scorer for integration tests."""

    def __init__(self):
        self.calls = 0

    def score(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        round_dir: Path | None = None,
        manifest: dict | None = None,
    ) -> RewardOutput:
        self.calls += 1
        # Assign distinct within-group scores so signed advantages are non-zero
        scores = [float((i % 4) + 1) + 0.1 * self.calls for i in range(len(images))]
        return RewardOutput(
            scores=scores,
            components={"realism": scores, "quality": [s * 0.5 for s in scores]},
            weights={"realism": 1.0, "quality": 0.5},
        )


def test_zero_ai_toolkit_imports():
    """Ensure sifr_krea2 has zero imports from ai-toolkit."""
    forbidden = {"toolkit", "extensions_built_in", "ai_toolkit"}
    pkg_dir = REPO_ROOT / "sifr_krea2"
    for py_file in pkg_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{py_file} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{py_file} imports forbidden {node.module}"


@pytest.mark.skipif(not SEED_LORA.is_file(), reason="Seed LoRA file not present")
def test_seed_lora_exact_krea2_compatibility_and_roundtrip(tmp_path: Path):
    """Verify the published checkpoint loads into Krea 2 SingleStreamDiT and round-trips."""
    assert file_sha256(SEED_LORA) == EXPECTED_SEED_SHA
    info = inspect_lora_safetensors(SEED_LORA)
    assert info["num_modules"] == 264
    assert info["num_tensors"] == 792
    assert info["ranks"] == [32]
    assert info["metadata"].get("ss_base_model_version") == "krea2"

    # Build full 12B Krea 2 SingleStreamDiT on meta device (zero RAM)
    with torch.device("meta"):
        model = SingleStreamDiT(SingleMMDiTConfig(**KREA2_MMDIT_CONFIG))

    adapter = Krea2LoRAAdapter.from_safetensors(
        model, SEED_LORA, lora_dtype=torch.float32, strict=True
    )
    assert len(adapter.modules) == 264
    assert adapter.rank == 32
    assert adapter.alpha == 32.0

    # Export back to safetensors in bf16 and verify every single key and tensor matches
    exported = adapter.save_safetensors(tmp_path / "roundtrip.safetensors", dtype=torch.bfloat16)
    with (
        safe_open(str(SEED_LORA), framework="pt", device="cpu") as orig,
        safe_open(str(exported), framework="pt", device="cpu") as saved,
    ):
        orig_keys = set(orig.keys())
        saved_keys = set(saved.keys())
        assert orig_keys == saved_keys
        for k in sorted(orig_keys):
            t_orig = orig.get_tensor(k)
            t_saved = saved.get_tensor(k)
            assert t_orig.shape == t_saved.shape, f"Shape mismatch at {k}"
            assert torch.allclose(t_orig.float(), t_saved.float(), atol=1e-2, rtol=1e-2), (
                f"Value mismatch at {k}"
            )


def test_signed_advantages_eq4():
    """Verify Eq. (4) group normalization and zero signal on tied groups."""
    rewards = [1.0, 2.0, 4.0, 5.0, 3.0, 3.0, 3.0, 3.0]
    adv = compute_signed_advantages(rewards, group_size=4, eps=1e-6)
    # Group 1: mean=3.0, std=sqrt(2.5)
    assert abs(adv[:4].mean().item()) < 1e-6
    assert adv[0] < 0 and adv[1] < 0 and adv[2] > 0 and adv[3] > 0
    # Group 2: all tied -> identically 0
    assert torch.allclose(adv[4:], torch.zeros(4))


def test_multi_reward_advantages_scale_invariance():
    """Per-component normalization prevents a large-scale reward from drowning out smaller ones."""
    comp = {
        "pickscore": [20.0, 22.0, 24.0, 26.0],  # scale ~20
        "clip_realism": [0.06, 0.04, 0.02, 0.00],  # scale ~0.05, opposite ordering
    }
    adv = compute_multi_reward_advantages(
        comp, weights={"pickscore": 1.0, "clip_realism": 1.0}, group_size=4, normalize_per_component=True
    )
    # Equal weight, exact opposite standardized vectors -> cancel to ~0
    assert torch.allclose(adv, torch.zeros(4), atol=1e-4)


def test_sifr_lagrangian_proposition2_analytic_minimizer():
    """Verify Proposition 2: minimizing L(v, lam) yields v_lam = (A*v_target + lam*v_ref) / (A + lam)."""
    torch.manual_seed(0)
    v_target = torch.randn(4, 2, 4, 4)
    v_ref = torch.randn(4, 2, 4, 4)
    # Choose A + lam > 0 everywhere so the conditional quadratic is strictly convex
    adv = torch.tensor([-0.5, 0.5, -0.8, 0.8])
    lam = 1.5
    v_pred = torch.zeros_like(v_target, requires_grad=True)
    opt = torch.optim.LBFGS(
        [v_pred],
        lr=1.0,
        max_iter=100,
        tolerance_grad=1e-12,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        loss, _, _, _ = sifr_lagrangian_loss(v_pred, v_target, v_ref, adv, lam)
        loss.backward()
        return loss

    for _ in range(5):
        opt.step(closure)
    a = adv.view(-1, 1, 1, 1)
    expected = (a * v_target + lam * v_ref) / (a + lam)
    assert torch.allclose(v_pred.detach(), expected, atol=1e-3)

    # Also verify exact stationarity: grad_v L(expected, lam) == 0
    v_star = expected.clone().requires_grad_(True)
    loss_star, _, _, _ = sifr_lagrangian_loss(v_star, v_target, v_ref, adv, lam)
    loss_star.backward()
    assert torch.allclose(v_star.grad, torch.zeros_like(v_star), atol=1e-6)


def test_lagrange_drift_controller_eq9():
    """Verify Eq. (9) log-space feedback update increases lambda above budget and decreases below."""
    ctrl = LagrangeDriftController(
        budget_ratio=0.01,
        lambda_init=0.1,
        lambda_min=0.001,
        lambda_max=10.0,
        lambda_rate=0.2,
        drift_ema_decay=0.5,
    )
    budget = ctrl.calibrate_budget(baseline_rf_loss=2.0)
    assert math.isclose(budget, 0.02)

    # Drift > budget -> lambda increases by exp(0.2 * min(1, 3 - 1)) = exp(0.2)
    stats_hi = ctrl.step(measured_drift=0.06)
    assert math.isclose(stats_hi["lambda"], 0.1 * math.exp(0.2), rel_tol=1e-6)

    # Very low drift -> D_ema drops below budget -> lambda decreases
    for _ in range(10):
        stats_lo = ctrl.step(measured_drift=0.0)
    assert stats_lo["lambda"] < stats_hi["lambda"]
    assert ctrl.lambda_min <= stats_lo["lambda"] <= ctrl.lambda_max

    # State dict round-trip
    state = ctrl.state_dict()
    ctrl2 = LagrangeDriftController()
    ctrl2.load_state_dict(state)
    assert ctrl2.budget == ctrl.budget
    assert ctrl2.multiplier == ctrl.multiplier
    assert ctrl2.drift_ema == ctrl.drift_ema


def test_ema_reference_update():
    live = {"w": torch.tensor([2.0, 4.0])}
    ref = {"w": torch.tensor([0.0, 0.0])}
    update_ema_weights(ref, live, decay=0.5)
    assert torch.allclose(ref["w"], torch.tensor([1.0, 2.0]))


def test_natural_image_stats_scorer():
    scorer = NaturalImageStatsScorer()
    # Natural-looking mid-tone textured image vs flat clipped white image
    rng = torch.Generator().manual_seed(0)
    natural_arr = (torch.rand((64, 64, 3), generator=rng) * 180 + 35).to(torch.uint8).numpy()
    clipped_arr = torch.full((64, 64, 3), 255, dtype=torch.uint8).numpy()
    out = scorer.score(
        [Image.fromarray(natural_arr), Image.fromarray(clipped_arr)],
        ["a photo", "a photo"],
    )
    assert out.scores[0] > out.scores[1]


def test_yaml_config_loads_cleanly():
    cfg = load_config(REPO_ROOT / "configs" / "krea2_photorealism_sifr.yaml")
    assert cfg.model.pretrained_lora_path == SEED_LORA.name
    assert cfg.sifr.reference_decay == 0.5
    assert cfg.sifr.frozen_ref_enabled is True


@pytest.mark.parametrize("field", ["rollout.batch_size", "sifr.batch_size", "sifr.gradient_accumulation"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_batch_settings(field, value):
    cfg = SIFRRunConfig(prompts=["portrait"])
    section, key = field.split(".")
    setattr(getattr(cfg, section), key, value)
    with pytest.raises(ValueError, match=field):
        cfg.validate()


def _tiny_trainer(tmp_path: Path, frozen: bool = True) -> SIFRTrainer:
    torch.manual_seed(123)
    mcfg = _tiny_mmdit_config()
    model = SingleStreamDiT(mcfg).eval()
    lora = Krea2LoRAAdapter.inject(model, rank=4, alpha=4.0, lora_dtype=torch.float32)

    # Give lora_up tiny non-zero init so initial predictions differ from zero-LoRA
    with torch.no_grad():
        for p in lora.parameters():
            p.normal_(0.0, 0.02)

    sampler = Krea2Sampler(transformer=model, vae=None, vae_scale_factor=8)
    scorer = _DeterministicLatentRewardScorer()

    cfg = SIFRRunConfig(
        run_name="trainer_resume",
        output_dir=str(tmp_path),
        device="cpu",
        seed=7,
        save_every_rounds=1,
        save_dtype="fp32",
        prompts=["portrait outdoor", "portrait indoor"],
    )
    cfg.model.dtype = "fp32"
    cfg.model.lora_dtype = "fp32"
    cfg.rollout.width = 32
    cfg.rollout.height = 32
    cfg.rollout.steps = 3
    cfg.rollout.guidance_scale = 1.0
    cfg.rollout.samples_per_prompt = 4
    cfg.rollout.batch_size = 2
    cfg.sifr.num_rounds = 2
    cfg.sifr.steps_per_round = 3
    cfg.sifr.batch_size = 2
    cfg.sifr.learning_rate = 1e-2
    cfg.sifr.optimizer = "adamw"
    cfg.sifr.frozen_ref_enabled = frozen

    # Two prompts with different sequence lengths -> tests padding & masking too
    prompt_embeds = [
        torch.randn(5, mcfg.txtlayers * mcfg.txtdim),
        torch.randn(7, mcfg.txtlayers * mcfg.txtdim),
    ]

    return SIFRTrainer(
        config=cfg,
        transformer=model,
        lora=lora,
        sampler=sampler,
        reward_scorer=scorer,
        prompt_embeds=prompt_embeds,
        vae=None,
    )


def test_uneven_accumulation_matches_full_batch(tmp_path, monkeypatch):
    # Hold the noise and timestep fixed across partitions of the same eight rollouts.
    def fixed_flow(clean, **kwargs):
        return clean * 0.5, torch.full((len(clean),), 0.5), -clean

    monkeypatch.setattr("sifr_krea2.sifr.trainer.sample_flow_batch", fixed_flow)

    def update(batch_size, accumulation):
        trainer = _tiny_trainer(tmp_path / str(batch_size), frozen=False)
        cfg = trainer.config.sifr
        cfg.batch_size = batch_size
        cfg.gradient_accumulation = accumulation
        cfg.steps_per_round = 1
        cfg.max_grad_norm = 0
        # SGD exposes differences in gradient magnitude on the very first update.
        trainer.optimizer = torch.optim.SGD(trainer.lora.parameters(), lr=0.1)
        record = trainer.run_round(0)
        assert record["frozen_drift"] is None
        return record["mean_loss"], trainer.lora.snapshot()

    loss, weights = update(8, 1)
    split_loss, split_weights = update(3, 3)  # 3 + 3 + 2
    assert split_loss == pytest.approx(loss, abs=1e-6)
    for name, param in weights.items():
        torch.testing.assert_close(split_weights[name], param, atol=1e-7, rtol=1e-5)


def test_end_to_end_sifr_trainer_and_resume(tmp_path: Path):
    """End-to-end standalone SIFR training, LoRA export, and crash-safe resume on tiny SingleStreamDiT."""
    trainer = _tiny_trainer(tmp_path)
    cfg, lora = trainer.config, trainer.lora
    initial_snapshot = lora.snapshot()
    with patch.object(trainer, "_predict_batch", wraps=trainer._predict_batch) as predict:
        history = trainer.train()
    # Four probe batches and three training batches. Round zero shares both references,
    # then round one uses separate references. Both need only one live pass.
    assert predict.call_count == (4 + 3) * (2 + 3)
    assert history[0]["ema_drift"] == history[0]["frozen_drift"]
    assert history[1]["ema_drift"] != history[1]["frozen_drift"]
    assert len(history) == 2
    assert trainer.completed_rounds == 2
    assert trainer.global_step == 6

    # Verify finite metrics, calibrated budget, and non-zero parameter movement
    for rec in history:
        assert math.isfinite(rec["mean_loss"])
        assert math.isfinite(rec["ema_drift"])
        assert rec["ema_budget"] > 0.0
        assert rec["frozen_drift"] is not None and math.isfinite(rec["frozen_drift"])
        assert rec["exported_lora"] is not None and Path(rec["exported_lora"]).is_file()

    final_snapshot = lora.snapshot()
    max_delta = max(
        (final_snapshot[k] - initial_snapshot[k]).abs().max().item()
        for k in initial_snapshot
    )
    assert max_delta > 1e-5, "LoRA weights should have updated during SIFR training"

    # Verify frozen reference stayed strictly equal to initial snapshot
    for k in initial_snapshot:
        assert torch.equal(trainer.frozen_reference[k], initial_snapshot[k])

    # Verify exported safetensors loads cleanly into a fresh SingleStreamDiT
    fresh_model = SingleStreamDiT(_tiny_mmdit_config()).eval()
    reloaded = Krea2LoRAAdapter.from_safetensors(
        fresh_model, history[-1]["exported_lora"], lora_dtype=torch.float32, strict=True
    )
    assert len(reloaded.modules) == len(lora.modules)

    # Verify crash-safe resume for round 3
    cfg.sifr.num_rounds = 3
    resumed = SIFRTrainer(
        config=cfg,
        transformer=trainer.transformer,
        lora=lora,
        sampler=trainer.sampler,
        reward_scorer=trainer.reward_scorer,
        prompt_embeds=trainer.prompt_embeds,
        vae=None,
    )
    assert resumed.completed_rounds == 2
    assert resumed.global_step == 6
    resumed_hist = resumed.train()
    assert len(resumed_hist) == 1
    assert resumed.completed_rounds == 3
    assert resumed.global_step == 9

def test_int8_input_gradient_and_zero_rows():
    from sifr_krea2.models.int8 import FrozenInt8Linear

    layer = torch.nn.Linear(16, 8).requires_grad_(False)
    layer.weight[0].zero_()
    packed = FrozenInt8Linear(layer)
    assert packed.packed.dtype == torch.int8
    x = torch.randn(2, 3, 16, requires_grad=True)
    y = packed(x)
    weight = packed.packed.float() * packed.scale
    assert (weight - layer.weight).abs().max() < 0.0011
    torch.testing.assert_close(y, torch.nn.functional.linear(x, weight, layer.bias))
    dy = torch.randn_like(y)
    y.backward(dy)
    torch.testing.assert_close(x.grad, dy @ weight)


def test_int8_bundle_training(tmp_path):
    from sifr_krea2.models.bundle import Krea2ModelBundle
    from sifr_krea2.models.int8 import FrozenInt8Linear

    cfg = _tiny_mmdit_config()
    model = SingleStreamDiT(cfg)
    with patch.object(SingleStreamDiT, "from_safetensors", return_value=model):
        bundle = Krea2ModelBundle.load(
            base_model_path=__file__, device="cpu", dtype=torch.float32,
            load_text_encoder=False, load_vae=False, experimental_int8=True,
            lora_rank=4, lora_alpha=4,
        )
    assert any(isinstance(m, FrozenInt8Linear) for m in model.blocks.modules())
    assert all(p.requires_grad and p.dtype == torch.float32 for p in bundle.lora.parameters())
    initial = bundle.lora.snapshot()
    settings = _tiny_trainer(tmp_path)
    settings.config.model.experimental_int8 = True
    settings.config.sifr.steps_per_round = 1
    trainer = SIFRTrainer(
        settings.config, model, bundle.lora, bundle.sampler,
        settings.reward_scorer, settings.prompt_embeds,
    )
    record = trainer.run_round(0)
    assert math.isfinite(record["mean_loss"])
    assert any(not torch.equal(initial[k], v) for k, v in bundle.lora.snapshot().items())
    with safe_open(record["exported_lora"], framework="pt") as f:
        assert f.metadata()["sifr.experimental_int8"] == "true"
    trainer._maybe_resume()
    assert trainer.completed_rounds == 1
    settings.config.model.experimental_int8 = False
    with pytest.raises(ValueError, match="INT8 mode"):
        trainer._maybe_resume()
