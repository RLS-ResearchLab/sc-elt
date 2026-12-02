import json
from pathlib import Path

import pytest
import torch

from conftest import DIFFUSION, tiny_dit_cfg, tiny_vae_cfg
from sc_elt.models import DiT, DiTOutput, LoopedDiT, build_model
from sc_elt.models.layers import ATTENTIONS, AttentionConfig, MultiHeadAttention, RoPEAttention, patchify, unpatchify


def randomize(model):
    """Zero-initialised layers (adaLN-Zero) make outputs trivially equal; use random weights instead."""
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return model.eval()


def test_patchify_roundtrip():
    x = torch.randn(2, 3, 32, 16)
    tokens = patchify(x, 8)
    assert tokens.shape == (2, 8, 3 * 64)
    assert torch.equal(unpatchify(tokens, 8, 3, 32, 16), x)


def test_attention_registry_polymorphism():
    cfg = AttentionConfig(d_model=32, n_heads=4, attention_type="rope", grid_h=2, grid_w=2)
    assert isinstance(ATTENTIONS.build("rope", cfg), RoPEAttention)
    assert type(ATTENTIONS.build("mha", cfg)) is MultiHeadAttention
    assert RoPEAttention.encodes_position and not MultiHeadAttention.encodes_position


@pytest.mark.parametrize("attention", ["rope", "mha"])
def test_vae_shapes(attention):
    vae = build_model(tiny_vae_cfg(attention))
    out = vae(torch.randn(2, 3, 32, 32))
    assert out["recon"].shape == (2, 3, 32, 32)
    assert out["mu"].shape == out["logvar"].shape == (2, 16, 4)


@pytest.mark.parametrize("attention", ["rope", "mha"])
def test_dit_returns_dit_output(attention):
    model = build_model(tiny_dit_cfg("dit", attention))
    out = model(torch.randn(3, 16, 4), torch.tensor([0, 10, 999]), torch.tensor([1, 2, 3]))
    assert isinstance(model, DiT) and isinstance(out, DiTOutput)
    assert out.eps.shape == (3, 16, 4) and out.var is None and out.intermediate == {}


def test_dit_rejects_loops():
    model = build_model(tiny_dit_cfg("dit"))
    with pytest.raises(ValueError):
        model(torch.randn(1, 16, 4), torch.tensor([5]), loops=2)


def test_learn_sigma_splits_output():
    cfg = tiny_dit_cfg("dit")
    cfg["diffusion"]["learn_sigma"] = True
    out = randomize(build_model(cfg))(torch.randn(2, 16, 4), torch.tensor([3, 4]))
    assert out.eps.shape == out.var.shape == (2, 16, 4)


def test_looped_dit_loops_and_readout():
    model = randomize(build_model(tiny_dit_cfg("looped_dit")))
    assert isinstance(model, LoopedDiT) and model.loop_steps == 4
    z, t, y = torch.randn(2, 16, 4), torch.tensor([10, 500]), torch.tensor([0, 1])
    with torch.no_grad():
        full = model(z, t, y, readout={1, 2, 3, 4})
        # The final loop is never an "intermediate" readout; it is the main output.
        assert set(full.intermediate) == {1, 2, 3}
        # Reading out loop k equals running the model with exactly k loops.
        for k in (1, 2, 3):
            assert torch.allclose(full.intermediate[k], model(z, t, y, loops=k).eps, atol=1e-6)
        assert torch.allclose(full.eps, model(z, t, y).eps)


def test_loop_steps_configurable():
    assert build_model(tiny_dit_cfg("looped_dit", loop_steps=2)).loop_steps == 2


@pytest.mark.slow
def test_state_dict_matches_trained_checkpoints():
    """Parameter names and shapes must match checkpoints trained before the refactor."""
    reference = json.loads((Path(__file__).parent / "data" / "state_dict_reference.json").read_text())
    block = {
        "latent_dim": 4,
        "mlp_ratio": 4.0,
        "grid_h": 32,
        "grid_w": 32,
        "num_classes": 1000,
        "cfg_dropout": 0.1,
        "dropout": 0.0,
    }
    vae = {"patch_size": 8, "in_channels": 3, "latent_dim": 4, "attention_type": "rope"}
    configs = {
        "vae_L": {"model": {"name": "vae", "variant": "L", "vae": vae}, "data": {"image_size": 256}},
        "dit_B": {
            "model": {"name": "dit", "variant": "DiT-B", "attention": {"type": "rope"}, "dit": block},
            "diffusion": DIFFUSION,
        },
        "looped_dit_B": {
            "model": {"name": "looped_dit", "variant": "Looped-DiT-B", "attention": {"type": "rope"}, "dit": block},
            "diffusion": DIFFUSION,
        },
    }
    for name, cfg in configs.items():
        shapes = {k: list(v.shape) for k, v in build_model(cfg).state_dict().items()}
        assert shapes == reference[name], name
