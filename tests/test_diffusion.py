import pytest
import torch

from conftest import DIFFUSION, tiny_dit_cfg
from sc_elt.diffusion import ClassifierFreeGuidance, DDIMSampler, FixedLoops, build_diffusion, build_sampler
from sc_elt.models import build_model


@pytest.fixture
def diffusion():
    return build_diffusion({"diffusion": DIFFUSION})


@pytest.fixture
def model():
    m = build_model(tiny_dit_cfg("looped_dit"))
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.02)
    return m.eval()


def test_q_sample_matches_closed_form(diffusion):
    x0, noise, t = torch.randn(2, 16, 4), torch.randn(2, 16, 4), torch.tensor([0, 999])
    a = diffusion.alphas_cumprod[t].view(-1, 1, 1)
    assert torch.allclose(diffusion.q_sample(x0, t, noise), a.sqrt() * x0 + (1 - a).sqrt() * noise)


@pytest.mark.parametrize("schedule", ["linear", "cosine"])
def test_schedules_are_valid(schedule):
    d = build_diffusion({"diffusion": {**DIFFUSION, "schedule": schedule}})
    assert d.betas.shape == (1000,) and (d.betas > 0).all() and (d.betas < 1).all()


@pytest.mark.parametrize("name", ["ddim", "ddpm"])
def test_samplers_produce_latents(diffusion, model, name):
    x = build_sampler(name, diffusion).sample(model, (2, 16, 4), num_steps=4)
    assert x.shape == (2, 16, 4) and torch.isfinite(x).all()


def test_ddim_eta0_is_deterministic(diffusion, model):
    sampler = DDIMSampler(diffusion, eta=0.0)
    torch.manual_seed(1)
    a = sampler.sample(model, (2, 16, 4), num_steps=5)
    torch.manual_seed(1)
    b = sampler.sample(model, (2, 16, 4), num_steps=5)
    assert torch.equal(a, b)


def test_guidance_scale_one_is_conditional_prediction(model):
    z, t, y = torch.randn(2, 16, 4), torch.tensor([5, 6]), torch.tensor([1, 2])
    with torch.no_grad():
        assert torch.allclose(ClassifierFreeGuidance(model, 1.0)(z, t, y).eps, model(z, t, y).eps, atol=1e-6)


def test_wrappers_compose(model):
    """FixedLoops inside ClassifierFreeGuidance: two calls, each with the requested loop count."""
    z, t, y = torch.randn(1, 16, 4), torch.tensor([5]), torch.tensor([3])
    with torch.no_grad():
        out = ClassifierFreeGuidance(FixedLoops(model, 2), 3.0)(z, t, y)
        cond, uncond = model(z, t, y, loops=2).eps, model(z, t, None, loops=2).eps
    assert torch.allclose(out.eps, uncond + 3.0 * (cond - uncond), atol=1e-6)
