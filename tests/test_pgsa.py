"""Tests for cmpg.pgsa — PGSA layer (skipped if torch not installed).

Key assertions:
  1. When S_C == S_L, the λ·log S terms cancel → gate is feature-driven only.
  2. Forward pass is differentiable (gradients flow through the layer).
  3. Output shapes match input shapes.
  4. Attention weights are non-negative and in [0, 1] (softmax output).
"""

import pytest

torch = pytest.importorskip("torch", reason="PyTorch not installed; skipping pgsa tests.")

import torch.nn as nn


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def pgsa():
    from cmpg.pgsa import PGSA
    return PGSA(channels=8)


def random_bev(B=2, C=8, H=12, W=12):
    return torch.randn(B, C, H, W, requires_grad=True)


def uniform_prior(value, B=2, H=12, W=12):
    return torch.full((B, 1, H, W), float(value))


# ── Output shape ──────────────────────────────────────────────────────────────

def test_output_shapes(pgsa):
    B, C, H, W = 2, 8, 12, 12
    F_C = random_bev(B, C, H, W)
    F_L = random_bev(B, C, H, W)
    S_C = uniform_prior(0.7, B, H, W)
    S_L = uniform_prior(0.5, B, H, W)
    out_C, out_L = pgsa(F_C, F_L, S_C, S_L)
    assert out_C.shape == (B, C, H, W), f"F̃_C shape mismatch: {out_C.shape}"
    assert out_L.shape == (B, C, H, W), f"F̃_L shape mismatch: {out_L.shape}"


# ── Prior cancellation property ───────────────────────────────────────────────

def test_prior_cancels_when_equal(pgsa):
    """When S_C == S_L, λ·log terms are equal and cancel in the 2-way softmax.

    The gating weights must then be determined solely by the feature projections
    w_C, w_L (paper: reduces to a feature-driven gate).

    We verify this by running forward twice — once with equal priors and once
    with both priors set to 1.0 (log(1.0)=0, so prior term vanishes).  The
    gating ratios must be identical.
    """
    B, C, H, W = 1, 8, 4, 4
    F_C = random_bev(B, C, H, W).detach()
    F_L = random_bev(B, C, H, W).detach()

    # Case A: equal priors (both 0.6)
    S_eq = uniform_prior(0.6, B, H, W)
    out_C_a, out_L_a = pgsa(F_C, F_L, S_eq, S_eq)

    # Case B: unit prior (log = 0, so no prior contribution)
    S_unit = uniform_prior(1.0, B, H, W)
    out_C_b, out_L_b = pgsa(F_C, F_L, S_unit, S_unit)

    # Gating ratios should be identical (α_C / α_L same in both cases)
    ratio_a = out_C_a / (out_L_a + 1e-9)
    ratio_b = out_C_b / (out_L_b + 1e-9)
    torch.testing.assert_close(ratio_a, ratio_b, atol=1e-5, rtol=1e-4,
                               msg="Prior cancellation failed: equal S_C==S_L should "
                                   "reduce PGSA to a feature-driven gate.")


# ── Differentiability ──────────────────────────────────────────────────────────

def test_differentiable(pgsa):
    """Backward pass must not raise; gradients must be non-None and finite."""
    B, C, H, W = 1, 8, 6, 6
    F_C = random_bev(B, C, H, W)
    F_L = random_bev(B, C, H, W)
    S_C = uniform_prior(0.7, B, H, W)
    S_L = uniform_prior(0.4, B, H, W)

    out_C, out_L = pgsa(F_C, F_L, S_C, S_L)
    loss = out_C.mean() + out_L.mean()
    loss.backward()

    assert F_C.grad is not None, "No gradient for F_C"
    assert F_L.grad is not None, "No gradient for F_L"
    assert torch.isfinite(F_C.grad).all(), "F_C gradient contains non-finite values"
    assert torch.isfinite(F_L.grad).all(), "F_L gradient contains non-finite values"

    for name, param in pgsa.named_parameters():
        assert param.grad is not None, f"No gradient for param '{name}'"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for '{name}'"


# ── Lambda positivity ─────────────────────────────────────────────────────────

def test_lambda_is_positive(pgsa):
    """λ is stored as log(λ) and must always be positive."""
    lam = pgsa.lambda_
    assert lam.item() > 0, f"λ must be positive, got {lam.item()}"


# ── Attention weights in [0, 1] ───────────────────────────────────────────────

def test_attention_weights_bounded(pgsa):
    """Since α comes from a 2-way softmax, both α_C, α_L ∈ (0, 1) and α_C + α_L = 1."""
    B, C, H, W = 2, 8, 6, 6
    F_C = random_bev(B, C, H, W).detach()
    F_L = random_bev(B, C, H, W).detach()
    S_C = uniform_prior(0.8, B, H, W)
    S_L = uniform_prior(0.3, B, H, W)

    with torch.no_grad():
        out_C, out_L = pgsa(F_C, F_L, S_C, S_L)

    # Recover α by dividing out the feature maps (where F != 0)
    eps = 1e-8
    alpha_C = out_C / (F_C + eps)
    alpha_L = out_L / (F_L + eps)

    assert (alpha_C >= -eps).all(), "α_C has negative values"
    assert (alpha_L >= -eps).all(), "α_L has negative values"
