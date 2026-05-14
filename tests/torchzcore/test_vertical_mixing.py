from __future__ import annotations

import torch

from torchzcore import (
    masked_implicit_vertical_diffusion,
    masked_vertical_diffusion,
    masked_vertical_laplacian,
)


def test_masked_vertical_diffusion_matches_scalar_laplacian():
    torch.manual_seed(771)
    q = torch.randn((4, 3, 5), dtype=torch.float64)
    h = 2.0 + torch.rand_like(q)
    wet = torch.ones_like(q)
    scalar_k = torch.tensor(3.0e-2, dtype=q.dtype)
    k_interface = scalar_k * torch.ones((q.shape[0] + 1, q.shape[1], q.shape[2]), dtype=q.dtype)

    actual = masked_vertical_diffusion(q, h, wet, k_interface, h_eps=1.0e-6)
    expected = scalar_k * masked_vertical_laplacian(q, h, wet, h_eps=1.0e-6)

    torch.testing.assert_close(actual, expected)


def test_masked_vertical_diffusion_zero_coefficients_give_zero_tendency():
    q = torch.randn((3, 2, 4), dtype=torch.float64)
    h = torch.ones_like(q)
    wet = torch.ones_like(q)
    k_interface = torch.zeros((4, 2, 4), dtype=q.dtype)

    actual = masked_vertical_diffusion(q, h, wet, k_interface, h_eps=1.0e-6)

    torch.testing.assert_close(actual, torch.zeros_like(q))


def test_masked_vertical_diffusion_blocks_flux_across_dry_cells():
    q = torch.tensor([1.0, 3.0, 9.0], dtype=torch.float64).reshape(3, 1, 1)
    h = torch.ones_like(q)
    wet = torch.ones_like(q)
    wet[1, 0, 0] = 0.0
    k_interface = torch.ones((4, 1, 1), dtype=q.dtype)

    actual = masked_vertical_diffusion(q, h, wet, k_interface, h_eps=1.0e-6)

    torch.testing.assert_close(actual, torch.zeros_like(q))


def test_masked_vertical_diffusion_gradients_flow_through_state_thickness_and_kz():
    torch.manual_seed(201)
    q = torch.randn((3, 2, 2), dtype=torch.float64, requires_grad=True)
    h = (2.0 + torch.rand((3, 2, 2), dtype=torch.float64)).requires_grad_(True)
    wet = torch.ones_like(q)
    k_interface = (1.0e-2 + 1.0e-3 * torch.rand((4, 2, 2), dtype=torch.float64)).requires_grad_(True)

    tendency = masked_vertical_diffusion(q, h, wet, k_interface, h_eps=1.0e-6)
    loss = tendency.square().mean()
    loss.backward()

    for tensor in (q, h, k_interface):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_masked_implicit_vertical_diffusion_zero_coefficients_returns_rhs():
    q = torch.randn((4, 2, 3), dtype=torch.float64)
    h = torch.ones_like(q)
    wet = torch.ones_like(q)
    k_interface = torch.zeros((5, 2, 3), dtype=q.dtype)
    dt = torch.tensor(1000.0, dtype=q.dtype)

    actual = masked_implicit_vertical_diffusion(q, h, wet, k_interface, dt, h_eps=1.0e-6)

    torch.testing.assert_close(actual, q)


def test_masked_implicit_vertical_diffusion_matches_explicit_to_first_order():
    torch.manual_seed(701)
    q = torch.randn((5, 2, 2), dtype=torch.float64)
    h = 3.0 + torch.rand_like(q)
    wet = torch.ones_like(q)
    k_interface = 2.0e-3 * torch.ones((6, 2, 2), dtype=q.dtype)
    dt = torch.tensor(1.0e-4, dtype=q.dtype)

    implicit = masked_implicit_vertical_diffusion(q, h, wet, k_interface, dt, h_eps=1.0e-6)
    explicit = q + dt * masked_vertical_diffusion(q, h, wet, k_interface, h_eps=1.0e-6)

    torch.testing.assert_close(implicit, explicit, rtol=1.0e-7, atol=1.0e-10)


def test_masked_implicit_vertical_diffusion_large_dt_is_finite_and_conservative():
    q = torch.tensor([20.0, 5.0, 1.0, 0.0], dtype=torch.float64).reshape(4, 1, 1)
    h = torch.ones_like(q)
    wet = torch.ones_like(q)
    k_interface = 5.0e-3 * torch.ones((5, 1, 1), dtype=q.dtype)
    dt = torch.tensor(1.0e5, dtype=q.dtype)

    actual = masked_implicit_vertical_diffusion(q, h, wet, k_interface, dt, h_eps=1.0e-6)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(torch.sum(actual * h), torch.sum(q * h), rtol=1.0e-10, atol=1.0e-10)
    assert torch.max(actual) - torch.min(actual) < torch.max(q) - torch.min(q)


def test_masked_implicit_vertical_diffusion_blocks_flux_across_dry_cells():
    q = torch.tensor([1.0, 3.0, 9.0], dtype=torch.float64).reshape(3, 1, 1)
    h = torch.ones_like(q)
    wet = torch.ones_like(q)
    wet[1, 0, 0] = 0.0
    k_interface = torch.ones((4, 1, 1), dtype=q.dtype)
    dt = torch.tensor(100.0, dtype=q.dtype)

    actual = masked_implicit_vertical_diffusion(q, h, wet, k_interface, dt, h_eps=1.0e-6)

    expected = q * wet
    torch.testing.assert_close(actual, expected)


def test_masked_implicit_vertical_diffusion_gradients_flow_through_rhs_thickness_kz_and_dt():
    torch.manual_seed(912)
    q = torch.randn((4, 2, 2), dtype=torch.float64, requires_grad=True)
    h = (2.0 + torch.rand((4, 2, 2), dtype=torch.float64)).requires_grad_(True)
    wet = torch.ones_like(q)
    k_interface = (1.0e-2 + 1.0e-3 * torch.rand((5, 2, 2), dtype=torch.float64)).requires_grad_(True)
    dt = torch.tensor(250.0, dtype=torch.float64, requires_grad=True)

    out = masked_implicit_vertical_diffusion(q, h, wet, k_interface, dt, h_eps=1.0e-6)
    loss = out.square().mean()
    loss.backward()

    for tensor in (q, h, k_interface, dt):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
