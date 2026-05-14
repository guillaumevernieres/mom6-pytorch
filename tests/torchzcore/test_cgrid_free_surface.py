from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchzcore import (
    callable_adjoint_dot_product_residual,
    cgrid_advance_eta,
    cgrid_free_surface_tendency,
    cgrid_thickness_flux_divergence,
    load_mom6_hgrid,
    mom6_hgrid_to_structured_cgrid,
    regular_spherical_cgrid,
)
from test_mom6_hgrid import FIXTURE, write_hgrid


def sample_cgrid(dtype: torch.dtype = torch.float64):
    lon = torch.linspace(0.0, 360.0 - 360.0 / 6.0, 6, dtype=dtype)
    lat = torch.linspace(-60.0, 60.0, 4, dtype=dtype)
    return regular_spherical_cgrid(lon, lat, periodic_x=True)


def sample_state(dtype: torch.dtype = torch.float64):
    torch.manual_seed(811)
    h = 4.0 + 0.05 * torch.randn((2, 4, 6), dtype=dtype)
    u_face = 0.01 * torch.randn_like(h)
    v_face = 0.01 * torch.randn((2, 5, 6), dtype=dtype)
    eta = 0.001 * torch.randn((4, 6), dtype=dtype)
    return u_face, v_face, h, eta


def test_zero_cgrid_face_velocity_gives_zero_eta_tendency():
    cgrid = sample_cgrid()
    _, _, h, _ = sample_state()
    u_face = torch.zeros_like(h)
    v_face = torch.zeros((h.shape[0], h.shape[1] + 1, h.shape[2]), dtype=h.dtype)

    eta_t = cgrid_free_surface_tendency(u_face, v_face, h, cgrid)

    torch.testing.assert_close(eta_t, torch.zeros_like(eta_t))


def test_cgrid_advance_eta_preserves_eta_shape():
    cgrid = sample_cgrid()
    u_face, v_face, h, eta = sample_state()
    dt = torch.tensor(0.03, dtype=h.dtype)

    eta_new = cgrid_advance_eta(eta, u_face, v_face, h, cgrid, dt)

    assert eta_new.shape == eta.shape
    assert torch.isfinite(eta_new).all()


def test_cgrid_thickness_flux_divergence_conserves_area_weighted_sum():
    cgrid = sample_cgrid()
    u_face, v_face, h, _ = sample_state()

    div = cgrid_thickness_flux_divergence(u_face, v_face, h, cgrid)

    torch.testing.assert_close(torch.sum(div * cgrid.area_t), torch.zeros((), dtype=h.dtype), rtol=1.0e-10, atol=1.0e-8)


def test_cgrid_free_surface_tendency_conserves_area_weighted_sum():
    cgrid = sample_cgrid()
    u_face, v_face, h, _ = sample_state()

    eta_t = cgrid_free_surface_tendency(u_face, v_face, h, cgrid)

    torch.testing.assert_close(torch.sum(eta_t * cgrid.area_t), torch.zeros((), dtype=h.dtype), rtol=1.0e-10, atol=1.0e-8)


def test_cgrid_dry_mask_blocks_free_surface_response():
    cgrid = sample_cgrid()
    u_face, v_face, h, eta = sample_state()
    wet = torch.ones_like(h)
    wet[:, 1, 2] = 0.0
    dt = torch.tensor(0.03, dtype=h.dtype)

    eta_new = cgrid_advance_eta(eta, u_face, v_face, h, cgrid, dt, wet)

    torch.testing.assert_close(eta_new[1, 2], torch.zeros((), dtype=h.dtype))


def test_cgrid_advance_eta_gradients_flow_through_inputs():
    cgrid = sample_cgrid()
    u_face, v_face, h, eta = sample_state()
    u_face = u_face.clone().requires_grad_(True)
    v_face = v_face.clone().requires_grad_(True)
    h = h.clone().requires_grad_(True)
    eta = eta.clone().requires_grad_(True)
    dt = torch.tensor(0.03, dtype=h.dtype)

    eta_new = cgrid_advance_eta(eta, u_face, v_face, h, cgrid, dt)
    loss = eta_new.square().mean()
    loss.backward()

    for tensor in (u_face, v_face, h, eta):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_cgrid_advance_eta_adjoint_dot_product_consistency():
    cgrid = sample_cgrid()
    u_face, v_face, h, eta = sample_state()
    dt = torch.tensor(0.03, dtype=h.dtype)
    primals = (u_face, v_face, h, eta)
    perturbation = tuple(1.0e-2 * torch.randn_like(tensor) for tensor in primals)
    cotangent = (torch.randn_like(eta),)

    def fn(u_in, v_in, h_in, eta_in):
        return (cgrid_advance_eta(eta_in, u_in, v_in, h_in, cgrid, dt),)

    _, _, residual = callable_adjoint_dot_product_residual(fn, primals, perturbation, cotangent)

    assert residual < 1.0e-9


def test_tiny_mom6_hgrid_runs_cgrid_free_surface_tendency(tmp_path: Path):
    path = tmp_path / "ocean_hgrid.nc"
    write_hgrid(path)
    cgrid = mom6_hgrid_to_structured_cgrid(load_mom6_hgrid(path))
    h = torch.ones((2, cgrid.area_t.shape[0], cgrid.area_t.shape[1]), dtype=torch.float64)
    u_face = torch.zeros_like(h)
    v_face = torch.zeros((2, cgrid.area_t.shape[0] + 1, cgrid.area_t.shape[1]), dtype=h.dtype)

    eta_t = cgrid_free_surface_tendency(u_face, v_face, h, cgrid)

    torch.testing.assert_close(eta_t, torch.zeros_like(eta_t))


@pytest.mark.skipif(not FIXTURE.exists(), reason="optional MOM6 hgrid fixture is unavailable")
def test_provided_mom6_hgrid_runs_finite_cgrid_eta_advance():
    cgrid = mom6_hgrid_to_structured_cgrid(load_mom6_hgrid(FIXTURE))
    h = torch.ones((1, cgrid.area_t.shape[0], cgrid.area_t.shape[1]), dtype=torch.float64)
    u_face = 1.0e-3 * torch.sin(torch.arange(h.numel(), dtype=h.dtype).reshape_as(h))
    v_count = h.shape[0] * (h.shape[1] + 1) * h.shape[2]
    v_face = 1.0e-3 * torch.cos(torch.arange(v_count, dtype=h.dtype).reshape(h.shape[0], h.shape[1] + 1, h.shape[2]))
    eta = torch.zeros_like(h[0])
    dt = torch.tensor(0.03, dtype=h.dtype)

    eta_t = cgrid_free_surface_tendency(u_face, v_face, h, cgrid)
    eta_new = cgrid_advance_eta(eta, u_face, v_face, h, cgrid, dt)

    assert torch.isfinite(eta_t).all()
    assert torch.isfinite(eta_new).all()
    torch.testing.assert_close(torch.sum(eta_t * cgrid.area_t), torch.zeros((), dtype=h.dtype), rtol=1.0e-10, atol=1.0e-7)
