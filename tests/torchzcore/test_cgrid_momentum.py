from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchzcore import (
    callable_adjoint_dot_product_residual,
    CGridOceanCore,
    cgrid_coriolis_tendency,
    cgrid_linear_drag_tendency,
    cgrid_momentum_tendency,
    cgrid_surface_pressure_gradient,
    load_mom6_hgrid,
    mom6_hgrid_to_structured_cgrid,
    regular_spherical_cgrid,
)
from test_mom6_hgrid import FIXTURE, write_hgrid


def sample_cgrid(dtype: torch.dtype = torch.float64):
    lon = torch.linspace(0.0, 360.0 - 360.0 / 6.0, 6, dtype=dtype)
    lat = torch.linspace(-60.0, 60.0, 4, dtype=dtype)
    return regular_spherical_cgrid(lon, lat, periodic_x=True)


def sample_inputs(dtype: torch.dtype = torch.float64):
    torch.manual_seed(907)
    u_face = 0.01 * torch.randn((2, 4, 6), dtype=dtype)
    v_face = 0.01 * torch.randn((2, 5, 6), dtype=dtype)
    eta = 0.001 * torch.randn((4, 6), dtype=dtype)
    coriolis = 1.0e-4 * torch.randn((4, 6), dtype=dtype)
    return u_face, v_face, eta, coriolis


def test_uniform_eta_has_zero_cgrid_surface_pressure_gradient():
    cgrid = sample_cgrid()
    eta = torch.full((4, 6), 0.2, dtype=torch.float64)

    grad_u, grad_v = cgrid_surface_pressure_gradient(eta, cgrid)

    torch.testing.assert_close(grad_u, torch.zeros_like(grad_u))
    torch.testing.assert_close(grad_v, torch.zeros_like(grad_v))


def test_sloped_eta_accelerates_u_face_in_expected_direction():
    cgrid = sample_cgrid()
    u_face, v_face, _, coriolis = sample_inputs()
    eta = torch.arange(6, dtype=torch.float64).expand(4, 6)
    drag = torch.tensor(0.0, dtype=torch.float64)
    gravity = torch.tensor(9.81, dtype=torch.float64)

    du, dv = cgrid_momentum_tendency(torch.zeros_like(u_face), torch.zeros_like(v_face), eta, coriolis * 0.0, drag, gravity, cgrid)

    assert torch.all(du[..., 0:-1] < 0.0)
    assert torch.all(du[..., -1] > 0.0)
    torch.testing.assert_close(dv, torch.zeros_like(dv))


def test_zero_velocity_gives_zero_coriolis_and_drag_tendencies():
    cgrid = sample_cgrid()
    u_face, v_face, _, coriolis = sample_inputs()
    drag = torch.tensor(1.0e-4, dtype=torch.float64)

    du_c, dv_c = cgrid_coriolis_tendency(torch.zeros_like(u_face), torch.zeros_like(v_face), coriolis, cgrid)
    du_d, dv_d = cgrid_linear_drag_tendency(torch.zeros_like(u_face), torch.zeros_like(v_face), drag)

    torch.testing.assert_close(du_c, torch.zeros_like(du_c))
    torch.testing.assert_close(dv_c, torch.zeros_like(dv_c))
    torch.testing.assert_close(du_d, torch.zeros_like(du_d))
    torch.testing.assert_close(dv_d, torch.zeros_like(dv_d))


def test_linear_drag_opposes_face_velocity():
    u_face, v_face, _, _ = sample_inputs()
    drag = torch.tensor(2.0e-4, dtype=torch.float64)

    du, dv = cgrid_linear_drag_tendency(u_face, v_face, drag)

    torch.testing.assert_close(du, -drag * u_face)
    torch.testing.assert_close(dv, -drag * v_face)
    assert torch.sum(du * u_face) < 0.0
    assert torch.sum(dv * v_face) < 0.0


def test_cgrid_momentum_tendency_shapes_are_stable_and_finite():
    cgrid = sample_cgrid()
    u_face, v_face, eta, coriolis = sample_inputs()
    drag = torch.tensor(2.0e-4, dtype=torch.float64)
    gravity = torch.tensor(9.81, dtype=torch.float64)

    du, dv = cgrid_momentum_tendency(u_face, v_face, eta, coriolis, drag, gravity, cgrid)

    assert du.shape == u_face.shape
    assert dv.shape == v_face.shape
    assert torch.isfinite(du).all()
    assert torch.isfinite(dv).all()


def test_wet_mask_zeros_dry_face_momentum_tendencies():
    cgrid = sample_cgrid()
    u_face, v_face, eta, coriolis = sample_inputs()
    wet = torch.ones_like(u_face)
    wet[:, 1, 2] = 0.0
    drag = torch.tensor(2.0e-4, dtype=torch.float64)
    gravity = torch.tensor(9.81, dtype=torch.float64)

    du, dv = cgrid_momentum_tendency(u_face, v_face, eta, coriolis, drag, gravity, cgrid, wet)

    torch.testing.assert_close(du[:, 1, 1], torch.zeros_like(du[:, 1, 1]))
    torch.testing.assert_close(du[:, 1, 2], torch.zeros_like(du[:, 1, 2]))
    torch.testing.assert_close(dv[:, 1, 2], torch.zeros_like(dv[:, 1, 2]))
    torch.testing.assert_close(dv[:, 2, 2], torch.zeros_like(dv[:, 2, 2]))


def test_cgrid_momentum_gradients_flow_through_inputs():
    cgrid = sample_cgrid()
    u_face, v_face, eta, coriolis = sample_inputs()
    u_face = u_face.clone().requires_grad_(True)
    v_face = v_face.clone().requires_grad_(True)
    eta = eta.clone().requires_grad_(True)
    drag = torch.tensor(2.0e-4, dtype=torch.float64, requires_grad=True)
    gravity = torch.tensor(9.81, dtype=torch.float64, requires_grad=True)

    du, dv = cgrid_momentum_tendency(u_face, v_face, eta, coriolis, drag, gravity, cgrid)
    loss = du.square().mean() + dv.square().mean()
    loss.backward()

    for tensor in (u_face, v_face, eta, drag, gravity):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_cgrid_momentum_adjoint_dot_product_consistency():
    cgrid = sample_cgrid()
    u_face, v_face, eta, coriolis = sample_inputs()
    drag = torch.tensor(2.0e-4, dtype=torch.float64)
    gravity = torch.tensor(9.81, dtype=torch.float64)
    primals = (u_face, v_face, eta)
    perturbation = tuple(1.0e-2 * torch.randn_like(tensor) for tensor in primals)
    cotangent = (torch.randn_like(u_face), torch.randn_like(v_face))

    def fn(u_in, v_in, eta_in):
        return cgrid_momentum_tendency(u_in, v_in, eta_in, coriolis, drag, gravity, cgrid)

    _, _, residual = callable_adjoint_dot_product_residual(fn, primals, perturbation, cotangent)

    assert residual < 1.0e-9


def test_tiny_mom6_hgrid_runs_cgrid_momentum_tendency(tmp_path: Path):
    path = tmp_path / "ocean_hgrid.nc"
    write_hgrid(path)
    hgrid = load_mom6_hgrid(path)
    cgrid = mom6_hgrid_to_structured_cgrid(hgrid)
    model = CGridOceanCore.from_mom6_hgrid(hgrid)
    u_face = torch.ones((1, cgrid.area_t.shape[0], cgrid.area_t.shape[1]), dtype=torch.float64)
    v_face = torch.zeros((1, cgrid.area_t.shape[0] + 1, cgrid.area_t.shape[1]), dtype=torch.float64)
    eta = torch.zeros_like(cgrid.area_t)

    du, dv = cgrid_momentum_tendency(u_face, v_face, eta, model.coriolis, torch.tensor(1.0e-4), torch.tensor(9.81), cgrid)

    assert torch.isfinite(du).all()
    assert torch.isfinite(dv).all()


@pytest.mark.skipif(not FIXTURE.exists(), reason="optional MOM6 hgrid fixture is unavailable")
def test_provided_mom6_hgrid_runs_finite_cgrid_momentum_tendency():
    hgrid = load_mom6_hgrid(FIXTURE)
    cgrid = mom6_hgrid_to_structured_cgrid(hgrid)
    model = CGridOceanCore.from_mom6_hgrid(hgrid)
    u_face = 1.0e-3 * torch.ones((1, cgrid.area_t.shape[0], cgrid.area_t.shape[1]), dtype=torch.float64)
    v_face = torch.zeros((1, cgrid.area_t.shape[0] + 1, cgrid.area_t.shape[1]), dtype=torch.float64)
    eta = torch.zeros_like(cgrid.area_t)

    du, dv = cgrid_momentum_tendency(u_face, v_face, eta, model.coriolis, torch.tensor(1.0e-4), torch.tensor(9.81), cgrid)

    assert torch.isfinite(du).all()
    assert torch.isfinite(dv).all()
