from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchzcore import (
    CGridFreeSurfaceCore,
    callable_adjoint_dot_product_residual,
    load_mom6_hgrid,
    regular_spherical_cgrid,
)
from test_mom6_hgrid import FIXTURE, write_hgrid


def sample_cgrid(dtype: torch.dtype = torch.float64):
    lon = torch.linspace(0.0, 360.0 - 360.0 / 6.0, 6, dtype=dtype)
    lat = torch.linspace(-60.0, 60.0, 4, dtype=dtype)
    return regular_spherical_cgrid(lon, lat, periodic_x=True)


def sample_state(dtype: torch.dtype = torch.float64):
    torch.manual_seed(1201)
    h = 4.0 + 0.05 * torch.randn((2, 4, 6), dtype=dtype)
    u_face = 0.01 * torch.randn_like(h)
    v_face = 0.01 * torch.randn((2, 5, 6), dtype=dtype)
    eta = 0.001 * torch.randn((4, 6), dtype=dtype)
    return u_face, v_face, h, eta


def sample_model(
    dtype: torch.dtype = torch.float64,
    coriolis_scale: float = 1.0e-4,
    wet_mask: torch.Tensor | None = None,
):
    cgrid = sample_cgrid(dtype)
    coriolis = coriolis_scale * torch.ones_like(cgrid.area_t)
    return CGridFreeSurfaceCore(cgrid, coriolis, wet_mask)


def test_cgrid_core_output_shapes_are_stable_and_h_is_fixed():
    model = sample_model()
    state = sample_state()
    dt = torch.tensor(0.03, dtype=state[0].dtype)
    drag = torch.tensor(2.0e-4, dtype=state[0].dtype)
    gravity = torch.tensor(9.81, dtype=state[0].dtype)

    out = model(*state, dt, drag, gravity)

    for actual, expected in zip(out, state):
        assert actual.shape == expected.shape
        assert torch.isfinite(actual).all()
    torch.testing.assert_close(out[2], state[2])


def test_uniform_eta_and_zero_velocity_are_stable_without_drag_or_coriolis():
    model = sample_model(coriolis_scale=0.0)
    _, _, h, _ = sample_state()
    u_face = torch.zeros_like(h)
    v_face = torch.zeros((h.shape[0], h.shape[1] + 1, h.shape[2]), dtype=h.dtype)
    eta = torch.full_like(h[0], 0.2)
    dt = torch.tensor(0.03, dtype=h.dtype)
    zero = torch.tensor(0.0, dtype=h.dtype)

    out = model(u_face, v_face, h, eta, dt, zero, torch.tensor(9.81, dtype=h.dtype))

    torch.testing.assert_close(out[0], u_face)
    torch.testing.assert_close(out[1], v_face)
    torch.testing.assert_close(out[3], eta)


def test_sloped_eta_accelerates_u_face_in_expected_direction():
    model = sample_model(coriolis_scale=0.0)
    _, _, h, _ = sample_state()
    eta = torch.arange(h.shape[-1], dtype=h.dtype).expand(h.shape[-2], h.shape[-1])
    dt = torch.tensor(0.03, dtype=h.dtype)
    zero = torch.tensor(0.0, dtype=h.dtype)

    u_new, v_new, _, _ = model(
        torch.zeros_like(h),
        torch.zeros((h.shape[0], h.shape[1] + 1, h.shape[2]), dtype=h.dtype),
        h,
        eta,
        dt,
        zero,
        torch.tensor(9.81, dtype=h.dtype),
    )

    assert torch.all(u_new[..., 0:-1] < 0.0)
    assert torch.all(u_new[..., -1] > 0.0)
    torch.testing.assert_close(v_new, torch.zeros_like(v_new))


def test_drag_damps_velocity_norm_without_eta_gradient_or_coriolis():
    model = sample_model(coriolis_scale=0.0)
    u_face, v_face, h, _ = sample_state()
    eta = torch.zeros_like(h[0])
    dt = torch.tensor(0.03, dtype=h.dtype)
    drag = torch.tensor(2.0, dtype=h.dtype)
    gravity = torch.tensor(0.0, dtype=h.dtype)

    u_new, v_new, _, _ = model(u_face, v_face, h, eta, dt, drag, gravity)

    assert u_new.norm() + v_new.norm() < u_face.norm() + v_face.norm()


def test_divergent_face_velocities_change_eta():
    model = sample_model(coriolis_scale=0.0)
    u_face, v_face, h, eta = sample_state()
    dt = torch.tensor(0.03, dtype=h.dtype)
    zero = torch.tensor(0.0, dtype=h.dtype)

    *_, eta_new = model(u_face, v_face, h, torch.zeros_like(eta), dt, zero, zero)

    assert torch.max(torch.abs(eta_new)) > 1.0e-12


def test_wet_mask_zeros_dry_faces_and_dry_eta_response():
    _, _, h, eta = sample_state()
    wet = torch.ones_like(h)
    wet[:, 1, 2] = 0.0
    model = sample_model(wet_mask=wet)
    u_face = torch.ones_like(h)
    v_face = torch.ones((h.shape[0], h.shape[1] + 1, h.shape[2]), dtype=h.dtype)
    dt = torch.tensor(0.03, dtype=h.dtype)

    u_new, v_new, _, eta_new = model(
        u_face,
        v_face,
        h,
        eta,
        dt,
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
    )

    torch.testing.assert_close(u_new[:, 1, 1], torch.zeros_like(u_new[:, 1, 1]))
    torch.testing.assert_close(u_new[:, 1, 2], torch.zeros_like(u_new[:, 1, 2]))
    torch.testing.assert_close(v_new[:, 1, 2], torch.zeros_like(v_new[:, 1, 2]))
    torch.testing.assert_close(v_new[:, 2, 2], torch.zeros_like(v_new[:, 2, 2]))
    torch.testing.assert_close(eta_new[1, 2], torch.zeros_like(eta_new[1, 2]))


def test_cgrid_core_gradients_flow_through_state_and_parameters():
    model = sample_model()
    u_face, v_face, h, eta = sample_state()
    u_face = u_face.clone().requires_grad_(True)
    v_face = v_face.clone().requires_grad_(True)
    h = h.clone().requires_grad_(True)
    eta = eta.clone().requires_grad_(True)
    dt = torch.tensor(0.03, dtype=h.dtype)
    drag = torch.tensor(2.0e-4, dtype=h.dtype, requires_grad=True)
    gravity = torch.tensor(9.81, dtype=h.dtype, requires_grad=True)

    out = model(u_face, v_face, h, eta, dt, drag, gravity)
    loss = sum(tensor.square().mean() for tensor in out)
    loss.backward()

    for tensor in (u_face, v_face, h, eta, drag, gravity):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_cgrid_core_one_step_adjoint_dot_product_consistency():
    model = sample_model()
    primals = sample_state()
    dt = torch.tensor(0.03, dtype=primals[0].dtype)
    drag = torch.tensor(2.0e-4, dtype=primals[0].dtype)
    gravity = torch.tensor(9.81, dtype=primals[0].dtype)
    perturbation = tuple(1.0e-2 * torch.randn_like(tensor) for tensor in primals)
    cotangent = tuple(torch.randn_like(tensor) for tensor in primals)

    def fn(u_in, v_in, h_in, eta_in):
        return model(u_in, v_in, h_in, eta_in, dt, drag, gravity)

    _, _, residual = callable_adjoint_dot_product_residual(fn, primals, perturbation, cotangent)

    assert residual < 1.0e-9


def test_cgrid_core_multi_step_adjoint_dot_product_consistency():
    model = sample_model()
    primals = sample_state()
    dt = torch.tensor(0.03, dtype=primals[0].dtype)
    drag = torch.tensor(2.0e-4, dtype=primals[0].dtype)
    gravity = torch.tensor(9.81, dtype=primals[0].dtype)
    perturbation = tuple(1.0e-2 * torch.randn_like(tensor) for tensor in primals)
    cotangent = tuple(torch.randn_like(tensor) for tensor in primals)

    def fn(u_in, v_in, h_in, eta_in):
        state = (u_in, v_in, h_in, eta_in)
        for _ in range(3):
            state = model(*state, dt, drag, gravity)
        return state

    _, _, residual = callable_adjoint_dot_product_residual(fn, primals, perturbation, cotangent)

    assert residual < 1.0e-9


def test_tiny_mom6_hgrid_constructs_and_runs_cgrid_core(tmp_path: Path):
    path = tmp_path / "ocean_hgrid.nc"
    write_hgrid(path)
    hgrid = load_mom6_hgrid(path)
    model = CGridFreeSurfaceCore.from_mom6_hgrid(hgrid)
    h = torch.ones((1, model.area_t.shape[0], model.area_t.shape[1]), dtype=model.area_t.dtype)
    u_face = torch.zeros_like(h)
    v_face = torch.zeros((1, h.shape[1] + 1, h.shape[2]), dtype=h.dtype)
    eta = torch.zeros_like(h[0])

    out = model(
        u_face,
        v_face,
        h,
        eta,
        torch.tensor(0.03, dtype=h.dtype),
        torch.tensor(1.0e-4, dtype=h.dtype),
        torch.tensor(9.81, dtype=h.dtype),
    )

    for tensor in out:
        assert torch.isfinite(tensor).all()


@pytest.mark.skipif(not FIXTURE.exists(), reason="optional MOM6 hgrid fixture is unavailable")
def test_provided_mom6_hgrid_runs_finite_cgrid_core_step():
    hgrid = load_mom6_hgrid(FIXTURE)
    model = CGridFreeSurfaceCore.from_mom6_hgrid(hgrid)
    h = torch.ones((1, model.area_t.shape[0], model.area_t.shape[1]), dtype=model.area_t.dtype)
    u_face = 1.0e-3 * torch.ones_like(h)
    v_face = torch.zeros((1, h.shape[1] + 1, h.shape[2]), dtype=h.dtype)
    eta = torch.zeros_like(h[0])

    out = model(
        u_face,
        v_face,
        h,
        eta,
        torch.tensor(0.03, dtype=h.dtype),
        torch.tensor(1.0e-4, dtype=h.dtype),
        torch.tensor(9.81, dtype=h.dtype),
    )

    for tensor in out:
        assert torch.isfinite(tensor).all()
