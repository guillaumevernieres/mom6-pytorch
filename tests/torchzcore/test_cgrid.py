from __future__ import annotations

import torch

from torchzcore import (
    cell_gradient_to_u,
    cell_gradient_to_v,
    cell_to_u,
    cell_to_v,
    cgrid_divergence,
    global_latlon_grid,
    inner_product,
    regular_spherical_cgrid,
    spherical_cgrid_metrics,
    structured_cgrid,
)
from torchzcore.validation import callable_adjoint_dot_product_residual


def sample_grid(dtype: torch.dtype = torch.float64):
    return global_latlon_grid(4, 6, dtype=dtype)


def test_cgrid_metrics_have_expected_shapes_and_global_area():
    radius = 6_371_000.0
    lon, lat = global_latlon_grid(90, 180)

    area_t, dx_u, dy_u, dx_v, dy_v = spherical_cgrid_metrics(lon, lat, radius=radius)

    assert area_t.shape == (lat.numel(), lon.numel())
    assert dx_u.shape == area_t.shape
    assert dy_u.shape == area_t.shape
    assert dx_v.shape == (lat.numel() + 1, lon.numel())
    assert dy_v.shape == dx_v.shape
    assert torch.all(area_t > 0.0)
    assert torch.all(dx_u > 0.0)
    assert torch.all(dy_u > 0.0)
    assert torch.all(dy_v > 0.0)
    torch.testing.assert_close(dx_v[0], torch.zeros_like(dx_v[0]))
    torch.testing.assert_close(dx_v[-1], torch.zeros_like(dx_v[-1]))
    expected = torch.tensor(4.0 * torch.pi * radius * radius, dtype=area_t.dtype)
    torch.testing.assert_close(torch.sum(area_t), expected, rtol=2.0e-3, atol=0.0)


def test_structured_cgrid_accepts_precomputed_metrics():
    area_t = torch.full((3, 4), 2.0e10, dtype=torch.float64)
    dx_u = torch.full_like(area_t, 9.0e4)
    dy_u = torch.full_like(area_t, 1.1e5)
    dx_v = torch.full((4, 4), 8.5e4, dtype=torch.float64)
    dy_v = torch.full_like(dx_v, 1.0e5)

    grid = structured_cgrid(area_t, dx_u, dy_u, dx_v, dy_v, periodic_x=True)
    u = torch.zeros_like(area_t)
    v = torch.zeros_like(dx_v)
    div = cgrid_divergence(u, v, grid.area_t, grid.dy_u, grid.dx_v, periodic_longitude=grid.periodic_x)

    torch.testing.assert_close(div, torch.zeros_like(div))
    assert grid.periodic_x


def test_regular_spherical_cgrid_matches_metric_tuple_helper():
    lon, lat = sample_grid()
    expected = spherical_cgrid_metrics(lon, lat)

    grid = regular_spherical_cgrid(lon, lat, periodic_x=True)

    for actual, target in zip(grid[:5], expected):
        torch.testing.assert_close(actual, target)
    assert grid.periodic_x


def test_cgrid_constant_field_has_zero_face_gradients():
    lon, lat = sample_grid()
    _, dx_u, _, _, dy_v = spherical_cgrid_metrics(lon, lat)
    q = torch.full((lat.numel(), lon.numel()), 3.0, dtype=torch.float64)

    du = cell_gradient_to_u(q, dx_u, periodic_longitude=True)
    dv = cell_gradient_to_v(q, dy_v)

    torch.testing.assert_close(du, torch.zeros_like(du))
    torch.testing.assert_close(dv, torch.zeros_like(dv))


def test_cgrid_zero_velocity_has_zero_divergence():
    lon, lat = sample_grid()
    area_t, _, dy_u, dx_v, _ = spherical_cgrid_metrics(lon, lat)
    u = torch.zeros((lat.numel(), lon.numel()), dtype=torch.float64)
    v = torch.zeros((lat.numel() + 1, lon.numel()), dtype=torch.float64)

    div = cgrid_divergence(u, v, area_t, dy_u, dx_v, periodic_longitude=True)

    torch.testing.assert_close(div, torch.zeros_like(div))


def test_cgrid_periodic_divergence_conserves_area_weighted_volume():
    lon, lat = sample_grid()
    area_t, _, dy_u, dx_v, _ = spherical_cgrid_metrics(lon, lat)
    torch.manual_seed(401)
    u = torch.randn((lat.numel(), lon.numel()), dtype=torch.float64)
    v = torch.randn((lat.numel() + 1, lon.numel()), dtype=torch.float64)

    div = cgrid_divergence(u, v, area_t, dy_u, dx_v, periodic_longitude=True)

    torch.testing.assert_close(torch.sum(div * area_t), torch.zeros((), dtype=div.dtype), rtol=1.0e-10, atol=1.0e-8)


def test_cgrid_closed_boundaries_block_normal_transport():
    lon = torch.linspace(-2.0, 2.0, 5, dtype=torch.float64)
    lat = torch.linspace(30.0, 34.0, 4, dtype=torch.float64)
    area_t, _, dy_u, dx_v, _ = spherical_cgrid_metrics(lon, lat)
    u = torch.ones((lat.numel(), lon.numel()), dtype=torch.float64)
    v = torch.ones((lat.numel() + 1, lon.numel()), dtype=torch.float64)

    div = cgrid_divergence(u, v, area_t, dy_u, dx_v, periodic_longitude=False)

    torch.testing.assert_close(torch.sum(div * area_t), torch.zeros((), dtype=div.dtype), rtol=1.0e-10, atol=1.0e-10)


def test_cgrid_periodic_zonal_gradient_wraps_at_seam():
    lon, lat = sample_grid()
    _, dx_u, _, _, _ = spherical_cgrid_metrics(lon, lat)
    q = torch.arange(lon.numel(), dtype=torch.float64).expand(lat.numel(), lon.numel())

    grad = cell_gradient_to_u(q, dx_u, periodic_longitude=True)

    assert torch.all(grad[:, 0:-1] > 0.0)
    assert torch.all(grad[:, -1] < 0.0)


def test_cgrid_wet_mask_blocks_face_interpolation_and_fluxes():
    lon, lat = sample_grid()
    area_t, _, dy_u, dx_v, dy_v = spherical_cgrid_metrics(lon, lat)
    q = torch.ones((lat.numel(), lon.numel()), dtype=torch.float64)
    wet = torch.ones_like(q)
    wet[1, 2] = 0.0

    u_face = cell_to_u(q, wet, periodic_longitude=True)
    v_face = cell_to_v(q, wet)
    grad_v = cell_gradient_to_v(q, dy_v, wet)
    div = cgrid_divergence(u_face, v_face, area_t, dy_u, dx_v, wet, periodic_longitude=True)

    torch.testing.assert_close(u_face[1, 1], torch.zeros((), dtype=q.dtype))
    torch.testing.assert_close(u_face[1, 2], torch.zeros((), dtype=q.dtype))
    torch.testing.assert_close(v_face[1, 2], torch.zeros((), dtype=q.dtype))
    torch.testing.assert_close(v_face[2, 2], torch.zeros((), dtype=q.dtype))
    torch.testing.assert_close(grad_v[1, 2], torch.zeros((), dtype=q.dtype))
    torch.testing.assert_close(div[1, 2], torch.zeros((), dtype=q.dtype))


def test_cgrid_operator_autodiff_and_dot_product_consistency():
    lon, lat = sample_grid()
    area_t, dx_u, dy_u, dx_v, dy_v = spherical_cgrid_metrics(lon, lat)
    torch.manual_seed(409)
    q = torch.randn((lat.numel(), lon.numel()), dtype=torch.float64, requires_grad=True)
    u = torch.randn_like(q, requires_grad=True)
    v = torch.randn((lat.numel() + 1, lon.numel()), dtype=torch.float64, requires_grad=True)
    primals = (q, u, v)
    perturbation = tuple(torch.randn_like(tensor) for tensor in primals)

    def fn(q_in, u_in, v_in):
        q_u = cell_to_u(q_in, periodic_longitude=True)
        q_v = cell_to_v(q_in)
        grad_u = cell_gradient_to_u(q_in, dx_u, periodic_longitude=True)
        grad_v = cell_gradient_to_v(q_in, dy_v)
        div = cgrid_divergence(u_in + q_u + grad_u, v_in + q_v + grad_v, area_t, dy_u, dx_v, periodic_longitude=True)
        return (div,)

    cotangent = (torch.randn_like(q),)
    out = fn(*primals)
    loss = inner_product(out, cotangent)
    grads = torch.autograd.grad(loss, primals)
    _, _, residual = callable_adjoint_dot_product_residual(fn, primals, perturbation, cotangent)

    for grad in grads:
        assert grad is not None
        assert torch.isfinite(grad).all()
    assert residual < 1.0e-9
