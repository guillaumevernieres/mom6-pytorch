from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchzcore import (
    geographic_to_grid_velocity,
    grid_to_geographic_velocity,
    load_mom6_hgrid,
    mom6_hgrid_cell_angle,
    state_grid_to_geographic_velocity,
    state_with_geographic_velocity,
    surface_geographic_speed,
)
from test_mom6_hgrid import FIXTURE, write_hgrid


def test_zero_angle_leaves_velocity_unchanged():
    u = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    v = torch.tensor([[3.0, 4.0]], dtype=torch.float64)
    angle = torch.zeros_like(u)

    u_east, v_north = grid_to_geographic_velocity(u, v, angle)

    torch.testing.assert_close(u_east, u)
    torch.testing.assert_close(v_north, v)


def test_right_angle_maps_grid_x_to_geographic_north():
    u = torch.ones((2, 3), dtype=torch.float64)
    v = torch.zeros_like(u)
    angle = torch.full_like(u, 0.5 * torch.pi)

    u_east, v_north = grid_to_geographic_velocity(u, v, angle)

    torch.testing.assert_close(u_east, torch.zeros_like(u_east), atol=1.0e-15, rtol=0.0)
    torch.testing.assert_close(v_north, torch.ones_like(v_north))


def test_velocity_rotation_roundtrip_reproduces_grid_components():
    torch.manual_seed(701)
    u = torch.randn((3, 4), dtype=torch.float64)
    v = torch.randn_like(u)
    angle = 0.25 * torch.randn_like(u)

    u_east, v_north = grid_to_geographic_velocity(u, v, angle)
    u_roundtrip, v_roundtrip = geographic_to_grid_velocity(u_east, v_north, angle)

    torch.testing.assert_close(u_roundtrip, u, rtol=1.0e-12, atol=1.0e-12)
    torch.testing.assert_close(v_roundtrip, v, rtol=1.0e-12, atol=1.0e-12)


def test_velocity_rotation_broadcasts_cell_angle_over_vertical_levels():
    torch.manual_seed(703)
    u = torch.randn((2, 3, 4), dtype=torch.float64)
    v = torch.randn_like(u)
    angle = 0.1 * torch.randn((3, 4), dtype=torch.float64)

    u_east, v_north = grid_to_geographic_velocity(u, v, angle)
    u_roundtrip, v_roundtrip = geographic_to_grid_velocity(u_east, v_north, angle)

    assert u_east.shape == u.shape
    assert v_north.shape == v.shape
    torch.testing.assert_close(u_roundtrip, u, rtol=1.0e-12, atol=1.0e-12)
    torch.testing.assert_close(v_roundtrip, v, rtol=1.0e-12, atol=1.0e-12)


def test_velocity_rotation_gradients_flow_through_components_and_angle():
    torch.manual_seed(709)
    u = torch.randn((2, 3), dtype=torch.float64, requires_grad=True)
    v = torch.randn_like(u, requires_grad=True)
    angle = torch.randn_like(u, requires_grad=True)

    u_east, v_north = grid_to_geographic_velocity(u, v, angle)
    loss = u_east.square().mean() + 0.5 * v_north.square().mean()
    loss.backward()

    for tensor in (u, v, angle):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_state_grid_to_geographic_velocity_matches_direct_rotation():
    torch.manual_seed(711)
    u_face = torch.randn((2, 3, 4), dtype=torch.float64)
    v_face = torch.randn((2, 4, 4), dtype=torch.float64)
    state = (u_face, v_face) + tuple(torch.randn((2, 3, 4), dtype=torch.float64) for _ in range(3)) + (torch.randn((3, 4), dtype=torch.float64),)
    angle = 0.1 * torch.randn((3, 4), dtype=torch.float64)

    actual = state_grid_to_geographic_velocity(state, angle)
    west = torch.cat((torch.zeros_like(u_face[..., 0:1]), u_face[..., 0:-1]), dim=-1)
    expected = grid_to_geographic_velocity(0.5 * (west + u_face), 0.5 * (v_face[:, 0:-1, :] + v_face[:, 1:, :]), angle)

    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right)


def test_surface_geographic_speed_matches_surface_rotated_velocity_norm():
    torch.manual_seed(713)
    u_face = torch.randn((2, 3, 4), dtype=torch.float64)
    v_face = torch.randn((2, 4, 4), dtype=torch.float64)
    state = (u_face, v_face) + tuple(torch.randn((2, 3, 4), dtype=torch.float64) for _ in range(3)) + (torch.randn((3, 4), dtype=torch.float64),)
    angle = 0.1 * torch.randn((3, 4), dtype=torch.float64)
    u_east, v_north = state_grid_to_geographic_velocity(state, angle)

    actual = surface_geographic_speed(state, angle)
    expected = torch.sqrt(u_east[0].square() + v_north[0].square())

    torch.testing.assert_close(actual, expected)


def test_state_with_geographic_velocity_preserves_nonvelocity_tensors():
    torch.manual_seed(719)
    state = (
        torch.randn((2, 3, 4), dtype=torch.float64),
        torch.randn((2, 4, 4), dtype=torch.float64),
        torch.randn((2, 3, 4), dtype=torch.float64),
        torch.randn((2, 3, 4), dtype=torch.float64),
        torch.randn((2, 3, 4), dtype=torch.float64),
        torch.randn((3, 4), dtype=torch.float64),
    )
    angle = torch.zeros((3, 4), dtype=torch.float64)

    diagnostic = state_with_geographic_velocity(state, angle)

    west = torch.cat((torch.zeros_like(state[0][..., 0:1]), state[0][..., 0:-1]), dim=-1)
    torch.testing.assert_close(diagnostic[0], 0.5 * (west + state[0]))
    torch.testing.assert_close(diagnostic[1], 0.5 * (state[1][..., 0:-1, :] + state[1][..., 1:, :]))
    for actual, expected in zip(diagnostic[2:], state[2:]):
        assert actual is expected


def test_state_geographic_diagnostic_gradients_flow_through_state_and_angle():
    torch.manual_seed(727)
    state = (
        torch.randn((2, 3, 4), dtype=torch.float64, requires_grad=True),
        torch.randn((2, 4, 4), dtype=torch.float64, requires_grad=True),
        torch.randn((2, 3, 4), dtype=torch.float64, requires_grad=True),
        torch.randn((2, 3, 4), dtype=torch.float64, requires_grad=True),
        torch.randn((2, 3, 4), dtype=torch.float64, requires_grad=True),
        torch.randn((3, 4), dtype=torch.float64, requires_grad=True),
    )
    angle = torch.randn((3, 4), dtype=torch.float64, requires_grad=True)

    speed = surface_geographic_speed(state, angle)
    loss = speed.square().mean()
    loss.backward()

    assert state[0].grad is not None
    assert state[1].grad is not None
    assert angle.grad is not None
    assert torch.isfinite(state[0].grad).all()
    assert torch.isfinite(state[1].grad).all()
    assert torch.isfinite(angle.grad).all()
    for tensor in state[2:]:
        assert tensor.grad is None


def test_mom6_hgrid_cell_angle_shape_and_zero_synthetic_values(tmp_path: Path):
    path = tmp_path / "ocean_hgrid.nc"
    write_hgrid(path)
    hgrid = load_mom6_hgrid(path)

    angle = mom6_hgrid_cell_angle(hgrid)
    angle_degrees = mom6_hgrid_cell_angle(hgrid, degrees=True)

    assert angle.shape == hgrid.area.shape
    torch.testing.assert_close(angle, torch.zeros_like(angle))
    torch.testing.assert_close(angle_degrees, torch.zeros_like(angle_degrees))


def test_synthetic_zero_hgrid_angle_leaves_velocity_unchanged(tmp_path: Path):
    path = tmp_path / "ocean_hgrid.nc"
    write_hgrid(path)
    hgrid = load_mom6_hgrid(path)
    angle = mom6_hgrid_cell_angle(hgrid)
    u = torch.randn_like(hgrid.area)
    v = torch.randn_like(hgrid.area)

    u_east, v_north = grid_to_geographic_velocity(u, v, angle)

    torch.testing.assert_close(u_east, u)
    torch.testing.assert_close(v_north, v)


def test_synthetic_hgrid_state_geographic_speed_is_finite(tmp_path: Path):
    path = tmp_path / "ocean_hgrid.nc"
    write_hgrid(path)
    hgrid = load_mom6_hgrid(path)
    angle = mom6_hgrid_cell_angle(hgrid)
    ny, nx = hgrid.area.shape
    state = (
        torch.randn((2, ny, nx), dtype=torch.float64),
        torch.randn((2, ny + 1, nx), dtype=torch.float64),
        torch.randn((2, ny, nx), dtype=torch.float64),
        torch.randn((2, ny, nx), dtype=torch.float64),
        torch.randn((2, ny, nx), dtype=torch.float64),
        torch.randn((ny, nx), dtype=torch.float64),
    )

    speed = surface_geographic_speed(state, angle)

    assert speed.shape == hgrid.area.shape
    assert torch.isfinite(speed).all()


@pytest.mark.skipif(not FIXTURE.exists(), reason="optional MOM6 hgrid fixture is unavailable")
def test_provided_mom6_hgrid_angle_rotation_is_finite():
    hgrid = load_mom6_hgrid(FIXTURE)
    angle = mom6_hgrid_cell_angle(hgrid)
    u = torch.ones_like(hgrid.area)
    v = torch.zeros_like(hgrid.area)

    u_east, v_north = grid_to_geographic_velocity(u, v, angle)
    speed = torch.sqrt(u_east.square() + v_north.square())

    assert angle.shape == hgrid.area.shape
    assert torch.isfinite(angle).all()
    assert torch.isfinite(u_east).all()
    assert torch.isfinite(v_north).all()
    torch.testing.assert_close(speed, torch.ones_like(speed), rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.skipif(not FIXTURE.exists(), reason="optional MOM6 hgrid fixture is unavailable")
def test_provided_mom6_hgrid_state_geographic_speed_is_finite():
    hgrid = load_mom6_hgrid(FIXTURE)
    angle = mom6_hgrid_cell_angle(hgrid)
    ny, nx = hgrid.area.shape
    state = (
        torch.ones((1, ny, nx), dtype=hgrid.area.dtype),
        torch.ones((1, ny + 1, nx), dtype=hgrid.area.dtype),
        torch.ones((1, ny, nx), dtype=hgrid.area.dtype),
        torch.ones((1, ny, nx), dtype=hgrid.area.dtype),
        torch.ones((1, ny, nx), dtype=hgrid.area.dtype),
        torch.ones((ny, nx), dtype=hgrid.area.dtype),
    )

    speed = surface_geographic_speed(state, angle)

    assert speed.shape == hgrid.area.shape
    assert torch.isfinite(speed).all()
