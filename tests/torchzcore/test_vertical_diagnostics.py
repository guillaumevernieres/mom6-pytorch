from __future__ import annotations

import torch

from torchzcore import (
    buoyancy,
    interface_buoyancy_frequency,
    interface_velocity_shear,
    mixed_layer_depth_from_threshold,
)


def test_buoyancy_linear_eos_sign_convention():
    alpha = torch.tensor(2.0e-4, dtype=torch.float64)
    beta = torch.tensor(8.0e-4, dtype=torch.float64)
    gravity = torch.tensor(9.81, dtype=torch.float64)
    reference = buoyancy(torch.tensor(10.0), torch.tensor(35.0), alpha, beta, gravity, 10.0, 35.0)
    warm = buoyancy(torch.tensor(11.0), torch.tensor(35.0), alpha, beta, gravity, 10.0, 35.0)
    salty = buoyancy(torch.tensor(10.0), torch.tensor(36.0), alpha, beta, gravity, 10.0, 35.0)

    assert warm > reference
    assert salty < reference


def test_interface_buoyancy_frequency_stable_profile_is_nonnegative():
    dtype = torch.float64
    h = torch.ones((3, 2, 2), dtype=dtype)
    wet = torch.ones_like(h)
    T = torch.tensor([12.0, 11.0, 10.0], dtype=dtype).reshape(3, 1, 1).expand_as(h)
    S = torch.full_like(T, 35.0)
    alpha = torch.tensor(2.0e-4, dtype=dtype)
    beta = torch.tensor(8.0e-4, dtype=dtype)
    gravity = torch.tensor(9.81, dtype=dtype)

    n2 = interface_buoyancy_frequency(T, S, h, wet, alpha, beta, gravity, 10.0, 35.0, 1.0e-6)

    assert n2.shape == (4, 2, 2)
    torch.testing.assert_close(n2[0], torch.zeros_like(n2[0]))
    torch.testing.assert_close(n2[-1], torch.zeros_like(n2[-1]))
    assert torch.all(n2[1:-1] > 0.0)


def test_interface_buoyancy_frequency_uniform_profile_is_zero_and_masks_dry_interfaces():
    dtype = torch.float64
    h = torch.ones((3, 1, 2), dtype=dtype)
    wet = torch.ones_like(h)
    wet[1, 0, 1] = 0.0
    T = torch.full_like(h, 10.0)
    S = torch.full_like(h, 35.0)

    n2 = interface_buoyancy_frequency(
        T,
        S,
        h,
        wet,
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(8.0e-4, dtype=dtype),
        torch.tensor(9.81, dtype=dtype),
        10.0,
        35.0,
        1.0e-6,
    )

    torch.testing.assert_close(n2, torch.zeros_like(n2))


def test_interface_buoyancy_frequency_gradients_flow_through_T_S_and_h():
    dtype = torch.float64
    T = torch.tensor([12.0, 11.0, 10.0], dtype=dtype).reshape(3, 1, 1).requires_grad_(True)
    S = torch.tensor([34.8, 35.0, 35.2], dtype=dtype).reshape(3, 1, 1).requires_grad_(True)
    h = (torch.ones((3, 1, 1), dtype=dtype) + 0.1 * torch.arange(3, dtype=dtype).reshape(3, 1, 1)).requires_grad_(True)
    wet = torch.ones_like(h)

    n2 = interface_buoyancy_frequency(
        T,
        S,
        h,
        wet,
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(8.0e-4, dtype=dtype),
        torch.tensor(9.81, dtype=dtype),
        10.0,
        35.0,
        1.0e-6,
    )
    n2.square().sum().backward()

    for tensor in (T, S, h):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_interface_velocity_shear_zero_for_uniform_velocity_and_positive_for_jump():
    dtype = torch.float64
    h = torch.ones((3, 2, 2), dtype=dtype)
    wet = torch.ones_like(h)
    u_uniform = torch.ones_like(h)
    v_uniform = torch.ones((3, 3, 2), dtype=dtype)
    uniform = interface_velocity_shear(u_uniform, v_uniform, h, wet, periodic_x=True, h_eps=1.0e-6)

    u_jump = torch.tensor([0.0, 1.0, 3.0], dtype=dtype).reshape(3, 1, 1).expand_as(h)
    v_jump = torch.tensor([0.0, 0.5, 1.5], dtype=dtype).reshape(3, 1, 1).expand(3, 3, 2)
    jump = interface_velocity_shear(u_jump, v_jump, h, wet, periodic_x=True, h_eps=1.0e-6)

    torch.testing.assert_close(uniform, torch.zeros_like(uniform))
    assert torch.all(jump[1:-1] > 0.0)


def test_interface_velocity_shear_masks_dry_interfaces():
    dtype = torch.float64
    h = torch.ones((3, 1, 1), dtype=dtype)
    wet = torch.ones_like(h)
    wet[1, 0, 0] = 0.0
    u = torch.tensor([0.0, 1.0, 3.0], dtype=dtype).reshape(3, 1, 1)
    v = torch.tensor([0.0, 0.5, 1.5], dtype=dtype).reshape(3, 1, 1)
    v = torch.cat((torch.zeros_like(v[:, 0:1, :]), v), dim=1)

    shear = interface_velocity_shear(u, v, h, wet, periodic_x=True, h_eps=1.0e-6)

    torch.testing.assert_close(shear, torch.zeros_like(shear))


def test_mixed_layer_depth_threshold_crossing_bottom_and_dry_column():
    dtype = torch.float64
    h = torch.tensor(
        [
            [[2.0, 2.0, 2.0]],
            [[3.0, 3.0, 3.0]],
            [[5.0, 5.0, 5.0]],
        ],
        dtype=dtype,
    )
    wet = torch.ones_like(h)
    wet[:, 0, 2] = 0.0
    n2 = torch.zeros((4, 1, 3), dtype=dtype)
    n2[1, 0, 0] = 2.0e-4
    n2[2, 0, 0] = 3.0e-4
    n2[:, 0, 1] = 1.0e-6

    mld = mixed_layer_depth_from_threshold(n2, h, wet, torch.tensor(1.0e-4, dtype=dtype))

    expected = torch.tensor([[2.0, 10.0, 0.0]], dtype=dtype)
    torch.testing.assert_close(mld, expected)
