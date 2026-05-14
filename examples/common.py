from __future__ import annotations

import torch

from torchzcore import example_cgrid, example_cgrid_ocean_params, example_cgrid_ocean_state


def sample_cgrid(dtype: torch.dtype = torch.float64):
    return example_cgrid(dtype=dtype)


def sample_state(dtype: torch.dtype = torch.float64):
    return example_cgrid_ocean_state(dtype=dtype)


def sample_params(dtype: torch.dtype = torch.float64):
    return example_cgrid_ocean_params(dtype=dtype)


def sample_forcing(dtype: torch.dtype = torch.float64):
    torch.manual_seed(103)
    ny, nx = 3, 4
    return (
        0.02 * torch.randn((ny, nx), dtype=dtype),
        0.02 * torch.randn((ny + 1, nx), dtype=dtype),
        0.01 * torch.randn((ny, nx), dtype=dtype),
        0.01 * torch.randn((ny, nx), dtype=dtype),
    )


def sample_mask(dtype: torch.dtype = torch.float64):
    mask = torch.ones((3, 3, 4), dtype=dtype)
    mask[:, 1, 2] = 0.0
    mask[0, 2, 3] = 0.0
    return mask


def assert_state_finite(state):
    for tensor in state:
        assert torch.isfinite(tensor).all()
