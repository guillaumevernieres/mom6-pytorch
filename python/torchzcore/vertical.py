from torch import Tensor
import torch


def fixed_z_layer_thickness(depth: Tensor, z_interfaces: Tensor) -> Tensor:
    """Fixed-z layer thicknesses clipped by positive-down bottom depth."""

    if depth.dim() != 2:
        raise ValueError("depth must have shape (ny, nx)")
    if z_interfaces.dim() != 1:
        raise ValueError("z_interfaces must be 1D")
    if z_interfaces.numel() < 2:
        raise ValueError("z_interfaces must contain at least two interfaces")
    if not torch.all(z_interfaces[1:] > z_interfaces[:-1]):
        raise ValueError("z_interfaces must be strictly increasing")
    if not torch.all(z_interfaces >= 0.0):
        raise ValueError("z_interfaces must be nonnegative")
    if not torch.all(depth >= 0.0):
        raise ValueError("depth must be nonnegative")

    z = z_interfaces.to(dtype=depth.dtype, device=depth.device)
    top = z[:-1].reshape(-1, 1, 1)
    bottom = z[1:].reshape(-1, 1, 1)
    depth_3d = depth.unsqueeze(0)
    return torch.clamp(torch.minimum(depth_3d, bottom) - top, min=0.0)


def fixed_z_wet_mask(depth: Tensor, z_interfaces: Tensor, min_thickness: float = 0.0) -> Tensor:
    """Binary wet mask for fixed-z layers clipped by positive-down bottom depth."""

    h = fixed_z_layer_thickness(depth, z_interfaces)
    return (h > min_thickness).to(dtype=depth.dtype, device=depth.device)


def interface_depth(h: Tensor) -> Tensor:
    """Positive-down vertical interface depths with the surface at zero."""

    top = torch.zeros_like(h[0:1, ...])
    bottom = torch.cumsum(h, dim=0)
    return torch.cat((top, bottom), dim=0)


def layer_center_depth(h: Tensor) -> Tensor:
    """Positive-down layer-center depths derived from layer thickness."""

    interfaces = interface_depth(h)
    return 0.5 * (interfaces[0:-1, ...] + interfaces[1:, ...])


def bottom_pressure_integral(rho_anomaly: Tensor, h: Tensor) -> Tensor:
    """Layer-bottom vertical density integral used by the V0 pressure path."""

    return torch.cumsum(rho_anomaly * h, dim=0)


def masked_bottom_pressure_integral(rho_anomaly: Tensor, h: Tensor, wet_mask: Tensor) -> Tensor:
    """Layer-bottom density integral over wet cells only."""

    return torch.cumsum(rho_anomaly * h * wet_mask, dim=0) * wet_mask


def center_pressure_integral(rho_anomaly: Tensor, h: Tensor) -> Tensor:
    """Layer-center vertical density integral."""

    layer_mass = rho_anomaly * h
    top_mass = torch.cumsum(layer_mass, dim=0) - layer_mass
    return top_mass + 0.5 * layer_mass


def masked_center_pressure_integral(rho_anomaly: Tensor, h: Tensor, wet_mask: Tensor) -> Tensor:
    """Layer-center density integral over wet cells only."""

    layer_mass = rho_anomaly * h * wet_mask
    top_mass = torch.cumsum(layer_mass, dim=0) - layer_mass
    return (top_mass + 0.5 * layer_mass) * wet_mask


def vertical_laplacian(q: Tensor, h: Tensor, h_eps: float) -> Tensor:
    """Vertical diffusion operator with zero-flux top and bottom boundaries."""

    nz = q.size(0)
    if nz == 1:
        return torch.zeros_like(q)

    dz_up = 0.5 * (h[0 : nz - 1, ...] + h[1:nz, ...]) + h_eps
    grad_inner = (q[1:nz, ...] - q[0 : nz - 1, ...]) / dz_up
    zero = torch.zeros_like(q[0:1, ...])
    flux = torch.cat((zero, grad_inner, zero), dim=0)
    return (flux[1 : nz + 1, ...] - flux[0:nz, ...]) / h


def masked_vertical_laplacian(q: Tensor, h: Tensor, wet_mask: Tensor, h_eps: float) -> Tensor:
    """Vertical diffusion with dry cells blocking vertical flux."""

    nz = q.size(0)
    if nz == 1:
        return torch.zeros_like(q)

    q = q * wet_mask
    h_eff = h * wet_mask
    wet_up = wet_mask[0 : nz - 1, ...] * wet_mask[1:nz, ...]
    dz_up = 0.5 * (h_eff[0 : nz - 1, ...] + h_eff[1:nz, ...]) + h_eps
    grad_inner = ((q[1:nz, ...] - q[0 : nz - 1, ...]) / dz_up) * wet_up
    zero = torch.zeros_like(q[0:1, ...])
    flux = torch.cat((zero, grad_inner, zero), dim=0)
    return ((flux[1 : nz + 1, ...] - flux[0:nz, ...]) / (h_eff + h_eps)) * wet_mask


def masked_vertical_diffusion(q: Tensor, h: Tensor, wet_mask: Tensor, k_interface: Tensor, h_eps: float) -> Tensor:
    """Vertical diffusion with interface coefficients and dry-cell flux blocking."""

    nz = q.size(0)
    if k_interface.size(0) != nz + 1 or k_interface.shape[1:] != q.shape[1:]:
        raise RuntimeError("k_interface shape must be (nz + 1, ...) matching q horizontal shape")
    if nz == 1:
        return torch.zeros_like(q)

    wet = wet_mask.to(dtype=q.dtype, device=q.device)
    k = k_interface.to(dtype=q.dtype, device=q.device)
    q = q * wet
    h_eff = h.to(dtype=q.dtype, device=q.device) * wet
    wet_up = wet[0 : nz - 1, ...] * wet[1:nz, ...]
    dz_up = 0.5 * (h_eff[0 : nz - 1, ...] + h_eff[1:nz, ...]) + h_eps
    grad_inner = ((q[1:nz, ...] - q[0 : nz - 1, ...]) / dz_up) * wet_up
    zero = torch.zeros_like(q[0:1, ...])
    flux_inner = k[1:nz, ...] * grad_inner
    flux = torch.cat((zero, flux_inner, zero), dim=0)
    return ((flux[1 : nz + 1, ...] - flux[0:nz, ...]) / (h_eff + h_eps)) * wet


def constant_vertical_diffusivity_interface(q: Tensor, diffusivity: float | Tensor) -> Tensor:
    """Return a constant interface diffusivity tensor for ``q`` columns."""

    if isinstance(diffusivity, Tensor):
        value = diffusivity.to(dtype=q.dtype, device=q.device)
    else:
        value = torch.tensor(diffusivity, dtype=q.dtype, device=q.device)
    return value * torch.ones((q.size(0) + 1,) + tuple(q.shape[1:]), dtype=q.dtype, device=q.device)


def masked_implicit_vertical_diffusion(
    q_rhs: Tensor,
    h: Tensor,
    wet_mask: Tensor,
    k_interface: Tensor,
    dt: Tensor,
    h_eps: float,
) -> Tensor:
    """Backward-Euler vertical diffusion update with dry-cell flux blocking.

    Solves ``(I - dt * D_K) q_new = q_rhs`` independently for each vertical
    column, where ``D_K`` is the same zero-flux vertical diffusion operator used
    by :func:`masked_vertical_diffusion`.
    """

    nz = q_rhs.size(0)
    if k_interface.size(0) != nz + 1 or k_interface.shape[1:] != q_rhs.shape[1:]:
        raise RuntimeError("k_interface shape must be (nz + 1, ...) matching q horizontal shape")
    if nz == 1:
        return q_rhs * wet_mask.to(dtype=q_rhs.dtype, device=q_rhs.device)

    wet = wet_mask.to(dtype=q_rhs.dtype, device=q_rhs.device)
    k = k_interface.to(dtype=q_rhs.dtype, device=q_rhs.device)
    h_eff = h.to(dtype=q_rhs.dtype, device=q_rhs.device) * wet
    wet_up = wet[0 : nz - 1, ...] * wet[1:nz, ...]
    dz_up = 0.5 * (h_eff[0 : nz - 1, ...] + h_eff[1:nz, ...]) + h_eps
    denom = h_eff + h_eps
    dt_t = dt.to(dtype=q_rhs.dtype, device=q_rhs.device)

    conductance = k[1:nz, ...] * wet_up / dz_up
    lower_d = conductance / denom[1:nz, ...]
    upper_d = conductance / denom[0 : nz - 1, ...]
    diag_d = torch.zeros_like(q_rhs)
    diag_d = diag_d - torch.cat((conductance, torch.zeros_like(conductance[0:1, ...])), dim=0) / denom
    diag_d = diag_d - torch.cat((torch.zeros_like(conductance[0:1, ...]), conductance), dim=0) / denom

    batch_shape = q_rhs.shape[1:]
    batch_count = q_rhs[0].numel()
    matrix = torch.zeros((batch_count, nz, nz), dtype=q_rhs.dtype, device=q_rhs.device)
    idx = torch.arange(nz, device=q_rhs.device)
    matrix[:, idx, idx] = (1.0 - dt_t * diag_d).reshape(nz, batch_count).transpose(0, 1)

    interface_idx = torch.arange(nz - 1, device=q_rhs.device)
    matrix[:, interface_idx + 1, interface_idx] = (-dt_t * lower_d).reshape(nz - 1, batch_count).transpose(0, 1)
    matrix[:, interface_idx, interface_idx + 1] = (-dt_t * upper_d).reshape(nz - 1, batch_count).transpose(0, 1)

    rhs = (q_rhs * wet).reshape(nz, batch_count).transpose(0, 1).unsqueeze(-1)
    solved = torch.linalg.solve(matrix, rhs).squeeze(-1).transpose(0, 1).reshape((nz,) + batch_shape)
    return solved * wet
