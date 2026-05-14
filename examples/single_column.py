"""Single-column ocean example.

Runs a 1x1 C-grid column for 5 simulated days with direct surface flux forcing
and KPP-like vertical mixing diagnostics.

Optional selected profile figures are written when matplotlib is available.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

from torchzcore import (
    KppLikeConfig,
    cgrid_vertical_mixing_cfl,
    kpp_like_vertical_mixing,
    layer_center_depth,
)
from torchzcore.single_column import make_single_column_core


KPP_CONFIG = KppLikeConfig(
    K_background=5.0e-5,
    K_surface=2.0e-4,
)


def runtime_wet_mask(model, h: torch.Tensor) -> torch.Tensor:
    if model.wet_mask.numel() == 0:
        return torch.ones_like(h)
    return model.wet_mask.to(dtype=h.dtype, device=h.device)


def vertical_mixing_provider(model, state, params, surface_fluxes, step):
    return kpp_like_vertical_mixing(
        state,
        params,
        surface_fluxes,
        runtime_wet_mask(model, state[2]),
        model.periodic_x,
        model.t_ref,
        model.s_ref,
        model.h_eps,
        KPP_CONFIG,
    )


def surface_fluxes_at_time(seconds: float, dtype: torch.dtype):
    """Return model-native surface fluxes for one single-column step.

    ``tau_x`` and ``tau_y`` are wind-stress-like momentum fluxes. ``heat_flux``
    and ``salt_flux`` are compact tracer fluxes consumed directly by the core,
    not physical W/m2 and freshwater flux units.
    """

    day_fraction = (seconds % 86400.0) / 86400.0
    phase = 2.0 * torch.pi * torch.tensor(day_fraction, dtype=dtype)
    solar = torch.clamp(torch.sin(phase - 0.5 * torch.pi), min=0.0)

    wind_pulse = 0.5 + 0.5 * torch.sin(phase + 0.25)
    cooling = torch.clamp(0.35 - solar, min=0.0)
    tau_x = 1.0e-2 + 2.0e-2 * wind_pulse
    tau_y = 0.35 * tau_x
    heat_flux = 1.2e-5 * solar - 5.0e-6 * cooling
    salt_flux = -1.0e-7 * torch.clamp(torch.sin(phase + 1.2), min=0.0)

    shape = (1, 1)
    return (
        torch.full(shape, tau_x.item(), dtype=dtype),
        torch.full(shape, tau_y.item(), dtype=dtype),
        torch.full(shape, heat_flux.item(), dtype=dtype),
        torch.full(shape, salt_flux.item(), dtype=dtype),
    )


def maybe_save_profile_snapshots(records, output_dir: Path, sampled_hours: set[int]):
    if os.environ.get("SINGLE_COLUMN_PLOT", "1") == "0":
        return False
    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/mom6torch-matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    output_dir.mkdir(parents=True, exist_ok=True)

    def _global_limits(key: str) -> tuple[float, float]:
        values = torch.cat([record[key].reshape(-1) for record in records])
        vmin = float(values.min().item())
        vmax = float(values.max().item())
        span = max(vmax - vmin, 1.0e-6)
        pad = 0.08 * span
        return vmin - pad, vmax + pad

    t_xlim = _global_limits("T")
    s_xlim = _global_limits("S")

    for record in records:
        if record["hour"] not in sampled_hours:
            continue
        hour = record["hour"]
        z_c = record["z"]
        T_col = record["T"]
        S_col = record["S"]
        Kz = record["Kz_mean"]
        tau_x = record["surface_fluxes"][0].item()
        heat_flux = record["surface_fluxes"][2].item()

        fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.6), constrained_layout=True)
        axes[0].plot(T_col.detach().cpu(), z_c.detach().cpu(), color="tab:red", linewidth=2.0)
        axes[1].plot(S_col.detach().cpu(), z_c.detach().cpu(), color="tab:blue", linewidth=2.0)
        axes[0].set_title("Temperature")
        axes[1].set_title("Salinity")
        axes[0].set_xlabel("T (degC)")
        axes[1].set_xlabel("S (psu)")
        axes[0].set_ylabel("Depth (m)")
        axes[0].set_xlim(*t_xlim)
        axes[1].set_xlim(*s_xlim)
        axes[0].invert_yaxis()
        axes[1].invert_yaxis()
        fig.suptitle(
            f"Single-column hour {hour:03d} | tau_x={tau_x:.3e} | heat={heat_flux:.3e} | Kz_mean={Kz:.3e}",
            fontsize=10,
        )
        fig.savefig(output_dir / f"single_column_hour_{hour:03d}.png", dpi=140)
        plt.close(fig)
    return True


def geometric_layer_thickness(nz: int, depth: float, dz_min: float, dtype: torch.dtype) -> torch.Tensor:
    """Return geometric layer thicknesses summing to depth with minimum top dz."""

    if dz_min <= 0.0:
        raise ValueError("dz_min must be positive")
    if depth <= 0.0:
        raise ValueError("depth must be positive")
    if nz < 1:
        raise ValueError("nz must be positive")
    if nz * dz_min > depth:
        raise ValueError("nz * dz_min exceeds total depth")

    total = torch.tensor(depth, dtype=dtype)
    dz0 = torch.tensor(dz_min, dtype=dtype)
    if torch.isclose(total, torch.tensor(float(nz), dtype=dtype) * dz0):
        return torch.full((nz,), dz_min, dtype=dtype)

    # Solve for geometric ratio r >= 1 using bisection:
    # depth = dz0 * (r**nz - 1) / (r - 1)
    def series_sum(r: torch.Tensor) -> torch.Tensor:
        return dz0 * (torch.pow(r, nz) - 1.0) / (r - 1.0)

    lo = torch.tensor(1.0 + 1.0e-12, dtype=dtype)
    hi = torch.tensor(2.0, dtype=dtype)
    while series_sum(hi) < total:
        hi = hi * 2.0

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if series_sum(mid) < total:
            lo = mid
        else:
            hi = mid

    r = 0.5 * (lo + hi)
    k = torch.arange(nz, dtype=dtype)
    dz = dz0 * torch.pow(r, k)
    return dz * (total / dz.sum())


def main() -> None:
    dtype = torch.float64
    nz = 60
    depth = 200.0     # metres
    dz_min = 1.0      # metres (minimum top-layer thickness)
    dt = 3600.0       # seconds (1-hour step)
    steps = 24 * 5    # 5 simulated days

    # Build a stretched grid with finer near-surface resolution.
    dz = geometric_layer_thickness(nz, depth, dz_min, dtype)
    z_edges = torch.cat((torch.zeros((1,), dtype=dtype), torch.cumsum(dz, dim=0)))
    z_center = 0.5 * (z_edges[:-1] + z_edges[1:])
    T_profile = 4.0 + 16.0 * torch.exp(-z_center / 70.0)
    S_profile = 34.4 + 0.9 * (1.0 - torch.exp(-z_center / 90.0))
    T_initial = T_profile.clone()
    S_initial = S_profile.clone()

    model, state = make_single_column_core(
        nz,
        depth,
        T_init=T_profile,
        S_init=S_profile,
        coriolis_f=1.0e-4,
        dtype=dtype,
        vertical_diffusivity=1.0e-3,
    )

    # Replace uniform-thickness initial state with stretched-thickness state.
    u_face, v_face, _, T_state, S_state, eta = state
    h_state = dz.reshape(nz, 1, 1).clone()
    T_state = T_profile.reshape(nz, 1, 1).clone()
    S_state = S_profile.reshape(nz, 1, 1).clone()
    state = (u_face, v_face, h_state, T_state, S_state, eta)

    params = (
        torch.tensor(dt, dtype=dtype),        # dt
        torch.tensor(1.0e-4, dtype=dtype),    # viscosity
        torch.tensor(1.0e-4, dtype=dtype),    # diffusivity
        torch.tensor(1.0e-4, dtype=dtype),    # drag
        torch.tensor(2.0e-4, dtype=dtype),    # alpha (thermal expansion)
        torch.tensor(8.0e-4, dtype=dtype),    # beta  (haline contraction)
        torch.tensor(9.81, dtype=dtype),      # gravity
    )

    records = []
    current_state = state
    sampled_hours = {0, 6, 12, 18, 24, 48, 72, 96, 120}

    initial_fluxes = surface_fluxes_at_time(0.0, dtype)
    initial_mixing = vertical_mixing_provider(model, current_state, params, initial_fluxes, 0)
    records.append(
        {
            "hour": 0,
            "surface_fluxes": initial_fluxes,
            "Kz_min": min(tensor.min().item() for tensor in initial_mixing),
            "Kz_mean": sum(tensor.mean().item() for tensor in initial_mixing) / 4.0,
            "Kz_max": max(tensor.max().item() for tensor in initial_mixing),
            "vertical_mixing_cfl": 0.0,
            "state": current_state,
            "z": layer_center_depth(current_state[2]).squeeze(),
            "T": current_state[3].squeeze(),
            "S": current_state[4].squeeze(),
        }
    )

    for step in range(steps):
        fluxes = surface_fluxes_at_time(float(step) * dt, dtype)
        mixing = vertical_mixing_provider(model, current_state, params, fluxes, step)
        current_state = model.forward_forced_mixed(*current_state, *params, *fluxes, *mixing)
        mixing = vertical_mixing_provider(model, current_state, params, fluxes, step + 1)
        hour = step + 1
        wet = runtime_wet_mask(model, current_state[2])
        mixing_cfl = cgrid_vertical_mixing_cfl(current_state[2], params[0], mixing, wet).item()
        records.append(
            {
                "hour": hour,
                "surface_fluxes": fluxes,
                "Kz_min": min(tensor.min().item() for tensor in mixing),
                "Kz_mean": sum(tensor.mean().item() for tensor in mixing) / 4.0,
                "Kz_max": max(tensor.max().item() for tensor in mixing),
                "vertical_mixing_cfl": mixing_cfl,
                "state": current_state,
                "z": layer_center_depth(current_state[2]).squeeze(),
                "T": current_state[3].squeeze(),
                "S": current_state[4].squeeze(),
            }
        )

    out = current_state
    _, _, h_out, T_out, S_out, eta_out = out

    assert all(torch.isfinite(t).all() for t in out), "Non-finite output detected"

    z_c = layer_center_depth(h_out).squeeze()
    T_col = T_out.squeeze()
    S_col = S_out.squeeze()
    h_col = h_out.squeeze()

    print(f"Single-column run  nz={nz}  depth={depth} m  steps={steps}  dt={dt} s")
    print(f"  dz_min = {h_out.min().item():.4f} m, dz_max = {h_out.max().item():.4f} m")
    print(f"  eta = {eta_out.item():.4e} m")
    print("\nSelected surface-flux and mixing summary:")
    for record in records[1:]:
        if record["hour"] not in sampled_hours:
            continue
        tau_x, tau_y, heat_flux, salt_flux = record["surface_fluxes"]
        print(
            f"  hour={record['hour']:03d} "
            f"tau_x={tau_x.item():9.3e} tau_y={tau_y.item():9.3e} "
            f"heat={heat_flux.item():9.3e} salt={salt_flux.item():9.3e} "
            f"Kz(min/mean/max)={record['Kz_min']:.3e}/{record['Kz_mean']:.3e}/{record['Kz_max']:.3e} "
            f"Kz_CFL_explicit_equiv={record['vertical_mixing_cfl']:.3e}"
        )

    print("\nSelected profile snapshots:")
    for record in records:
        if record["hour"] in sampled_hours:
            t_anom = record["T"] - T_initial
            s_anom = record["S"] - S_initial
            print(
                f"  hour={record['hour']:03d} "
                f"T_sfc={record['T'][0].item():.3f} T_bot={record['T'][-1].item():.3f} "
                f"S_sfc={record['S'][0].item():.3f} S_bot={record['S'][-1].item():.3f} "
                f"dT_max={torch.max(torch.abs(t_anom)).item():.3e} "
                f"dS_max={torch.max(torch.abs(s_anom)).item():.3e}"
            )

    plot_output_dir = Path(__file__).resolve().parent / "output" / "single_column"
    plotted = maybe_save_profile_snapshots(records, plot_output_dir, sampled_hours)
    if plotted:
        print(f"\nSaved selected profile figures: {plot_output_dir}")
    else:
        print("\nProfile figures not written (set SINGLE_COLUMN_PLOT=1 and install matplotlib).")

    kz_means = torch.tensor([record["Kz_mean"] for record in records], dtype=dtype)
    print(
        "\nEnd-of-day summary: "
        f"T_mean={T_out.mean().item():.4f}, "
        f"S_mean={S_out.mean().item():.4f}, "
        f"|dT|_max={torch.max(torch.abs(T_out.squeeze() - T_initial)).item():.3e}, "
        f"|dS|_max={torch.max(torch.abs(S_out.squeeze() - S_initial)).item():.3e}, "
        f"Kz_mean(day min/mean/max)={kz_means.min().item():.3e}/"
        f"{kz_means.mean().item():.3e}/{kz_means.max().item():.3e}"
    )

    print(f"\n{'z (m)':>10}  {'T (°C)':>10}  {'S (psu)':>10}  {'h (m)':>8}")
    for k in range(nz):
        print(f"  {z_c[k].item():8.2f}  {T_col[k].item():10.4f}  {S_col[k].item():10.4f}  {h_col[k].item():8.4f}")


if __name__ == "__main__":
    main()
