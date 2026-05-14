"""Single-column KPP-like TLM/adjoint impulse response.

Places a final-time temperature cotangent impulse in the middle of the water
column, integrates it backward with reverse-mode autodiff, then integrates the
resulting initial perturbation forward with the tangent-linear model.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

from torchzcore import (
    CGridOceanCore,
    KppLikeConfig,
    cgrid_u_face_to_cell,
    cgrid_v_face_to_cell,
    inner_product,
    kpp_like_vertical_mixing,
    layer_center_depth,
)
from torchzcore.single_column import make_single_column_core


HGRID_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_hgrid.nc")
TOPOG_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_topog.nc")
RESTART_PATH = Path("/home/gvernier/sandboxes/soca/test/Data/72x35x25/restarts/MOM.res.nc")
FALLBACK_RESTART_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/MOM.res.nc")
MIN_ACTIVE_THICKNESS = 1.0
MAX_COLUMN_DEPTH = 200.0
KPP_CONFIG = KppLikeConfig(K_background=5.0e-5, K_surface=2.0e-4)


def runtime_wet_mask(model, h: torch.Tensor) -> torch.Tensor:
    if model.wet_mask.numel() == 0:
        return torch.ones_like(h)
    return model.wet_mask.to(dtype=h.dtype, device=h.device)


def surface_fluxes_at_time(seconds: float, dtype: torch.dtype, wind_scale: float = 1.0, heat_scale: float = 1.0):
    day_fraction = (seconds % 86400.0) / 86400.0
    phase = 2.0 * torch.pi * torch.tensor(day_fraction, dtype=dtype)
    solar = torch.clamp(torch.sin(phase - 0.5 * torch.pi), min=0.0)
    wind_pulse = 0.5 + 0.5 * torch.sin(phase + 0.25)
    cooling = torch.clamp(0.35 - solar, min=0.0)
    tau_x = wind_scale * (1.0e-2 + 2.0e-2 * wind_pulse)
    tau_y = 0.35 * tau_x
    heat_flux = heat_scale * (1.2e-5 * solar - 5.0e-6 * cooling)
    salt_flux = heat_scale * -1.0e-7 * torch.clamp(torch.sin(phase + 1.2), min=0.0)
    shape = (1, 1)
    return (
        torch.full(shape, tau_x.item(), dtype=dtype),
        torch.full(shape, tau_y.item(), dtype=dtype),
        torch.full(shape, heat_flux.item(), dtype=dtype),
        torch.full(shape, salt_flux.item(), dtype=dtype),
    )


def realistic_params(dtype: torch.dtype, dt: float):
    return (
        torch.tensor(dt, dtype=dtype),
        torch.tensor(2.0e-3, dtype=dtype),
        torch.tensor(1.0e-3, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(8.0e-4, dtype=dtype),
        torch.tensor(9.81, dtype=dtype),
    )


def column_step(model, state, runtime_params, fluxes, kpp_config: KppLikeConfig):
    vertical_mixing = kpp_like_vertical_mixing(
        state,
        runtime_params,
        fluxes,
        runtime_wet_mask(model, state[2]),
        model.periodic_x,
        model.t_ref,
        model.s_ref,
        model.h_eps,
        kpp_config,
    )
    return model.forward_forced_mixed(*state, *runtime_params, *fluxes, *vertical_mixing)


def zero_state_like(state):
    return tuple(torch.zeros_like(tensor) for tensor in state)


def state_norm(state) -> torch.Tensor:
    return sum(tensor.square().sum() for tensor in state).sqrt()


def select_deep_realistic_column(h: torch.Tensor, min_thickness: float = MIN_ACTIVE_THICKNESS) -> tuple[int, int]:
    wet = h >= min_thickness
    depth = torch.sum(h * wet.to(dtype=h.dtype), dim=0)
    wet_count = torch.sum(wet.to(dtype=h.dtype), dim=0)
    if torch.max(wet_count) <= 0.0:
        raise ValueError("restart contains no active wet column")
    ny, nx = depth.shape
    max_depth = torch.max(depth)
    candidates = torch.nonzero(depth >= max_depth - torch.finfo(h.dtype).eps, as_tuple=False)
    center = torch.tensor([(ny - 1) / 2.0, (nx - 1) / 2.0], dtype=torch.float64, device=h.device)
    distance = (candidates.to(dtype=torch.float64) - center).square().sum(dim=1)
    selected = candidates[torch.argmin(distance)]
    return int(selected[0].item()), int(selected[1].item())


def extract_single_column(full_model, full_state, j: int, i: int):
    u_face, v_face, h, T, S, eta = full_state
    dtype = h.dtype
    h_profile = h[:, j, i].clone()
    cumulative = torch.cumsum(h_profile, dim=0)
    if cumulative.numel() == 0:
        raise ValueError("selected column has no vertical levels")

    if cumulative[-1].item() <= 0.0:
        raise ValueError("selected column has zero depth")

    if cumulative[-1].item() <= MAX_COLUMN_DEPTH:
        nz_keep = int(h.size(0))
    else:
        nz_keep = int(torch.searchsorted(cumulative, torch.tensor(MAX_COLUMN_DEPTH, dtype=dtype, device=h.device)).item()) + 1

    nz_keep = max(1, min(nz_keep, int(h.size(0))))
    h_trunc = h_profile[:nz_keep].clone()
    cumulative_trunc = torch.cumsum(h_trunc, dim=0)
    if cumulative_trunc[-1].item() > MAX_COLUMN_DEPTH:
        excess = cumulative_trunc[-1] - torch.tensor(MAX_COLUMN_DEPTH, dtype=dtype, device=h.device)
        h_trunc[-1] = torch.clamp(h_trunc[-1] - excess, min=0.0)

    depth = float(h_trunc.sum().item())
    coriolis_f = float(full_model.coriolis[j, i].item())
    model, template_state = make_single_column_core(
        nz_keep,
        max(depth, 1.0),
        coriolis_f=coriolis_f,
        dtype=dtype,
        vertical_diffusivity=full_model.vertical_diffusivity,
        barotropic_substeps=full_model.barotropic_substeps,
        barotropic_damping=full_model.barotropic_damping,
        tracer_advection=full_model.tracer_advection,
    )
    u_cell = cgrid_u_face_to_cell(u_face, full_model.periodic_x)[:nz_keep, j : j + 1, i : i + 1]
    v_cell = cgrid_v_face_to_cell(v_face)[:nz_keep, j : j + 1, i : i + 1]
    v_col = v_cell.expand(-1, 2, -1).contiguous()
    _, _, _, _, _, eta_template = template_state
    h_col = h_trunc.reshape(nz_keep, 1, 1)
    wet = (h_col >= MIN_ACTIVE_THICKNESS).to(dtype=dtype)
    model.wet_mask = wet
    state = (
        u_cell.clone() * wet,
        v_col.clone() * torch.cat((wet[:, 0:1, :], wet[:, 0:1, :]), dim=1),
        h_col,
        T[:nz_keep, j : j + 1, i : i + 1].clone() * wet,
        S[:nz_keep, j : j + 1, i : i + 1].clone() * wet,
        eta[j : j + 1, i : i + 1].clone() if eta.numel() > 0 else eta_template,
    )
    return model, state


def build_realistic_column(dtype: torch.dtype):
    restart_path = RESTART_PATH if RESTART_PATH.exists() else FALLBACK_RESTART_PATH
    if not (HGRID_PATH.exists() and TOPOG_PATH.exists() and restart_path.exists()):
        raise FileNotFoundError("MOM6 hgrid/topography/restart files are not all available")
    full_model, full_state = CGridOceanCore.from_mom6_dataset_files(
        HGRID_PATH,
        TOPOG_PATH,
        restart_path,
        vertical_diffusivity=0.0,
        barotropic_substeps=40,
        tracer_advection="plm",
        dtype=dtype,
    )
    j, i = select_deep_realistic_column(full_state[2])
    model, state = extract_single_column(full_model, full_state, j, i)
    kpp_config = KppLikeConfig(K_background=5.0e-5, K_surface=5.0e-4, wind_mixing_scale=0.35)
    runtime_params = realistic_params(dtype, 3600.0)
    metadata = {
        "case": "MOM6 restart upper-ocean column",
        "column_j": torch.tensor(j),
        "column_i": torch.tensor(i),
        "depth": torch.sum(state[2] * runtime_wet_mask(model, state[2])).detach(),
        "wind_scale": torch.tensor(0.75, dtype=dtype),
        "heat_scale": torch.tensor(0.5, dtype=dtype),
    }
    return model, state, runtime_params, 3600.0, kpp_config, metadata





def background_trajectory(model, initial_state, runtime_params, dt: float, steps: int, kpp_config: KppLikeConfig, metadata):
    states = [tuple(tensor.detach() for tensor in initial_state)]
    fluxes = []
    current = initial_state
    dtype = initial_state[0].dtype
    wind_scale = float(metadata["wind_scale"].item())
    heat_scale = float(metadata["heat_scale"].item())
    for step in range(steps):
        forcing = surface_fluxes_at_time(float(step) * dt, dtype, wind_scale=wind_scale, heat_scale=heat_scale)
        fluxes.append(forcing)
        current = column_step(model, current, runtime_params, forcing, kpp_config)
        states.append(tuple(tensor.detach() for tensor in current))
    return states, fluxes


def final_temperature_impulse(template_state, level: int):
    cotangent = list(zero_state_like(template_state))
    impulse = torch.zeros_like(template_state[3])
    impulse[level, 0, 0] = 1.0
    cotangent[3] = impulse
    return tuple(cotangent)


def adjoint_backward_trajectory(model, states, runtime_params, fluxes, final_cotangent, kpp_config: KppLikeConfig):
    steps = len(fluxes)
    adjoints = [zero_state_like(states[0]) for _ in range(steps + 1)]
    cotangent = tuple(tensor.detach() for tensor in final_cotangent)
    adjoints[steps] = cotangent
    debug = os.environ.get("DEBUG_ADJOINT", "").strip().lower() == "true"
    if debug:
        print(f"adjoint step {steps}: S max={cotangent[4].abs().max().item():.6e}")
    for step in range(steps - 1, -1, -1):
        primal = tuple(tensor.detach().clone().requires_grad_(True) for tensor in states[step])
        output = column_step(model, primal, runtime_params, fluxes[step], kpp_config)
        grads = torch.autograd.grad(output, primal, grad_outputs=cotangent, allow_unused=True)
        cotangent = tuple(torch.zeros_like(value) if grad is None else grad.detach() for value, grad in zip(primal, grads))
        adjoints[step] = cotangent
        if debug:
            print(f"adjoint step {step}: S max={cotangent[4].abs().max().item():.6e}, primal S max={primal[4].abs().max().item():.6e}")
    return adjoints


def tlm_forward_trajectory(model, states, runtime_params, fluxes, initial_tangent, kpp_config: KppLikeConfig):
    tangents = [tuple(tensor.detach() for tensor in initial_tangent)]
    tangent = tangents[0]
    for step, forcing in enumerate(fluxes):
        primal = tuple(tensor.detach() for tensor in states[step])

        def step_fn(*inputs):
            return column_step(model, inputs, runtime_params, forcing, kpp_config)

        _, tangent = torch.autograd.functional.jvp(step_fn, primal, tangent, create_graph=False, strict=False)
        tangent = tuple(tensor.detach() for tensor in tangent)
        tangents.append(tangent)
    return tangents


def selected_steps(steps: int) -> list[int]:
    return list(range(steps + 1))


def save_profile_png(
    path: Path,
    z: torch.Tensor,
    temperature_profile: torch.Tensor,
    salinity_profile: torch.Tensor,
    background_temperature: torch.Tensor,
    background_salinity: torch.Tensor,
    title: str,
    temperature_limit: float,
    salinity_limit: float,
    plt,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.2), constrained_layout=True, sharey=True)
    panels = (
        (axes[0], temperature_profile, "T perturbation", temperature_limit, "tab:red"),
        (axes[1], salinity_profile, "S perturbation", salinity_limit, "tab:blue"),
    )
    for ax, profile, xlabel, xlimit, color in panels:
        ax.plot(profile.detach().cpu(), z.detach().cpu(), color=color, linewidth=2.0)
        ax.axvline(0.0, color="0.35", linewidth=0.8)
        ax.set_xlim(-xlimit, xlimit)
        ax.set_xlabel(xlabel)
        ax.grid(True, which="both", linestyle=":", linewidth=0.5)

    # Background stratification panel with twin axes (T bottom, S top).
    bg_t_ax = axes[2]
    bg_s_ax = bg_t_ax.twiny()
    t_line, = bg_t_ax.plot(background_temperature.detach().cpu(), z.detach().cpu(), color="tab:red", linewidth=2.0, label="T")
    s_line, = bg_s_ax.plot(background_salinity.detach().cpu(), z.detach().cpu(), color="tab:blue", linewidth=2.0, label="S")
    t_bg_min = float(background_temperature.min().item())
    t_bg_max = float(background_temperature.max().item())
    s_bg_min = float(background_salinity.min().item())
    s_bg_max = float(background_salinity.max().item())
    t_bg_pad = max(1.0e-6, 0.05 * (t_bg_max - t_bg_min))
    s_bg_pad = max(1.0e-6, 0.05 * (s_bg_max - s_bg_min))
    bg_t_ax.set_xlim(t_bg_min - t_bg_pad, t_bg_max + t_bg_pad)
    bg_s_ax.set_xlim(s_bg_min - s_bg_pad, s_bg_max + s_bg_pad)
    bg_t_ax.set_xlabel("background T")
    bg_s_ax.set_xlabel("background S")
    bg_t_ax.set_title("background")
    bg_t_ax.grid(True, which="both", linestyle=":", linewidth=0.5)
    bg_t_ax.legend([t_line, s_line], ["T", "S"], loc="best")

    axes[0].set_ylabel("depth (m)")
    axes[0].invert_yaxis()
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_summary_png(
    path: Path,
    z: torch.Tensor,
    adjoints,
    tangents,
    background_states,
    dt: float,
    residual: torch.Tensor,
    plt,
) -> None:
    adj_T = torch.stack([state[3].squeeze() for state in adjoints])
    adj_S = torch.stack([state[4].squeeze() for state in adjoints])
    tlm_T = torch.stack([state[3].squeeze() for state in tangents])
    tlm_S = torch.stack([state[4].squeeze() for state in tangents])
    time_hours = torch.arange(adj_T.size(0), dtype=z.dtype) * (dt / 3600.0)
    t_vmax = torch.clamp(torch.maximum(adj_T.abs().max(), tlm_T.abs().max()), min=torch.tensor(1.0e-16, dtype=z.dtype))
    s_vmax = torch.clamp(torch.maximum(adj_S.abs().max(), tlm_S.abs().max()), min=torch.tensor(1.0e-16, dtype=z.dtype))

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.0), constrained_layout=True, sharey=True)
    for ax, field, title, vmax in (
        (axes[0, 0], adj_T, "adjoint T sensitivity", t_vmax),
        (axes[0, 1], tlm_T, "TLM T perturbation", t_vmax),
        (axes[1, 0], adj_S, "adjoint S sensitivity", s_vmax),
        (axes[1, 1], tlm_S, "TLM S perturbation", s_vmax),
    ):
        image = ax.pcolormesh(
            time_hours.detach().cpu(),
            z.detach().cpu(),
            field.transpose(0, 1).detach().cpu(),
            shading="auto",
            cmap="coolwarm",
            vmin=-float(vmax.item()),
            vmax=float(vmax.item()),
        )
        ax.set_title(title)
        ax.set_xlabel("trajectory time (hours)")
        ax.set_ylabel("depth (m)")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    bg_profiles = (
        (axes[0, 2], background_states[0], "background at t=0.0 h"),
        (axes[1, 2], background_states[-1], f"background at t={time_hours[-1].item():.1f} h"),
    )

    bg_T = torch.stack((background_states[0][3].squeeze(), background_states[-1][3].squeeze()))
    bg_S = torch.stack((background_states[0][4].squeeze(), background_states[-1][4].squeeze()))
    T_min = float(bg_T.min().item())
    T_max = float(bg_T.max().item())
    S_min = float(bg_S.min().item())
    S_max = float(bg_S.max().item())
    T_pad = max(1.0e-6, 0.05 * (T_max - T_min))
    S_pad = max(1.0e-6, 0.05 * (S_max - S_min))

    for ax, bg_state, title in bg_profiles:
        T_bg = bg_state[3].squeeze()
        S_bg = bg_state[4].squeeze()
        ax_s = ax.twiny()

        line_t, = ax.plot(T_bg.detach().cpu(), z.detach().cpu(), color="tab:red", linewidth=2.0, label="T")
        line_s, = ax_s.plot(S_bg.detach().cpu(), z.detach().cpu(), color="tab:blue", linewidth=2.0, label="S")

        ax.set_xlim(T_min - T_pad, T_max + T_pad)
        ax_s.set_xlim(S_min - S_pad, S_max + S_pad)
        ax.set_xlabel("temperature")
        ax_s.set_xlabel("salinity")
        ax.set_ylabel("depth (m)")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle=":", linewidth=0.5)

        if ax is axes[1, 2]:
            ax.legend([line_t, line_s], ["T", "S"], loc="best")

    axes[0, 0].invert_yaxis()
    fig.suptitle(f"linearized vertical column impulse, dot residual {residual.item():.3e}")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_plots(output_dir: Path, z: torch.Tensor, adjoints, tangents, background_states, dt: float, residual: torch.Tensor) -> list[Path]:
    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/mom6torch-matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    for path in output_dir.glob("*.png"):
        path.unlink()
    written: list[Path] = []
    steps = len(tangents) - 1
    temp_limit = float(
        torch.clamp(
            torch.maximum(
                torch.stack([state[3].abs().max() for state in adjoints]).max(),
                torch.stack([state[3].abs().max() for state in tangents]).max(),
            ),
            min=1.0e-16,
        ).item()
    )
    salinity_limit = float(
        torch.clamp(
            torch.maximum(
                torch.stack([state[4].abs().max() for state in adjoints]).max(),
                torch.stack([state[4].abs().max() for state in tangents]).max(),
            ),
            min=1.0e-16,
        ).item()
    )
    for step in selected_steps(steps):
        adj_path = output_dir / f"adjoint_backward_t{step:03d}.png"
        tlm_path = output_dir / f"tlm_forward_t{step:03d}.png"
        hour = step * dt / 3600.0
        save_profile_png(
            adj_path,
            z,
            adjoints[step][3].squeeze(),
            adjoints[step][4].squeeze(),
            background_states[step][3].squeeze(),
            background_states[step][4].squeeze(),
            f"adjoint state at hour {hour:.1f}",
            temp_limit,
            salinity_limit,
            plt,
        )
        save_profile_png(
            tlm_path,
            z,
            tangents[step][3].squeeze(),
            tangents[step][4].squeeze(),
            background_states[step][3].squeeze(),
            background_states[step][4].squeeze(),
            f"TLM state at hour {hour:.1f}",
            temp_limit,
            salinity_limit,
            plt,
        )
        written.extend((adj_path, tlm_path))
    summary_path = output_dir / "vertical_column_impulse_summary.png"
    save_summary_png(summary_path, z, adjoints, tangents, background_states, dt, residual, plt)
    written.append(summary_path)
    return written


def main() -> None:
    dtype = torch.float64
    steps = int(os.environ.get("VERTICAL_COLUMN_IMPULSE_STEPS", "24"))
    model, initial_state, runtime_params, dt, kpp_config, metadata = build_realistic_column(dtype)
    states, fluxes = background_trajectory(model, initial_state, runtime_params, dt, steps, kpp_config, metadata)
    impulse_level = 0
    final_cotangent = final_temperature_impulse(states[-1], impulse_level)

    if os.environ.get("DEBUG_ADJOINT", "").strip().lower() == "true":
        print(f"\n=== ADJOINT BACKWARD PASS DEBUG ===")
        print(f"initial state[0] S max: {states[0][4].abs().max().item():.6e}")
        print(f"initial state[0] S norm: {states[0][4].norm().item():.6e}")
        print(f"final state[{steps}] S max: {states[-1][4].abs().max().item():.6e}")
        print(f"final_cotangent T max: {final_cotangent[3].abs().max().item():.6e}")
        print(f"final_cotangent S max: {final_cotangent[4].abs().max().item():.6e}")

    adjoints = adjoint_backward_trajectory(model, states, runtime_params, fluxes, final_cotangent, kpp_config)
    tangents = tlm_forward_trajectory(model, states, runtime_params, fluxes, adjoints[0], kpp_config)

    tlm_dot = inner_product(tangents[-1], final_cotangent)
    adjoint_dot = inner_product(adjoints[0], adjoints[0])
    residual = torch.abs(tlm_dot - adjoint_dot) / torch.clamp(
        torch.maximum(torch.abs(tlm_dot), torch.abs(adjoint_dot)),
        min=torch.finfo(dtype).eps,
    )

    z = layer_center_depth(states[0][2]).squeeze()
    output_dir = Path(__file__).resolve().parent / "output" / "vertical_column_impulse"
    written = write_plots(output_dir, z, adjoints, tangents, states, dt, residual)

    print(
        "vertical-column impulse response: "
        f"case={metadata['case']} nz={states[0][2].size(0)} "
        f"depth={metadata['depth'].item():.3f} m steps={steps} dt={dt:.1f} s"
    )
    if int(metadata["column_j"].item()) >= 0:
        print(f"MOM6 source column: j={int(metadata['column_j'].item())} i={int(metadata['column_i'].item())}")
    print(f"temperature cotangent impulse: level={impulse_level} depth={z[impulse_level].item():.3f} m")
    print(f"KPP background/surface: {kpp_config.K_background:.3e}/{kpp_config.K_surface:.3e} m2/s")
    print(f"forcing wind/heat scale: {metadata['wind_scale'].item():.3f}/{metadata['heat_scale'].item():.3f}")
    print(f"initial adjoint norm: {state_norm(adjoints[0]).item():.6e}")
    print(f"final TLM norm: {state_norm(tangents[-1]).item():.6e}")
    print(f"TLM dot: {tlm_dot.item():.6e}")
    print(f"adjoint dot: {adjoint_dot.item():.6e}")
    print(f"dot-product residual: {residual.item():.6e}")
    if written:
        print(f"saved {len(written)} PNG files: {output_dir}")
    else:
        print("PNG files not written because matplotlib is unavailable.")


if __name__ == "__main__":
    main()
