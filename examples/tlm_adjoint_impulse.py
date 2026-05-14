from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml

from torchzcore import (
    CGridOceanCore,
    cgrid_u_face_to_cell,
    cgrid_v_face_to_cell,
    inner_product,
    layer_center_depth,
    load_mom6_hgrid,
)

from realistic_run import (
    apply_min_active_thickness,
    mom6_cell_lonlat,
)


def load_config(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def runtime_params(config, dtype: torch.dtype):
    p = config["parameters"]
    return (
        torch.tensor(float(p["dt"]), dtype=dtype),
        torch.tensor(float(p["viscosity"]), dtype=dtype),
        torch.tensor(float(p["diffusivity"]), dtype=dtype),
        torch.tensor(float(p["drag"]), dtype=dtype),
        torch.tensor(float(p["alpha"]), dtype=dtype),
        torch.tensor(float(p["beta"]), dtype=dtype),
        torch.tensor(float(p["gravity"]), dtype=dtype),
    )


def load_case(config):
    hgrid_path = Path(config["fixtures"]["hgrid_path"]).expanduser()
    topog_path = Path(config["fixtures"]["topog_path"]).expanduser()
    restart_path = Path(config["fixtures"]["restart_path"]).expanduser()
    model_config = config["model"]

    hgrid = load_mom6_hgrid(hgrid_path)
    model, state = CGridOceanCore.from_mom6_dataset_files(
        hgrid_path,
        topog_path,
        restart_path,
        vertical_diffusivity=float(model_config["vertical_diffusivity"]),
        barotropic_substeps=int(model_config["barotropic_substeps"]),
        tracer_advection=str(model_config["tracer_advection"]),
    )
    model, state = apply_min_active_thickness(model, state, float(config["run"]["min_active_thickness"]))
    lon2d, lat2d = mom6_cell_lonlat(hgrid)
    return model, state, lon2d, lat2d, state[2].sum(dim=0), "MOM6 hgrid/topography/restart"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    return parser.parse_args()


def wet_center(wet: torch.Tensor) -> tuple[int, int]:
    ny, nx = wet.shape
    wet_indices = torch.nonzero(wet, as_tuple=False)
    if wet_indices.numel() == 0:
        return ny // 2, nx // 2
    target = torch.tensor([(ny - 1) / 2.0, (nx - 1) / 2.0], dtype=torch.float64)
    distance = (wet_indices.to(dtype=torch.float64) - target).square().sum(dim=1)
    selected = wet_indices[torch.argmin(distance)]
    return int(selected[0].item()), int(selected[1].item())


def gaussian_cell_impulse(
    template: torch.Tensor,
    lon: torch.Tensor,
    lat: torch.Tensor,
    wet: torch.Tensor,
    center_j: int,
    center_i: int,
    width_degrees: float,
) -> torch.Tensor:
    dlon = torch.remainder(lon - lon[center_j, center_i] + 180.0, 360.0) - 180.0
    dlat = lat - lat[center_j, center_i]
    gaussian = torch.exp(-(dlon.square() + dlat.square()) / (2.0 * width_degrees * width_degrees))
    gaussian = gaussian * wet.to(dtype=template.dtype)
    gaussian = gaussian / torch.clamp(gaussian.abs().max(), min=torch.finfo(template.dtype).eps)
    return gaussian.to(dtype=template.dtype)


def localized_state_like(
    state,
    lon: torch.Tensor,
    lat: torch.Tensor,
    target: str,
    level: int = 0,
    width_degrees: float = 8.0,
):
    wet = state[2][level] > 0.0
    center_j, center_i = wet_center(wet)
    impulse_2d = gaussian_cell_impulse(state[3][level], lon, lat, wet, center_j, center_i, width_degrees)
    values = list(tuple(torch.zeros_like(tensor) for tensor in state))
    if target == "T":
        values[3] = values[3].clone()
        values[3][level] = impulse_2d
    elif target == "eta":
        values[5] = 0.1 * impulse_2d
    else:
        raise ValueError(f"unsupported target: {target}")
    return tuple(values), impulse_2d, (center_j, center_i)


def localized_cotangent_from_config(state, lon: torch.Tensor, lat: torch.Tensor, config):
    target = str(config["run"]["impulse_target"])
    level = int(config["run"]["impulse_level"])
    width_degrees = float(config["run"]["impulse_width_degrees"])
    return localized_state_like(state, lon, lat, target=target, level=level, width_degrees=width_degrees)


def plot_land(ax, lon: torch.Tensor, lat: torch.Tensor, wet_mask: torch.Tensor, plt, color: float) -> None:
    land = (~wet_mask).to(dtype=lat.dtype)
    land_overlay = torch.where(land > 0.5, torch.ones_like(land), torch.nan * torch.ones_like(land))
    ax.pcolormesh(
        lon.detach().cpu(),
        lat.detach().cpu(),
        land_overlay.detach().cpu(),
        shading="auto",
        cmap="gray_r",
        vmin=0.0,
        vmax=1.0 / max(color, 1.0e-6),
    )
    ax.contour(
        lon.detach().cpu(),
        lat.detach().cpu(),
        wet_mask.to(dtype=lat.dtype).detach().cpu(),
        levels=[0.5],
        colors="black",
        linewidths=0.45,
    )


def plot_field(fig, ax, lon, lat, field, title: str, cmap: str, wet_mask=None, plt=None, continent_color: float = 0.82, vmax=None):
    kwargs = {}
    if vmax is not None:
        kwargs = {"vmin": -vmax, "vmax": vmax}
    image = ax.pcolormesh(
        lon.detach().cpu(),
        lat.detach().cpu(),
        field.detach().cpu(),
        shading="auto",
        cmap=cmap,
        **kwargs,
    )
    if wet_mask is not None and plt is not None:
        plot_land(ax, lon, lat, wet_mask, plt, continent_color)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def background_trajectory(model, state, runtime_params, steps: int):
    states = [tuple(tensor.detach() for tensor in state)]
    current = state
    for _ in range(steps):
        current = model(*current, *runtime_params)
        states.append(tuple(tensor.detach() for tensor in current))
    return states


def tlm_trajectory(model, background_states, runtime_params, initial_tangent):
    tangents = [tuple(tensor.detach() for tensor in initial_tangent)]
    tangent = tangents[0]
    for step in range(len(background_states) - 1):
        primal = tuple(tensor.detach() for tensor in background_states[step])

        def step_fn(*inputs):
            return model(*inputs, *runtime_params)

        _, tangent = torch.autograd.functional.jvp(step_fn, primal, tangent, create_graph=False, strict=False)
        tangent = tuple(tensor.detach() for tensor in tangent)
        tangents.append(tangent)
    return tangents


def adjoint_trajectory(model, background_states, runtime_params, final_cotangent):
    steps = len(background_states) - 1
    adjoints = [tuple(torch.zeros_like(tensor) for tensor in background_states[0]) for _ in range(steps + 1)]
    cotangent = tuple(tensor.detach() for tensor in final_cotangent)
    adjoints[steps] = cotangent
    for step in range(steps - 1, -1, -1):
        primal = tuple(tensor.detach().clone().requires_grad_(True) for tensor in background_states[step])
        outputs = model(*primal, *runtime_params)
        grads = torch.autograd.grad(outputs, primal, grad_outputs=cotangent, allow_unused=True)
        cotangent = tuple(torch.zeros_like(value) if grad is None else grad.detach() for value, grad in zip(primal, grads))
        adjoints[step] = cotangent
    return adjoints


def _surface_perturbation_fields(state):
    return {
        "T": state[3][0],
        "S": state[4][0],
        "u": cgrid_u_face_to_cell(state[0], periodic_x=True)[0],
        "v": cgrid_v_face_to_cell(state[1])[0],
        "eta": state[5],
    }


def perturbation_color_scales(tlm_states, adjoint_states) -> dict[str, float]:
    scales: dict[str, float] = {"T": 1.0e-16, "S": 1.0e-16, "u": 1.0e-16, "v": 1.0e-16, "eta": 1.0e-16}
    for state in list(tlm_states) + list(adjoint_states):
        fields = _surface_perturbation_fields(state)
        for name in scales:
            scales[name] = max(scales[name], float(fields[name].abs().max().item()))
    return scales


def save_perturbation_state_png(
    path: Path,
    lon: torch.Tensor,
    lat: torch.Tensor,
    perturbation_state,
    background_state,
    scales: dict[str, float],
    plot_config: dict,
    title: str,
    plt,
) -> None:
    u_cell = cgrid_u_face_to_cell(perturbation_state[0], periodic_x=True)[0]
    v_cell = cgrid_v_face_to_cell(perturbation_state[1])[0]
    t_cell = perturbation_state[3][0]
    s_cell = perturbation_state[4][0]
    eta = perturbation_state[5]

    fields = (
        (t_cell, "T perturbation", "coolwarm"),
        (s_cell, "S perturbation", "coolwarm"),
        (u_cell, "u perturbation", "coolwarm"),
        (v_cell, "v perturbation", "coolwarm"),
        (eta, "eta perturbation", "coolwarm"),
    )

    wet_mask = (background_state[2].sum(dim=0) > 0.0)
    continent_color = float(plot_config["continent_color"])

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.2), constrained_layout=True)
    for ax, (field, label, cmap) in zip(axes.flat, fields):
        if label.startswith("T"):
            vmax = scales["T"]
        elif label.startswith("S"):
            vmax = scales["S"]
        elif label.startswith("u"):
            vmax = scales["u"]
        elif label.startswith("v"):
            vmax = scales["v"]
        else:
            vmax = scales["eta"]
        image = ax.pcolormesh(
            lon.detach().cpu(),
            lat.detach().cpu(),
            field.detach().cpu(),
            shading="auto",
            cmap=cmap,
            vmin=-vmax,
            vmax=vmax,
        )
        plot_land(ax, lon, lat, wet_mask, plt, continent_color)
        ax.set_title(label)
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    # Hide unused sixth panel now that topography is overlaid on all variable maps.
    axes[1, 2].axis("off")

    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_trajectory_plots(
    output_dir: Path,
    lon: torch.Tensor,
    lat: torch.Tensor,
    background_states,
    tlm_states,
    adjoint_states,
    dt: float,
    plot_config: dict,
    plt,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("*.png"):
        old.unlink()

    scale_factor = float(plot_config["horizontal_color_scale"])
    scales = {key: max(value * scale_factor, 1.0e-16) for key, value in perturbation_color_scales(tlm_states, adjoint_states).items()}
    written: list[Path] = []
    for step in range(len(tlm_states)):
        hour = step * dt / 3600.0
        tlm_path = output_dir / f"tlm_state_t{step:03d}.png"
        adj_path = output_dir / f"adjoint_state_t{step:03d}.png"
        save_perturbation_state_png(
            tlm_path,
            lon,
            lat,
            tlm_states[step],
            background_states[step],
            scales,
            plot_config,
            f"TLM perturbation state at hour {hour:.1f}",
            plt,
        )
        save_perturbation_state_png(
            adj_path,
            lon,
            lat,
            adjoint_states[step],
            background_states[step],
            scales,
            plot_config,
            f"Adjoint perturbation state at hour {hour:.1f}",
            plt,
        )
        written.extend((tlm_path, adj_path))
    return written


def equatorial_index(lat: torch.Tensor) -> int:
    lat_row = lat[:, 0] if lat.dim() == 2 else lat
    return int(torch.argmin(torch.abs(lat_row)).item())


def _equatorial_section_fields(state, j_eq: int):
    u_sec = cgrid_u_face_to_cell(state[0], periodic_x=True)[:, j_eq, :]
    v_sec = cgrid_v_face_to_cell(state[1])[:, j_eq, :]
    t_sec = state[3][:, j_eq, :]
    s_sec = state[4][:, j_eq, :]
    eta_line = state[5][j_eq, :]
    z_sec = layer_center_depth(state[2])[:, j_eq, :]
    return {
        "T": t_sec,
        "S": s_sec,
        "u": u_sec,
        "v": v_sec,
        "eta": eta_line,
        "z": z_sec,
    }


def equatorial_line_scales(tlm_states, adjoint_states, j_eq: int) -> dict[str, float]:
    scales = {"eta": 1.0e-16}
    for state in list(tlm_states) + list(adjoint_states):
        fields = _equatorial_section_fields(state, j_eq)
        scales["eta"] = max(scales["eta"], float(fields["eta"].abs().max().item()))
    return scales


def save_equatorial_section_png(
    path: Path,
    lon: torch.Tensor,
    perturbation_state,
    background_state,
    j_eq: int,
    map_scales: dict[str, float],
    line_scales: dict[str, float],
    title: str,
    plt,
) -> None:
    lon_row = lon[j_eq, :]
    fields = _equatorial_section_fields(perturbation_state, j_eq)
    z_background = layer_center_depth(background_state[2])[:, j_eq, :]
    # Use a deep-ocean vertical coordinate for section plotting; averaging over
    # longitude (including land) artificially compresses depths.
    z_1d = z_background.max(dim=1).values
    depth_row = background_state[2].sum(dim=0)[j_eq, :]
    wet_section = background_state[2][:, j_eq, :] > 0.0

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.2), constrained_layout=True)
    section_specs = (
        (fields["T"], "T", "T equatorial section"),
        (fields["S"], "S", "S equatorial section"),
        (fields["u"], "u", "u equatorial section"),
        (fields["v"], "v", "v equatorial section"),
    )

    for ax, (field, key, label) in zip((axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0]), section_specs):
        vmax = map_scales[key]
        field_plot = torch.where(wet_section, field, torch.nan)
        image = ax.pcolormesh(
            lon_row.detach().cpu(),
            z_1d.detach().cpu(),
            field_plot.detach().cpu(),
            shading="auto",
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
        )
        ax.set_title(label)
        ax.set_xlabel("longitude")
        ax.set_ylabel("depth (m)")
        ax.plot(lon_row.detach().cpu(), depth_row.detach().cpu(), color="black", linewidth=1.8)
        ax.invert_yaxis()
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    eta_ax = axes[1, 1]
    eta_ax.plot(lon_row.detach().cpu(), fields["eta"].detach().cpu(), color="tab:purple", linewidth=2.0)
    eta_ax.axhline(0.0, color="0.35", linewidth=0.8)
    eta_ax.set_xlim(float(lon_row.min().item()), float(lon_row.max().item()))
    eta_ax.set_ylim(-line_scales["eta"], line_scales["eta"])
    eta_ax.set_title("eta equatorial section")
    eta_ax.set_xlabel("longitude")
    eta_ax.set_ylabel("eta perturbation")
    eta_ax.grid(True, which="both", linestyle=":", linewidth=0.5)

    axes[1, 2].axis("off")

    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_equatorial_section_plots(
    output_dir: Path,
    lon: torch.Tensor,
    lat: torch.Tensor,
    background_states,
    tlm_states,
    adjoint_states,
    dt: float,
    plt,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("*.png"):
        old.unlink()

    j_eq = equatorial_index(lat)
    map_scales = perturbation_color_scales(tlm_states, adjoint_states)
    line_scales = equatorial_line_scales(tlm_states, adjoint_states, j_eq)

    written: list[Path] = []
    for step in range(len(tlm_states)):
        hour = step * dt / 3600.0
        tlm_path = output_dir / f"tlm_equator_t{step:03d}.png"
        adj_path = output_dir / f"adjoint_equator_t{step:03d}.png"
        save_equatorial_section_png(
            tlm_path,
            lon,
            tlm_states[step],
            background_states[step],
            j_eq,
            map_scales,
            line_scales,
            f"TLM equatorial sections at hour {hour:.1f}",
            plt,
        )
        save_equatorial_section_png(
            adj_path,
            lon,
            adjoint_states[step],
            background_states[step],
            j_eq,
            map_scales,
            line_scales,
            f"Adjoint equatorial sections at hour {hour:.1f}",
            plt,
        )
        written.extend((tlm_path, adj_path))
    return written


def run(config) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mom6torch-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = int(config["run"]["impulse_steps"])
    min_active_thickness = float(config["run"]["min_active_thickness"])
    plot_config = config["plot"]
    model, state, lon, lat, topography, grid_name = load_case(config)
    params = runtime_params(config, state[0].dtype)
    dt = float(params[0].item())
    total_seconds = dt * float(steps)
    background_states = background_trajectory(model, state, params, steps=steps)
    forward = background_states[-1]
    impulse_target = str(config["run"]["impulse_target"])
    cotangent, output_impulse, output_center = localized_cotangent_from_config(forward, lon, lat, config)

    adjoint_states = adjoint_trajectory(model, background_states, params, cotangent)
    adjoint_initial = adjoint_states[0]
    tlm_states = tlm_trajectory(model, background_states, params, adjoint_initial)
    tlm = tlm_states[-1]
    adjoint = adjoint_initial
    tlm_dot = inner_product(tlm, cotangent)
    adjoint_dot = inner_product(adjoint, adjoint)
    residual = torch.abs(tlm_dot - adjoint_dot) / torch.clamp(
        torch.maximum(torch.abs(tlm_dot), torch.abs(adjoint_dot)),
        min=torch.finfo(tlm_dot.dtype).eps,
    )

    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "tlm_adjoint_impulse.png"
    trajectory_output_dir = output_dir / "tlm_adjoint_impulse_states"
    equatorial_output_dir = output_dir / "tlm_adjoint_impulse_equator"
    overview_wet = background_states[0][2].sum(dim=0) > 0.0
    overview_scale = float(plot_config["horizontal_color_scale"])
    overview_continent = float(plot_config["continent_color"])

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.2), constrained_layout=True)
    plot_field(fig, axes[0, 0], lon, lat, topography, "topography", "terrain", overview_wet, plt, overview_continent)
    plot_field(fig, axes[0, 1], lon, lat, output_impulse, f"{impulse_target} cotangent at final time {output_center}", "cividis", overview_wet, plt, overview_continent)
    plot_field(
        fig,
        axes[0, 2],
        lon,
        lat,
        adjoint[3][0],
        "adjoint initial surface T",
        "coolwarm",
        overview_wet,
        plt,
        overview_continent,
        max(float(adjoint[3][0].abs().max().item()) * overview_scale, 1.0e-16),
    )
    plot_field(fig, axes[1, 0], lon, lat, output_impulse, f"eta cotangent {output_center}", "cividis", overview_wet, plt, overview_continent)
    plot_field(
        fig,
        axes[1, 1],
        lon,
        lat,
        tlm[5],
        f"TLM eta after {steps} steps",
        "coolwarm",
        overview_wet,
        plt,
        overview_continent,
        max(float(tlm[5].abs().max().item()) * overview_scale, 1.0e-16),
    )
    plot_field(
        fig,
        axes[1, 2],
        lon,
        lat,
        tlm[3][0],
        f"representer surface T after {steps} steps",
        "coolwarm",
        overview_wet,
        plt,
        overview_continent,
        max(float(tlm[3][0].abs().max().item()) * overview_scale, 1.0e-16),
    )
    fig.suptitle(f"Representer: eta impulse -> adjoint backward -> TLM forward, relative dot residual {residual.item():.3e}")

    lon_min = float(torch.min(lon).item())
    lon_max = float(torch.max(lon).item())
    lat_min = float(torch.min(lat).item())
    lat_max = float(torch.max(lat).item())
    for row in axes:
        for ax in row:
            ax.set_xlim(lon_min, lon_max)
            ax.set_ylim(lat_min, lat_max)
            ax.set_xlabel("longitude")
            ax.set_ylabel("latitude")

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    written = write_trajectory_plots(
        trajectory_output_dir,
        lon,
        lat,
        background_states,
        tlm_states,
        adjoint_states,
        dt,
        plot_config,
        plt,
    )
    equatorial_written = write_equatorial_section_plots(
        equatorial_output_dir,
        lon,
        lat,
        background_states,
        tlm_states,
        adjoint_states,
        dt,
        plt,
    )

    print(f"saved TLM/adjoint impulse response: {output_path}")
    print(f"impulse grid: {grid_name} {lat.shape[-2]} lat x {lon.shape[-1]} lon")
    print(f"dt: {dt:.1f} s")
    print(f"steps: {steps}")
    print(f"total simulated time: {total_seconds:.1f} s")
    print(f"barotropic substeps: {model.barotropic_substeps}")
    print(f"minimum active thickness: {min_active_thickness:.1f} m")
    print(f"TLM norm: {sum(tensor.square().sum() for tensor in tlm).sqrt().item():.6e}")
    print(f"adjoint norm: {sum(tensor.square().sum() for tensor in adjoint).sqrt().item():.6e}")
    print(f"TLM dot: {tlm_dot.item():.6e}")
    print(f"adjoint dot: {adjoint_dot.item():.6e}")
    print(f"dot-product residual: {residual.item():.6e}")
    print(f"saved {len(written)} trajectory perturbation plots: {trajectory_output_dir}")
    print(f"saved {len(equatorial_written)} equatorial section plots: {equatorial_output_dir}")


def main() -> None:
    args = parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
