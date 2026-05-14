from __future__ import annotations

import os
from pathlib import Path

import torch

from torchzcore import (
    CGridOceanCore,
    cell_to_u,
    cell_to_v,
    cgrid_u_face_to_cell,
    cgrid_v_face_to_cell,
    fixed_z_layer_thickness,
    fixed_z_wet_mask,
    global_latlon_grid,
    load_mom6_hgrid,
    load_mom6_topog,
    regular_spherical_cgrid,
)


HGRID_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_hgrid.nc")
TOPOG_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_topog.nc")
RESTART_PATH = Path("/home/gvernier/sandboxes/soca/test/Data/72x35x25/restarts/MOM.res.nc")
FALLBACK_RESTART_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/MOM.res.nc")


def initial_state(longitude: torch.Tensor, latitude: torch.Tensor, nz: int = 3):
    dtype = longitude.dtype
    lon_rad = longitude * torch.pi / 180.0
    lat_rad = latitude * torch.pi / 180.0
    yy, xx = torch.meshgrid(lat_rad, lon_rad, indexing="ij")
    levels = torch.arange(nz, dtype=dtype)[:, None, None]

    lat_belt = torch.exp(-2.0 * lat_rad.square())[:, None]
    wave = torch.sin(2.0 * xx) * torch.cos(yy)
    gyre = torch.cos(lat_rad)[:, None] * torch.sin(xx)
    u_face = 0.012 * torch.cos(yy)[None, :, :] * torch.sin(xx)[None, :, :] * (1.0 + 0.15 * levels)
    v_cell = 0.006 * torch.sin(yy)[None, :, :] * torch.cos(xx)[None, :, :] * (1.0 + 0.15 * levels)
    zero = torch.zeros_like(v_cell[..., 0:1, :])
    v_face = torch.cat((zero, v_cell[..., 0:-1, :], zero), dim=-2)
    h = torch.full((nz, latitude.numel(), longitude.numel()), 4.0, dtype=dtype)
    T = 10.0 + 1.2 * lat_belt[None, :, :] + 0.25 * wave[None, :, :] - 0.2 * levels
    S = 35.0 + 0.04 * gyre[None, :, :] + 0.02 * levels
    eta = initial_eta(longitude, latitude)
    return u_face, v_face, h, T, S, eta


def mom6_cell_lonlat(hgrid):
    return hgrid.x[1::2, 1::2], hgrid.y[1::2, 1::2]


def load_interfaces(path: Path) -> torch.Tensor:
    from netCDF4 import Dataset

    with Dataset(path) as dataset:
        return torch.as_tensor(dataset.variables["Interface"][:], dtype=torch.float64)


def mom6_initial_state(hgrid, topog, z_interfaces: torch.Tensor):
    lon, lat = mom6_cell_lonlat(hgrid)
    dtype = topog.depth.dtype
    lon_rad = lon * torch.pi / 180.0
    lat_rad = lat * torch.pi / 180.0
    h = fixed_z_layer_thickness(topog.depth, z_interfaces)
    wet = fixed_z_wet_mask(topog.depth, z_interfaces)
    levels = torch.arange(h.shape[0], dtype=dtype)[:, None, None]
    level_scale = 1.0 / (1.0 + 0.08 * levels)

    gyre = torch.sin(lon_rad) * torch.cos(lat_rad)
    wave = torch.cos(2.0 * lon_rad) * torch.cos(lat_rad).square()
    u_cell = 4.0e-3 * torch.cos(lat_rad)[None, :, :] * torch.sin(lon_rad)[None, :, :] * level_scale
    v_cell = 2.0e-3 * torch.sin(lat_rad)[None, :, :] * torch.cos(lon_rad)[None, :, :] * level_scale
    u_face = cell_to_u(u_cell * wet, wet, hgrid.periodic_x)
    v_face = cell_to_v(v_cell * wet, wet)
    T = (8.0 + 7.0 * torch.cos(lat_rad).square()[None, :, :] - 0.02 * levels + 0.4 * wave[None, :, :]) * wet
    S = (34.6 + 0.15 * gyre[None, :, :] + 0.01 * levels) * wet
    surface_wet = (wet.sum(dim=0) > 0.0).to(dtype=dtype)
    eta = 2.0e-2 * wave * surface_wet
    return u_face, v_face, h, T, S, eta


def initial_eta(longitude: torch.Tensor, latitude: torch.Tensor) -> torch.Tensor:
    dtype = longitude.dtype
    lon_rad = longitude * torch.pi / 180.0
    lat_rad = latitude * torch.pi / 180.0
    yy, xx = torch.meshgrid(lat_rad, lon_rad, indexing="ij")
    return 1.0e-2 * torch.cos(yy).square() * torch.sin(xx)


def params(dtype: torch.dtype = torch.float64, dt: float = 0.08):
    return (
        torch.tensor(dt, dtype=dtype),
        torch.tensor(2.0e-3, dtype=dtype),
        torch.tensor(1.0e-3, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(8.0e-4, dtype=dtype),
        torch.tensor(9.81, dtype=dtype),
    )


def run_sequence(steps: int = 100):
    restart_path = RESTART_PATH if RESTART_PATH.exists() else FALLBACK_RESTART_PATH
    if HGRID_PATH.exists() and TOPOG_PATH.exists() and restart_path.exists():
        try:
            hgrid = load_mom6_hgrid(HGRID_PATH)
            topog = load_mom6_topog(TOPOG_PATH)
            model, state = CGridOceanCore.from_mom6_dataset_files(
                HGRID_PATH,
                TOPOG_PATH,
                restart_path,
                vertical_diffusivity=5.0e-3,
                barotropic_substeps=2,
            )
        except ImportError:
            hgrid = None
        if hgrid is not None:
            runtime_params = params(state[0].dtype, dt=1.0e-4)
            snapshots = [state]
            for _ in range(steps):
                state = model(*state, *runtime_params)
                snapshots.append(state)
            lon2d, lat2d = mom6_cell_lonlat(hgrid)
            return snapshots, runtime_params[0], lon2d, lat2d, topog.depth, model.periodic_x, "MOM6 hgrid/topography/restart"

    longitude, latitude = global_latlon_grid(ny=36, nx=72)
    state = initial_state(longitude, latitude)
    cgrid = regular_spherical_cgrid(longitude, latitude, periodic_x=True)
    coriolis = 1.0e-4 * torch.ones_like(cgrid.area_t)
    model = CGridOceanCore(cgrid, coriolis, vertical_diffusivity=5.0e-3)
    runtime_params = params()
    snapshots = [state]
    for _ in range(steps):
        state = model(*state, *runtime_params)
        snapshots.append(state)
    lat2d, lon2d = torch.meshgrid(latitude, longitude, indexing="ij")
    topography = state[2].sum(dim=0)
    return snapshots, runtime_params[0], lon2d, lat2d, topography, model.periodic_x, "synthetic global grid"


def surface_speed(state, periodic_x: bool):
    u_face, v_face, _, _, _, _ = state
    u = cgrid_u_face_to_cell(u_face, periodic_x=periodic_x)
    v = cgrid_v_face_to_cell(v_face)
    return torch.sqrt(u[0].square() + v[0].square())


def surface_tendencies(snapshots, index: int, dt: torch.Tensor, periodic_x: bool):
    if index >= len(snapshots) - 1:
        index = len(snapshots) - 2
    current_state = snapshots[index]
    following_state = snapshots[index + 1]
    temp_tendency = (following_state[3][0] - current_state[3][0]) / dt
    eta_tendency = (following_state[5] - current_state[5]) / dt
    speed_tendency = (surface_speed(following_state, periodic_x) - surface_speed(current_state, periodic_x)) / dt
    return temp_tendency, eta_tendency, speed_tendency, index


def plot_field(fig, ax, lon, lat, field, title: str, cmap: str):
    image = ax.pcolormesh(
        lon.detach().cpu(),
        lat.detach().cpu(),
        field.detach().cpu(),
        shading="auto",
        cmap=cmap,
    )
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def main() -> None:
    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/mom6torch-matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; run `python -m pip install -e .[plot]` to generate the PNG.")
        return

    snapshots, dt, longitude, latitude, topography, periodic_x, grid_name = run_sequence()
    selected = [0, len(snapshots) // 2, len(snapshots) - 1]
    lon_min = float(torch.min(longitude).item())
    lon_max = float(torch.max(longitude).item())
    lat_min = float(torch.min(latitude).item())
    lat_max = float(torch.max(latitude).item())
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "visual_solution.png"

    fig, axes = plt.subplots(7, len(selected), figsize=(11.5, 15.2), constrained_layout=True)
    for col, index in enumerate(selected):
        state = snapshots[index]
        _, _, _, T, _, eta = state
        speed = surface_speed(state, periodic_x)
        temp = T[0]
        plot_field(fig, axes[0, col], longitude, latitude, topography, "topography", "terrain")
        plot_field(fig, axes[1, col], longitude, latitude, temp, f"T surface step {index}", "magma")
        plot_field(fig, axes[2, col], longitude, latitude, speed, f"speed step {index}", "viridis")
        plot_field(fig, axes[3, col], longitude, latitude, eta, f"eta step {index}", "cividis")

        temp_tendency, eta_tendency, speed_tendency, tendency_index = surface_tendencies(snapshots, index, dt, periodic_x)
        plot_field(fig, axes[4, col], longitude, latitude, temp_tendency, f"dT/dt step {tendency_index}", "coolwarm")
        plot_field(fig, axes[5, col], longitude, latitude, eta_tendency, f"d eta/dt step {tendency_index}", "coolwarm")
        plot_field(fig, axes[6, col], longitude, latitude, speed_tendency, f"d|U|/dt step {tendency_index}", "coolwarm")

    for row in range(axes.shape[0]):
        axes[row, 0].set_ylabel("latitude")
        for col in range(axes.shape[1]):
            axes[row, col].set_xlim(lon_min, lon_max)
            axes[row, col].set_ylim(lat_min, lat_max)
    for col in range(axes.shape[1]):
        axes[-1, col].set_xlabel("longitude")

    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    final_state = snapshots[-1]
    print(f"saved visual solution: {output_path}")
    print(f"visual grid: {grid_name} {latitude.shape[-2]} lat x {longitude.shape[-1]} lon")
    print(f"final surface T mean: {final_state[3][0].mean().item():.6e}")
    print(f"final eta mean: {final_state[5].mean().item():.6e}")
    print(f"final surface speed mean: {surface_speed(final_state, periodic_x).mean().item():.6e}")


if __name__ == "__main__":
    main()
