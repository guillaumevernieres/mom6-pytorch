from __future__ import annotations

import os
from pathlib import Path

import torch

from torchzcore import (
    CGridOceanCore,
    cell_to_u,
    cell_to_v,
    coare_like_surface_fluxes,
    cgrid_state_diagnostics,
    cgrid_u_face_to_cell,
    cgrid_v_face_to_cell,
    global_latlon_grid,
    interface_buoyancy_frequency,
    kpp_like_vertical_mixing,
    load_mom6_hgrid,
    mixed_layer_depth_from_threshold,
    regular_spherical_cgrid,
    run_cgrid_ocean,
    surface_buoyancy_flux,
    surface_friction_velocity,
)


HGRID_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_hgrid.nc")
TOPOG_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_topog.nc")
RESTART_PATH = Path("/home/gvernier/sandboxes/soca/test/Data/72x35x25/restarts/MOM.res.nc")
FALLBACK_RESTART_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/MOM.res.nc")
BAROCLINIC_DT = 3600.0
BAROTROPIC_SUBSTEPS = 40
STEPS = 24
RAMP_TIMESTEPS = (1.0, 10.0, 60.0, 100.0, 300.0, 600.0, 1200.0, 1800.0, 3600.0)
RAMP_STEPS = 2
MAX_HORIZONTAL_CFL = 1.0
MAX_BAROTROPIC_CFL = 0.8
MIN_ACTIVE_THICKNESS = 1.0


def mom6_cell_lonlat(hgrid):
    return hgrid.x[1::2, 1::2], hgrid.y[1::2, 1::2]


def params(dtype: torch.dtype = torch.float64, dt: float = BAROCLINIC_DT):
    return (
        torch.tensor(dt, dtype=dtype),
        torch.tensor(2.0e-3, dtype=dtype),
        torch.tensor(1.0e-3, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(8.0e-4, dtype=dtype),
        torch.tensor(9.81, dtype=dtype),
    )


def apply_min_active_thickness(model, state, min_thickness: float = MIN_ACTIVE_THICKNESS):
    u_face, v_face, h, T, S, eta = state
    if model.wet_mask.numel() == 0:
        wet = torch.ones_like(h)
    else:
        wet = model.wet_mask.to(dtype=h.dtype, device=h.device)
    wet = wet * (h >= min_thickness).to(dtype=h.dtype, device=h.device)
    model.wet_mask = wet
    wet_u = cell_to_u(torch.ones_like(wet), wet, model.periodic_x)
    wet_v = cell_to_v(torch.ones_like(wet), wet)
    wet_column = (wet.sum(dim=0) > 0.0).to(dtype=h.dtype, device=h.device)
    masked_state = (u_face * wet_u, v_face * wet_v, h, T * wet, S * wet, eta * wet_column)
    return model, masked_state


def synthetic_case():
    longitude, latitude = global_latlon_grid(ny=24, nx=48)
    cgrid = regular_spherical_cgrid(longitude, latitude, periodic_x=True)
    model = CGridOceanCore(
        cgrid,
        1.0e-4 * torch.ones_like(cgrid.area_t),
        vertical_diffusivity=0.0,
        barotropic_substeps=BAROTROPIC_SUBSTEPS,
        tracer_advection="plm",
    )
    lat2d, lon2d = torch.meshgrid(latitude, longitude, indexing="ij")
    lon_rad = lon2d * torch.pi / 180.0
    lat_rad = lat2d * torch.pi / 180.0
    nz = 5
    level = torch.arange(nz, dtype=longitude.dtype)[:, None, None]
    level_scale = 1.0 / (1.0 + 0.08 * level)
    h = torch.full((nz, latitude.numel(), longitude.numel()), 30.0, dtype=longitude.dtype)
    u_face = 1.0e-3 * torch.sin(lon_rad)[None, :, :] * torch.cos(lat_rad)[None, :, :] * level_scale
    v_cell = 1.0e-3 * torch.cos(lon_rad)[None, :, :] * torch.sin(lat_rad)[None, :, :] * level_scale
    v_face = torch.cat((torch.zeros_like(v_cell[:, :1, :]), v_cell), dim=1)
    T = 11.0 + 4.0 * torch.cos(lat_rad).square()[None, :, :] - 0.05 * level
    S = 35.0 + 0.08 * torch.sin(lon_rad)[None, :, :] + 0.01 * level
    eta = 1.0e-3 * torch.sin(lon_rad) * torch.cos(lat_rad).square()
    model, state = apply_min_active_thickness(model, (u_face, v_face, h, T, S, eta))
    return model, state, lon2d, lat2d, "synthetic global grid"


def load_case():
    restart_path = RESTART_PATH if RESTART_PATH.exists() else FALLBACK_RESTART_PATH
    if HGRID_PATH.exists() and TOPOG_PATH.exists() and restart_path.exists():
        try:
            hgrid = load_mom6_hgrid(HGRID_PATH)
            model, state = CGridOceanCore.from_mom6_dataset_files(
                HGRID_PATH,
                TOPOG_PATH,
                restart_path,
                vertical_diffusivity=0.0,
                barotropic_substeps=BAROTROPIC_SUBSTEPS,
                tracer_advection="plm",
            )
        except ImportError:
            hgrid = None
        if hgrid is not None:
            model, state = apply_min_active_thickness(model, state)
            lon2d, lat2d = mom6_cell_lonlat(hgrid)
            return model, state, lon2d, lat2d, "MOM6 hgrid/topography/restart"
    return synthetic_case()


def analytic_forcing(state, lon: torch.Tensor, lat: torch.Tensor, phase: float = 0.0):
    dtype = state[2].dtype
    lon_rad = lon.to(dtype=dtype) * torch.pi / 180.0
    lat_rad = lat.to(dtype=dtype) * torch.pi / 180.0
    wind_pattern = torch.sin(2.0 * lon_rad + phase) * torch.cos(lat_rad).square()
    humidity_pattern = torch.cos(lon_rad - phase) * torch.cos(lat_rad).square()
    pressure_pattern = torch.sin(lon_rad + 0.5 * phase) * torch.cos(lat_rad)
    u10 = 6.0 + 3.0 * wind_pattern
    v10 = 1.5 + 2.0 * torch.cos(2.0 * lon_rad - phase) * torch.sin(lat_rad)
    t_air = 288.0 + 2.0 * humidity_pattern
    q_air = 0.010 + 0.002 * torch.sin(lon_rad + phase) * torch.cos(lat_rad)
    p_air = 101325.0 + 500.0 * pressure_pattern
    sw_down = 260.0 + 40.0 * torch.cos(lon_rad - 0.5 * phase) * torch.cos(lat_rad).square()
    lw_down = 330.0 + 20.0 * torch.sin(lon_rad + 0.25 * phase) * torch.cos(lat_rad)
    precip = 1.0e-7 * (1.0 + 0.5 * torch.sin(lon_rad + phase) * torch.cos(lat_rad).square())
    return u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip


def forcing_sequence(state, lon: torch.Tensor, lat: torch.Tensor, steps: int):
    return tuple(analytic_forcing(state, lon, lat, phase=2.0 * torch.pi * float(step) / float(max(steps, 1))) for step in range(steps))


def surface_speed(state, periodic_x: bool):
    u_face, v_face, _, _, _, _ = state
    u = cgrid_u_face_to_cell(u_face, periodic_x=periodic_x)
    v = cgrid_v_face_to_cell(v_face)
    return torch.sqrt(u[0].square() + v[0].square())


def runtime_wet_mask(model, h: torch.Tensor) -> torch.Tensor:
    if model.wet_mask.numel() == 0:
        return torch.ones_like(h)
    return model.wet_mask.to(dtype=h.dtype, device=h.device)


def kpp_vertical_mixing_provider(model, state, params, forcing, step):
    flux_forcing = None
    return kpp_like_vertical_mixing(
        state,
        params,
        flux_forcing,
        runtime_wet_mask(model, state[2]),
        model.periodic_x,
        model.t_ref,
        model.s_ref,
        model.h_eps,
    )


def clone_state(state):
    return tuple(tensor.clone() for tensor in state)


def print_initial_stability(model, state, runtime_params, forcing):
    cgrid = model._runtime_cgrid()
    wet = runtime_wet_mask(model, state[2])
    vertical_mixing = kpp_vertical_mixing_provider(model, state, runtime_params, forcing, 0)
    record = cgrid_state_diagnostics(
        state,
        cgrid,
        wet,
        runtime_params[0],
        runtime_params[6],
        model.barotropic_substeps,
        step=0,
        vertical_mixing=vertical_mixing,
        tracer_advection=model.tracer_advection,
    )
    print(f"configured dt: {runtime_params[0].item():.6e} s")
    print(f"barotropic substeps: {model.barotropic_substeps}")
    print("vertical mixing time discretization: implicit")
    print(f"initial horizontal CFL: {record['max_cfl'].item():.6e}")
    print(f"initial barotropic CFL: {record['barotropic_cfl'].item():.6e}")
    print(f"initial explicit-equivalent vertical mixing CFL: {record['vertical_mixing_cfl'].item():.6e}")


def run_timestep_ramp(model, state, lon, lat):
    print("timestep ramp:")
    last_stable = None
    for candidate_dt in RAMP_TIMESTEPS:
        candidate_params = params(state[0].dtype, candidate_dt)
        candidate_forcing = forcing_sequence(state, lon, lat, RAMP_STEPS)
        try:
            result = run_cgrid_ocean(
                model,
                clone_state(state),
                candidate_params,
                steps=RAMP_STEPS,
                forcing=candidate_forcing,
                vertical_mixing=kpp_vertical_mixing_provider,
                diagnostic_interval=RAMP_STEPS,
                max_cfl=MAX_HORIZONTAL_CFL,
                max_barotropic_cfl=MAX_BAROTROPIC_CFL,
                max_abs_eta=1.0e4,
                max_abs_tracer=1.0e4,
            )
            final = result.diagnostics[-1]
            last_stable = candidate_dt
            print(
                f"  dt={candidate_dt:.1f}s stable: "
                f"max_speed={final['max_speed'].item():.3e}, "
                f"eta={final['max_abs_eta'].item():.3e}, "
                f"CFL={final['max_cfl'].item():.3e}, "
                f"BT_CFL={final['barotropic_cfl'].item():.3e}, "
                f"Kz_CFL_explicit_equiv={final['vertical_mixing_cfl'].item():.3e}"
            )
        except FloatingPointError as exc:
            print(f"  dt={candidate_dt:.1f}s failed: {exc}")
            break
    if last_stable is None:
        print("last stable ramp dt: none")
    else:
        print(f"last stable ramp dt: {last_stable:.1f} s")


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

    model, state, lon, lat, grid_name = load_case()
    runtime_params = params(state[0].dtype, BAROCLINIC_DT)
    total_seconds = BAROCLINIC_DT * float(STEPS)
    forcing = forcing_sequence(state, lon, lat, STEPS)
    print_initial_stability(model, state, runtime_params, forcing[0])
    run_timestep_ramp(model, state, lon, lat)
    result = run_cgrid_ocean(
        model,
        state,
        runtime_params,
        steps=STEPS,
        forcing=forcing,
        vertical_mixing=kpp_vertical_mixing_provider,
        diagnostic_interval=2,
        max_cfl=MAX_HORIZONTAL_CFL,
        max_barotropic_cfl=MAX_BAROTROPIC_CFL,
        max_abs_eta=1.0e4,
        max_abs_tracer=1.0e4,
    )
    final_state = result.state
    _, _, h_final, T_final, S_final, _ = final_state
    _, _, _, _, alpha, beta, gravity = runtime_params
    wet = runtime_wet_mask(model, h_final)
    final_vertical_mixing = kpp_vertical_mixing_provider(model, final_state, runtime_params, forcing[-1], STEPS)
    tau_x0, tau_y0, heat_flux0, salt_flux0 = coare_like_surface_fluxes(forcing[0], state[3][0] + 273.15)
    surface_bflux = surface_buoyancy_flux(
        state[3],
        state[4],
        heat_flux0,
        salt_flux0,
        alpha,
        beta,
        gravity,
        model.h_eps,
    )
    surface_ustar = surface_friction_velocity(tau_x0, tau_y0, model.rho0)
    n2 = interface_buoyancy_frequency(
        T_final,
        S_final,
        h_final,
        wet,
        alpha,
        beta,
        gravity,
        model.t_ref,
        model.s_ref,
        model.h_eps,
    )
    mixed_layer_depth = mixed_layer_depth_from_threshold(n2, h_final, wet, torch.tensor(1.0e-5, dtype=h_final.dtype))

    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "realistic_run.png"

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.4), constrained_layout=True)
    plot_field(fig, axes[0, 0], lon, lat, state[3][0], "initial surface T", "magma")
    plot_field(fig, axes[0, 1], lon, lat, final_state[3][0], f"surface T step {STEPS}", "magma")
    plot_field(fig, axes[0, 2], lon, lat, final_state[4][0], f"surface S step {STEPS}", "viridis")
    plot_field(fig, axes[1, 0], lon, lat, final_state[5], f"eta step {STEPS}", "cividis")
    plot_field(fig, axes[1, 1], lon, lat, surface_speed(final_state, model.periodic_x), f"speed step {STEPS}", "plasma")

    records = result.diagnostics
    step_values = [record["step"].item() for record in records]
    axes[1, 2].plot(step_values, [record["max_speed"].item() for record in records], label="max speed")
    axes[1, 2].plot(step_values, [record["max_abs_eta"].item() for record in records], label="max |eta|")
    axes[1, 2].plot(step_values, [record["max_cfl"].item() for record in records], label="max CFL")
    axes[1, 2].set_title("run diagnostics")
    axes[1, 2].set_xlabel("step")
    axes[1, 2].legend()

    lon_min = float(torch.min(lon).item())
    lon_max = float(torch.max(lon).item())
    lat_min = float(torch.min(lat).item())
    lat_max = float(torch.max(lat).item())
    for row in range(2):
        for col in range(2):
            axes[row, col].set_xlim(lon_min, lon_max)
            axes[row, col].set_ylim(lat_min, lat_max)
            axes[row, col].set_xlabel("longitude")
            axes[row, col].set_ylabel("latitude")
    axes[0, 2].set_xlim(lon_min, lon_max)
    axes[0, 2].set_ylim(lat_min, lat_max)
    axes[0, 2].set_xlabel("longitude")
    axes[0, 2].set_ylabel("latitude")

    fig.suptitle(f"Restart-based forced run: {grid_name}")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    final_diag = records[-1]
    print(f"saved realistic run: {output_path}")
    print(f"realistic run grid: {grid_name} {lat.shape[-2]} lat x {lon.shape[-1]} lon")
    print(f"simulated duration: {total_seconds:.6e} s / {total_seconds / 3600.0:.6e} h / {total_seconds / 86400.0:.6e} days")
    print(f"final max speed: {final_diag['max_speed'].item():.6e}")
    print(f"final max |eta|: {final_diag['max_abs_eta'].item():.6e}")
    print(f"final max CFL: {final_diag['max_cfl'].item():.6e}")
    print(f"final barotropic CFL: {final_diag['barotropic_cfl'].item():.6e}")
    print(f"final explicit-equivalent vertical mixing CFL: {final_diag['vertical_mixing_cfl'].item():.6e}")
    print(f"final u_bar/v_bar max: {final_diag['u_bar_max'].item():.6e}/{final_diag['v_bar_max'].item():.6e}")
    print(f"final uhbt/vhbt mean max: {final_diag['uhbt_mean_max'].item():.6e}/{final_diag['vhbt_mean_max'].item():.6e}")
    print(f"final baroclinic transport residual: {final_diag['baroclinic_transport_residual'].item():.6e}")
    print(f"final barotropic transport residual: {final_diag['barotropic_transport_residual'].item():.6e}")
    print(f"final T mean: {final_diag['T_mean'].item():.6e}")
    print(f"final S mean: {final_diag['S_mean'].item():.6e}")
    print(f"final Kz min/mean/max: {final_diag['Kz_min'].item():.6e}/{final_diag['Kz_mean'].item():.6e}/{final_diag['Kz_max'].item():.6e}")
    print(f"surface-adjacent Kz: {final_vertical_mixing[2][1].mean().item():.6e}")
    print(f"surface buoyancy flux mean: {surface_bflux.mean().item():.6e}")
    print(f"surface friction velocity mean: {surface_ustar.mean().item():.6e}")
    print(f"surface-adjacent N2 mean: {n2[1].mean().item():.6e}")
    print(
        "mixed layer depth min/mean/max: "
        f"{mixed_layer_depth.min().item():.6e}/"
        f"{mixed_layer_depth.mean().item():.6e}/"
        f"{mixed_layer_depth.max().item():.6e}"
    )


if __name__ == "__main__":
    main()
