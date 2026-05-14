"""Single-column KPP-like TLM/adjoint impulse response.

Change the experiment in CFG.  No environment variables, no defensive wrapper code.
"""
from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class Config:
    # Files
    hgrid: Path = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_hgrid.nc")
    topog: Path = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_topog.nc")
    restart: Path = Path("/home/gvernier/sandboxes/soca/test/Data/72x35x25/restarts/MOM.res.nc")
    fallback_restart: Path = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/MOM.res.nc")
    output_dir: Path = Path(__file__).resolve().parent / "output" / "vertical_column_impulse"

    # Experiment
    dtype: torch.dtype = torch.float64
    steps: int = 72
    dt: float = 3600.0
    impulse_var: str = "temperature"
    min_active_thickness: float = 1.0

    # Model/runtime knobs
    vertical_diffusivity: float = 0.0
    barotropic_substeps: int = 40
    tracer_advection: str = "plm"
    runtime_values: tuple[float, ...] = (2.0e-3, 1.0e-3, 2.0e-4, 2.0e-4, 8.0e-4, 9.81)

    # Forcing/mixing knobs
    wind_scale: float = 0.75
    heat_scale: float = 0.5
    k_background: float = 5.0e-5
    k_surface: float = 5.0e-4
    wind_mixing_scale: float = 0.35


CFG = Config()


def as_runtime_params(cfg):
    return (torch.tensor(cfg.dt, dtype=cfg.dtype), *(torch.tensor(x, dtype=cfg.dtype) for x in cfg.runtime_values))


def as_kpp(cfg):
    return KppLikeConfig(
        K_background=cfg.k_background,
        K_surface=cfg.k_surface,
        wind_mixing_scale=cfg.wind_mixing_scale,
    )


def wet(model, h):
    return torch.ones_like(h) if model.wet_mask.numel() == 0 else model.wet_mask.to(dtype=h.dtype, device=h.device)


def zero_state(state):
    return tuple(torch.zeros_like(x) for x in state)


def state_norm(state):
    return sum(x.square().sum() for x in state).sqrt()


def fluxes_at(t, cfg):
    phase = 2.0 * torch.pi * torch.tensor((t % 86400.0) / 86400.0, dtype=cfg.dtype)
    solar = torch.clamp(torch.sin(phase - 0.5 * torch.pi), min=0.0)
    wind = 0.5 + 0.5 * torch.sin(phase + 0.25)
    cooling = torch.clamp(0.35 - solar, min=0.0)
    tau_x = cfg.wind_scale * (1.0e-2 + 2.0e-2 * wind)

    values = (
        tau_x,
        0.35 * tau_x,
        cfg.heat_scale * (1.2e-5 * solar - 5.0e-6 * cooling),
        cfg.heat_scale * -1.0e-7 * torch.clamp(torch.sin(phase + 1.2), min=0.0),
    )
    return tuple(torch.full((1, 1), float(x), dtype=cfg.dtype) for x in values)


def step(model, state, params, fluxes, kpp):
    mixing = kpp_like_vertical_mixing(
        state,
        params,
        fluxes,
        wet(model, state[2]),
        model.periodic_x,
        model.t_ref,
        model.s_ref,
        model.h_eps,
        kpp,
    )
    return model.forward_forced_mixed(*state, *params, *fluxes, *mixing)


def deepest_center_column(h, cfg):
    depth = (h * (h >= cfg.min_active_thickness).to(h.dtype)).sum(dim=0)
    candidates = torch.nonzero(depth == depth.max(), as_tuple=False)
    ny, nx = depth.shape
    center = torch.tensor([(ny - 1) / 2, (nx - 1) / 2], dtype=torch.float64, device=h.device)
    j, i = candidates[((candidates.to(torch.float64) - center) ** 2).sum(dim=1).argmin()]
    return int(j), int(i)


def load_column(cfg):
    restart = cfg.restart if cfg.restart.exists() else cfg.fallback_restart
    full_model, full_state = CGridOceanCore.from_mom6_dataset_files(
        cfg.hgrid,
        cfg.topog,
        restart,
        vertical_diffusivity=cfg.vertical_diffusivity,
        barotropic_substeps=cfg.barotropic_substeps,
        tracer_advection=cfg.tracer_advection,
        dtype=cfg.dtype,
    )

    u_face, v_face, h, T, S, eta = full_state
    j, i = deepest_center_column(h, cfg)
    h_col = h[:, j : j + 1, i : i + 1].clone()
    wet_col = (h_col >= cfg.min_active_thickness).to(h.dtype)

    model, template = make_single_column_core(
        h.size(0),
        max(float(h_col.sum()), 1.0),
        coriolis_f=float(full_model.coriolis[j, i]),
        dtype=h.dtype,
        vertical_diffusivity=full_model.vertical_diffusivity,
        barotropic_substeps=full_model.barotropic_substeps,
        barotropic_damping=full_model.barotropic_damping,
        tracer_advection=full_model.tracer_advection,
    )
    model.wet_mask = wet_col

    u = cgrid_u_face_to_cell(u_face, full_model.periodic_x)[:, j : j + 1, i : i + 1]
    v = cgrid_v_face_to_cell(v_face)[:, j : j + 1, i : i + 1].expand(-1, 2, -1).contiguous()
    v_wet = wet_col.expand(-1, 2, -1)
    eta_col = eta[j : j + 1, i : i + 1].clone() if eta.numel() else template[5]

    state = (
        u.clone() * wet_col,
        v.clone() * v_wet,
        h_col,
        T[:, j : j + 1, i : i + 1].clone() * wet_col,
        S[:, j : j + 1, i : i + 1].clone() * wet_col,
        eta_col,
    )
    return model, state, {"j": j, "i": i, "depth": (h_col * wet_col).sum().detach()}


def background(model, state0, params, kpp, cfg):
    states = [tuple(x.detach() for x in state0)]
    fluxes = []
    state = state0
    for n in range(cfg.steps):
        forcing = fluxes_at(n * cfg.dt, cfg)
        fluxes.append(forcing)
        state = step(model, state, params, forcing, kpp)
        states.append(tuple(x.detach() for x in state))
    return states, fluxes


def final_impulse(model, state, cfg):
    impulse = list(zero_state(state))
    levels = torch.nonzero(wet(model, state[2])[:, 0, 0] > 0.0, as_tuple=False).reshape(-1)
    level = 0  #int(levels[levels.numel() // 2]) if levels.numel() else state[2].size(0) // 2
    impulse[3][level, 0, 0] = 1.0
    return tuple(impulse), level


def adjoint(model, states, params, fluxes, final_cotangent, kpp):
    cotangent = tuple(x.detach() for x in final_cotangent)
    adj = [zero_state(states[0]) for _ in range(len(fluxes) + 1)]
    adj[-1] = cotangent

    for n in reversed(range(len(fluxes))):
        primal = tuple(x.detach().clone().requires_grad_(True) for x in states[n])
        grads = torch.autograd.grad(step(model, primal, params, fluxes[n], kpp), primal, grad_outputs=cotangent, allow_unused=True)
        cotangent = tuple(torch.zeros_like(x) if g is None else g.detach() for x, g in zip(primal, grads))
        adj[n] = cotangent
    return adj


def tlm(model, states, params, fluxes, tangent0, kpp):
    tangent = tuple(x.detach() for x in tangent0)
    tangents = [tangent]

    for n, forcing in enumerate(fluxes):
        primal = tuple(x.detach() for x in states[n])
        _, tangent = torch.autograd.functional.jvp(
            lambda *x: step(model, x, params, forcing, kpp),
            primal,
            tangent,
            create_graph=False,
            strict=False,
        )
        tangent = tuple(x.detach() for x in tangent)
        tangents.append(tangent)
    return tangents


def max_abs(states_a, states_b, index):
    value = max(
        torch.stack([s[index].abs().max() for s in states_a]).max(),
        torch.stack([s[index].abs().max() for s in states_b]).max(),
    )
    return float(torch.clamp(value, min=1.0e-16))


def write_plots(z, adj, tangents, residual, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    for old_png in cfg.output_dir.glob("*.png"):
        old_png.unlink()

    xlim = {3: max_abs(adj, tangents, 3), 4: max_abs(adj, tangents, 4)}
    written = []

    def profile(path, state, title):
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 5.2), constrained_layout=True, sharey=True)
        for ax, var, label in ((axes[0], 3, "T perturbation"), (axes[1], 4, "S perturbation")):
            ax.plot(state[var].squeeze().cpu(), z.cpu(), linewidth=2.0)
            ax.axvline(0.0, linewidth=0.8)
            ax.set_xlim(-xlim[var], xlim[var])
            ax.set_xlabel(label)
            ax.invert_yaxis()
            ax.grid(True, which="both", linestyle=":", linewidth=0.5)
        axes[0].set_ylabel("depth (m)")
        fig.suptitle(title)
        fig.savefig(path, dpi=150)
        plt.close(fig)

    for n in range(len(tangents)):
        hour = n * cfg.dt / 3600.0
        for label, states in (("adjoint_backward", adj), ("tlm_forward", tangents)):
            path = cfg.output_dir / f"{label}_t{n:03d}.png"
            profile(path, states[n], f"{label.replace('_', ' ')} at hour {hour:.1f}")
            written.append(path)

    summary = cfg.output_dir / "vertical_column_impulse_summary.png"
    fields = {
        "adjoint T sensitivity": torch.stack([s[3].squeeze() for s in adj]),
        "TLM T perturbation": torch.stack([s[3].squeeze() for s in tangents]),
        "adjoint S sensitivity": torch.stack([s[4].squeeze() for s in adj]),
        "TLM S perturbation": torch.stack([s[4].squeeze() for s in tangents]),
    }
    time_hours = torch.arange(len(adj), dtype=z.dtype) * cfg.dt / 3600.0
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), constrained_layout=True, sharex=True, sharey=True)
    for ax, (title, field) in zip(axes.flat, fields.items()):
        vmax = float(torch.clamp(field.abs().max(), min=1.0e-16))
        img = ax.pcolormesh(time_hours.cpu(), z.cpu(), field.T.cpu(), shading="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("trajectory time (hours)")
        ax.set_ylabel("depth (m)")
        ax.invert_yaxis()
        fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"linearized vertical column impulse, dot residual {residual.item():.3e}")
    fig.savefig(summary, dpi=150)
    plt.close(fig)
    return written + [summary]


def main(cfg=CFG):
    params = as_runtime_params(cfg)
    kpp = as_kpp(cfg)
    model, state0, column = load_column(cfg)
    states, fluxes = background(model, state0, params, kpp, cfg)
    final_cotangent, impulse_level = final_impulse(model, states[-1], cfg)
    adj = adjoint(model, states, params, fluxes, final_cotangent, kpp)
    tangents = tlm(model, states, params, fluxes, adj[0], kpp)

    tlm_dot = inner_product(tangents[-1], final_cotangent)
    adjoint_dot = inner_product(adj[0], adj[0])
    residual = (tlm_dot - adjoint_dot).abs() / torch.clamp(
        torch.maximum(tlm_dot.abs(), adjoint_dot.abs()),
        min=torch.finfo(cfg.dtype).eps,
    )

    z = layer_center_depth(states[0][2]).squeeze()
    written = write_plots(z, adj, tangents, residual, cfg)

    print(f"vertical-column impulse response: nz={states[0][2].size(0)} depth={column['depth'].item():.3f} m")
    print(f"MOM6 source column: j={column['j']} i={column['i']}")
    print(f"steps={cfg.steps} dt={cfg.dt:.1f} s impulse={cfg.impulse_var}")
    if impulse_level is not None:
        print(f"temperature impulse: level={impulse_level} depth={z[impulse_level].item():.3f} m")
    print(f"KPP background/surface: {kpp.K_background:.3e}/{kpp.K_surface:.3e} m2/s")
    print(f"forcing wind/heat scale: {cfg.wind_scale:.3f}/{cfg.heat_scale:.3f}")
    print(f"initial adjoint norm: {state_norm(adj[0]).item():.6e}")
    print(f"final TLM norm: {state_norm(tangents[-1]).item():.6e}")
    print(f"TLM dot: {tlm_dot.item():.6e}")
    print(f"adjoint dot: {adjoint_dot.item():.6e}")
    print(f"dot-product residual: {residual.item():.6e}")
    print(f"saved {len(written)} PNG files: {cfg.output_dir}")


if __name__ == "__main__":
    main()
