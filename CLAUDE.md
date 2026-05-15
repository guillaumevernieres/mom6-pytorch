# mom6torch — Claude context

## What this repo is

A differentiable fixed z-coordinate C-grid ocean kernel in PyTorch/TorchScript,
designed to slot into a JEDI/OOPS data assimilation system as a differentiable
forward model and linearized model (TLM/adjoint).

The kernel runs on a local tile (no MPI). Halo exchange, Atlas geometry, and
OOPS postprocessors all live outside TorchScript, in C++.

## Repo layout

```
python/torchzcore/       — original torchzcore package (structured grid)
extracted/mom6torch/     — mom6torch package (same kernel, cleaner packaging)
cpp/                     — C++ OOPS-style prototype (Model + LinearModel)
codex_md/                — design and planning documents
tests/                   — pytest test suite
```

## Python kernel

Two equivalent packages (`torchzcore` and `mom6torch`) exposing the same ocean
kernel. Key modules:

| File | Contents |
|---|---|
| `cgrid.py` | ~25 C-grid operators (divergence, gradient, interpolation, PLM advection, barotropic subcycling). All use structured `[ny, nx]` indexing. |
| `cgrid_core.py` | `CGridOceanCoreModel` nn.Module. TorchScript methods: `forward`, `forward_forced`, `forward_forced_atmos`, `set_trajectory`, `step_tl`, `step_ad` |
| `autodiff.py` | TL/AD via `torch.autograd.functional.jvp` and `autograd.grad` |
| `vertical.py` | Layer thickness, wet mask, implicit vertical diffusion |
| `vertical_mixing.py` | Simplified KPP-like mixing (Ri-based, sigmoid-smoothed) |
| `bulk_forcing.py` | COARE-like bulk fluxes |
| `thermo.py` | Linear EOS only: ρ′ = −ρ₀α(T−Tref) + ρ₀β(S−Sref) |
| `run.py` | `run_cgrid_ocean()` forecast loop |

### TorchScript method ABI

Every `.pt` artifact must expose these methods with these exact signatures:

```python
# Nonlinear step (free)
forward(u_face, v_face, h, T, S, eta,
        dt, viscosity, diffusivity, drag, alpha, beta, gravity)
-> tuple[Tensor x6]

# Nonlinear step with atmospheric forcing (runs COARE internally)
forward_forced_atmos(... same 13 ...,
        u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip)
-> tuple[Tensor x6]

# Linear model: store linearization point
set_trajectory(... same 13 ...) -> None

# Tangent-linear step
step_tl(du_face, dv_face, dh, dT, dS, deta,
        dt, viscosity, diffusivity, drag, alpha, beta, gravity)
-> tuple[Tensor x6]

# Adjoint step
step_ad(... same 13 as step_tl ...) -> tuple[Tensor x6]
```

State tuple order: `(u_face, v_face, h, T, S, eta)`
Params tuple order: `(dt, viscosity, diffusivity, drag, alpha, beta, gravity)`

### Tensor shapes (structured grid, current)

```
u_face  [nz, ny,   nx]   — zonal velocity on cell east faces
v_face  [nz, ny+1, nx]   — meridional velocity on cell north faces
h       [nz, ny,   nx]   — layer thickness
T       [nz, ny,   nx]   — temperature
S       [nz, ny,   nx]   — salinity
eta     [    ny,   nx]   — sea surface height
```

Unstructured target (after Atlas integration): `[nz, N_cell]` for scalars,
`[nz, N_u_edge]` and `[nz, N_v_edge]` for faces, with connectivity arrays
baked into the TorchScript module as registered buffers.

## C++ prototype (cpp/)

OOPS-style thin wrapper. Files:

| File | Contents |
|---|---|
| `model.hpp / model.cpp` | `State`, `Params`, `ModelAuxControl`, `Model` |
| `linear_model.hpp / linear_model.cpp` | `Increment`, `ModelAuxIncrement`, `LinearModel` |
| `main.cpp` | Smoke test: NL forecast → TL forward → AD backward |
| `CMakeLists.txt` | Links libtorch; use `-DTorch_DIR=...` |
| `export_dummy_model.py` | Exports identity TorchScript model for testing |

### Key design decisions

**ModelAuxControl holds atmospheric state, not surface fluxes.** The 8 raw
atmospheric fields `(u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip)`
are passed to `forward_forced_atmos`, which runs COARE internally. The C++
layer never computes fluxes.

**`module_` is `mutable`** because `torch::jit::Module::forward()` is not
const in libtorch.

**`forecastAD` runs backward in time** (`k = n_steps-1 .. 0`), decrementing
`time_s` each step. A production implementation loads trajectory checkpoints
per step; the prototype uses the last `setTrajectory` call for all AD steps.

**`setTrajectory` is interleaved with the NL forecast** — called before each
nonlinear `step()` to store the linearization point.

### Building (CPU-only libtorch)

```bash
# Install cpu-only torch once
pip install torch --index-url https://download.pytorch.org/whl/cpu -t /tmp/torch_cpu

# Configure and build
cmake -DTorch_DIR=/tmp/torch_cpu/torch/share/cmake/Torch -B cpp/build cpp/
cmake --build cpp/build --parallel 4

# Export dummy model and run smoke test
cd cpp && PYTHONPATH=/tmp/torch_cpu python3 export_dummy_model.py model.pt
LD_LIBRARY_PATH=/tmp/torch_cpu/torch/lib ./build/mom6torch_smoke model.pt
```

## Planned next steps

### Immediate: JEDI/Atlas integration
Recloning into a JEDI bundle to expose Atlas unstructured geometry. This will
reveal the concrete Atlas quad mesh connectivity needed for the operator rewrite.

### After Atlas integration: unstructured operator rewrite
Replace `[ny, nx]` slice/roll indexing in `cgrid.py` with `torch.gather` on
connectivity arrays. Land cells are removed in the Atlas mesh (just fringe/ghost
ring kept), which simplifies wet masking. See `codex_md/PHYSICS_UPGRADE_PLAN.md`
for the operator-by-operator breakdown.

### After unstructured refactor: physics additions
Priority order (from `codex_md/PHYSICS_UPGRADE_PLAN.md`):
1. Vertical tracer advection
2. Horizontal momentum advection (u·∇u) — currently absent; dynamics are linear
3. Nonlinear EOS (Wright 1997 or TEOS-10 subset)
4. Convective adjustment
5. Solar penetration (Jerlov optics)
6. Quadratic bottom drag
7. Full KPP or ePBL
8. GM/Redi mesoscale eddy parameterization

## Key facts to remember

- **Momentum advection is missing entirely.** Without it the dynamics are linear.
- **Vertical advection of tracers is missing.** Only vertical diffusion is implemented.
- **EOS is linear.** No cabbeling, no thermobaricity, no pressure dependence.
- The TL/AD in Python uses autograd (`jvp` / `autograd.grad`), not hand-coded tangents.
  `step_tl` / `step_ad` in TorchScript are stubs to be filled.
- `torchzcore` and `mom6torch` are the same kernel; `mom6torch` is the cleaner package.
