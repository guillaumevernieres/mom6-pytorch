# mom6torch

`mom6torch` is a differentiable PyTorch prototype of a MOM6-inspired fixed z-coordinate ocean core.
The package is sphere-only and C-grid only: prognostic velocity is face-normal, tracers and fixed-z
layer thickness are cell-centered, and sea-surface height is a 2D cell-centered field. It is not a
line-by-line MOM6 port; the goal is a compact, test-backed core for PyTorch autodiff, TLM/adjoint
products, native MOM6/FRE hgrid/topography/restart input, masks, forcing, diagnostics, and
visualization.

## Quick Start

```python
import torch

from torchzcore import CGridOceanCore, integrate_cgrid_ocean, regular_spherical_cgrid

# Build a small cyclic spherical grid. Native MOM6/FRE hgrid files can be
# used for realistic grids; this helper keeps the quick start self-contained.
lon = torch.linspace(0.0, 360.0 - 30.0, 12, dtype=torch.float64)
lat = torch.linspace(-75.0, 75.0, 6, dtype=torch.float64)
cgrid = regular_spherical_cgrid(lon, lat, periodic_x=True)
coriolis = 1.0e-4 * torch.ones_like(cgrid.area_t)
model = CGridOceanCore(cgrid, coriolis)

# The prognostic state is a C-grid tensor tuple:
# u_face, v_face: face-normal velocity
# h: fixed-z layer thickness
# T, S: cell-centered tracers
# eta: cell-centered sea-surface height
h = torch.ones((3, lat.numel(), lon.numel()), dtype=torch.float64)
u_face = torch.zeros_like(h)
v_face = torch.zeros((3, lat.numel() + 1, lon.numel()), dtype=torch.float64)
T = torch.full_like(h, 10.0)
S = torch.full_like(h, 35.0)
eta = torch.zeros((lat.numel(), lon.numel()), dtype=torch.float64)
state = tuple(tensor.requires_grad_(True) for tensor in (u_face, v_face, h, T, S, eta))

# Runtime scalar parameters are tensors so they can participate in autodiff.
dt = torch.tensor(0.03, dtype=torch.float64)
viscosity = torch.tensor(8.0e-4, dtype=torch.float64)
diffusivity = torch.tensor(4.0e-4, dtype=torch.float64)
drag = torch.tensor(1.0e-4, dtype=torch.float64)
thermal_expansion = torch.tensor(2.0e-4, dtype=torch.float64)
haline_contraction = torch.tensor(8.0e-4, dtype=torch.float64)
gravity = torch.tensor(9.81, dtype=torch.float64)
params = (dt, viscosity, diffusivity, drag, thermal_expansion, haline_contraction, gravity)

# Integrate a few explicit timesteps and backpropagate through the full trajectory.
out = integrate_cgrid_ocean(model, state, params, steps=3)
loss = sum(tensor.square().mean() for tensor in out)
loss.backward()
```

## Install And Test

From this directory:

```bash
python -m pip install -e .
pytest -q tests/torchzcore
```

Optional extras:

```bash
python -m pip install -e .[test]
python -m pip install -e .[plot]
python -m pip install -e .[io]
```

## State, Parameters, And Grid

The public model state is:

```python
state = (u_face, v_face, h, T, S, eta)
```

`u_face`, `h`, `T`, and `S` use shape `(nz, ny, nx)`, `v_face` uses shape
`(nz, ny + 1, nx)`, and `eta` uses shape `(ny, nx)`.

Runtime parameters are tensors:

```python
params = (dt, viscosity, diffusivity, drag, alpha, beta, gravity)
```

The runtime parameter tuple is intentionally tensor-only so PyTorch can differentiate with respect
to initial state variables and selected scalar parameters.

Optional prescribed vertical mixing coefficients can be passed to `forward_mixed(...)` or
`run_cgrid_ocean(..., vertical_mixing=...)` as a fixed tuple, per-step sequence, or callable
provider:

```python
vertical_mixing = (K_u, K_v, K_T, K_S)
```

`K_u`, `K_T`, and `K_S` use interface shape `(nz + 1, ny, nx)`, and `K_v` uses
`(nz + 1, ny + 1, nx)`.

The run driver accepts atmospheric forcing tuples and converts them internally with a
COARE-like bulk parameterization before applying prototype surface flux forcing:

```python
forcing = (u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip)
result = run_cgrid_ocean(model, state, params, steps=24, forcing=forcing)
```

Construct grids with spherical helpers or native MOM6/FRE `ocean_hgrid.nc` files.

```python
from torchzcore import CGridOceanCore, load_mom6_hgrid

hgrid = load_mom6_hgrid("/path/to/ocean_hgrid.nc")
model = CGridOceanCore.from_mom6_hgrid(hgrid)
```

For native MOM6 topography, build fixed-z layer thickness and configure the model mask from
`ocean_topog.nc`:

```python
from torchzcore import CGridOceanCore, fixed_z_layer_thickness, load_mom6_topog

z_interfaces = torch.tensor([0.0, 5.0, 10.0, 20.0, 50.0], dtype=torch.float64)
topog = load_mom6_topog("/path/to/ocean_topog.nc")
h = fixed_z_layer_thickness(topog.depth, z_interfaces)
model = CGridOceanCore.from_mom6_files("/path/to/ocean_hgrid.nc", "/path/to/ocean_topog.nc", z_interfaces)
```

To initialize directly from a MOM6 restart, including native C-grid velocity placement and
cell-centered `h`, `T`, `S`, and `eta`:

```python
from torchzcore import CGridOceanCore

model, state = CGridOceanCore.from_mom6_dataset_files(
    "/path/to/ocean_hgrid.nc",
    "/path/to/ocean_topog.nc",
    "/path/to/MOM.res.nc",
    barotropic_substeps=10,
    tracer_advection="plm",
)
```

## What Is Implemented

- `CGridOceanCore` for fixed-z C-grid velocity, tracers, eta, forcing, wet masks, and autodiff.
- `CGridFreeSurfaceCore` for a smaller face-velocity/eta-only C-grid step used by operator tests.
- Sphere-only structured C-grid metrics, including global cyclic longitude grids and MOM6/FRE
  supergrid conversion.
- Native MOM6/FRE `ocean_hgrid.nc`, `ocean_topog.nc`, and `MOM.res.nc` loading into
  `(u_face, v_face, h, T, S, eta)`.
- Fixed-z layer construction from topographic depth and restart vertical interfaces.
- Native C-grid velocity handling, including grid-relative/geographic rotation diagnostics using
  MOM6 `angle_dx`.
- C-grid continuity, free-surface update, pressure-gradient, Coriolis, drag, kinetic energy,
  centered tracer advection, and monotone PLM tracer advection.
- Horizontal diffusion plus prescribed differentiable interface `Kz` vertical diffusion for
  velocity and tracers.
- Compact differentiable KPP-like `Kz` closure built from stratification, shear, surface forcing,
  and mixed-layer diagnostics.
- Explicit differentiable barotropic/baroclinic split with barotropic subcycling, CFL diagnostics,
  transport-mean depth-integrated fluxes, and transport-consistent tracer advection velocities.
- C-grid surface forcing for wind stress, heat flux, and salt flux.
- COARE-like atmospheric-to-surface flux conversion for differentiable bulk forcing workflows.
- Python-side forced-run driver with sampled stability, horizontal/barotropic/vertical-mixing CFL,
  tracer, eta, and dry-cell diagnostics.
- C-grid integration, TLM/JVP, adjoint/VJP, pack/unpack, `torch.export`, finite-difference, and
  dot-product validation helpers.

## Examples

Run examples from this directory:

```bash
python examples/mom6_hgrid.py
python examples/cgrid_free_surface.py
python examples/cgrid_momentum.py
python examples/cgrid_core.py
python examples/cgrid_ocean.py
python examples/visual_solution.py
python examples/tlm_adjoint_impulse.py examples/config/tlm_adjoint_impulse.yaml
python examples/realistic_run.py
```

The plotting extra enables `examples/visual_solution.py`, which writes
`examples/output/visual_solution.png` with global longitude/latitude panels for surface
temperature, sea-surface height, speed, topography, and forward-difference tendencies. When the
local MOM6 hgrid/topography/restart fixtures are available, it plots that native grid; otherwise it
falls back to a synthetic global grid. This visual example still uses a tiny restart timestep for
plot smoothness.
It also enables `examples/tlm_adjoint_impulse.py`, which writes
`examples/output/tlm_adjoint_impulse.png` with a restart-based TLM/adjoint impulse-response
diagnostic and dot-product consistency residual. This path reads file/model/run controls and the
realistic runtime parameter tuple from
`examples/config/tlm_adjoint_impulse.yaml`, and requires the local MOM6 hgrid/topography/restart
fixtures.
`examples/realistic_run.py` writes `examples/output/realistic_run.png` with a restart-based
forced integration, a short timestep ramp, and sampled horizontal, barotropic, and vertical
mixing CFL diagnostics. With the provided low-resolution MOM6/SOCA fixtures, the current example is
configured for a 100-second baroclinic timestep and reports the timestep ramp outcome before running.

## Autodiff And Validation

TLM and adjoint products are computed with PyTorch autodiff, not hand-written tangent-linear or
adjoint kernels:

```python
from torchzcore import adjoint_product_cgrid_ocean, inner_product, tlm_product_cgrid_ocean

tlm = tlm_product_cgrid_ocean(model, state, params, state_perturbation, steps=4)
adjoint, _ = adjoint_product_cgrid_ocean(
    model, state, params, output_cotangent, steps=4, wrt_params=False
)
residual = (inner_product(tlm, output_cotangent) - inner_product(state_perturbation, adjoint)).abs()
```

The test suite covers multi-step gradients, TLM/adjoint dot-product consistency, restart-loaded
impulse tests, wet/dry masking, C-grid transport consistency, velocity rotation diagnostics, and the
runnable examples.

## Current Limits

This prototype does not implement open boundaries, polar-fold coupling, ALE remapping, MPI domain
decomposition, restart writing, file-driven forcing, sea ice, or production MOM6 numerics. The
barotropic/baroclinic split is a compact differentiable C-grid subcycle, not MOM6's full production
split-explicit solver with corrective pseudo-fluxes. Pressure, diffusion, forcing, vertical mixing,
tracer advection, and Coriolis terms are compact differentiable prototypes rather than MOM6
production algorithms, and the included bulk conversion is a simplified COARE-like parameterization.
