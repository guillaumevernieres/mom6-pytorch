# Native C-Grid Momentum Tendency Skeleton Plan

## Goal

Add standalone MOM6-style C-grid momentum tendencies without changing the existing collocated model
timestep.

## Implementation

- Add `cgrid_surface_pressure_gradient(...)` on velocity faces.
- Add `cgrid_coriolis_tendency(...)` using simple opposite-face interpolation.
- Add `cgrid_linear_drag_tendency(...)`.
- Add `cgrid_momentum_tendency(...)` combining surface pressure, Coriolis, and drag.
- Add a MOM6 hgrid example that computes finite C-grid momentum tendency norms.

## Tests

- Uniform eta gives zero surface pressure gradient.
- Sloped eta accelerates zonal face velocity with the expected sign.
- Zero velocity gives zero Coriolis and drag tendencies.
- Drag opposes velocity.
- Wet masks zero dry-face tendencies.
- Gradients and JVP/VJP dot-product consistency pass.
- Tiny generated and optional provided MOM6 hgrids run finite tendencies.

## Scope Limits

This is not a prognostic native C-grid model yet. Nonlinear advection, viscosity, baroclinic
pressure, vertical mixing, tripolar fold treatment, and full MOM6 momentum numerics remain future
work.
