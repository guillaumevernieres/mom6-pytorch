# C-Grid Free-Surface Core Plan

## Goal

Add a standalone native C-grid prognostic model path that advances face-normal velocities and sea-surface height on structured MOM6-style metrics while preserving PyTorch autodiff support.

## Scope

- Keep `ZCoordinateOceanCore` unchanged as the existing tracer-oriented fixed z-coordinate core.
- Add `CGridState = (u_face, v_face, h, eta)`.
- Add `CGridFreeSurfaceCore(torch.nn.Module)`:
  - constructed from a `StructuredCGrid`, tracer-cell `coriolis`, and optional 3D `wet_mask`,
  - exposes `forward(u_face, v_face, h, eta, dt, drag, gravity)`,
  - returns `(u_face_new, v_face_new, h, eta_new)`,
  - updates velocity with `cgrid_momentum_tendency`,
  - updates eta with `cgrid_advance_eta`,
  - returns fixed z-layer thickness `h` unchanged,
  - masks dry velocity faces and dry eta columns.
- Add `CGridFreeSurfaceCore.from_mom6_hgrid(hgrid, wet_mask=None)` for native MOM6/FRE `ocean_hgrid.nc` metrics.
- Export the new state alias and module from `torchzcore`.
- Add an example that loads the low-resolution MOM6 hgrid fixture, runs several steps, and prints finite diagnostics.

## Tests

- Output shapes are stable and `h` is unchanged.
- Uniform eta with zero velocity remains stable.
- Sloped eta accelerates `u_face` in the expected pressure-gradient direction.
- Linear drag damps velocity norm when eta gradients and Coriolis are absent.
- Divergent face velocities change eta.
- Wet masks zero dry face velocities and dry-column eta response.
- Gradients flow through `u_face`, `v_face`, `h`, `eta`, `drag`, and `gravity`.
- JVP/VJP dot-product consistency holds for one-step and multi-step integrations.
- Generated tiny MOM6 hgrid and optional provided MOM6 hgrid fixture both run finite forward steps.
