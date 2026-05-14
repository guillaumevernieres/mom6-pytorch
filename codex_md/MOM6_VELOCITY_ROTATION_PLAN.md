# MOM6 Velocity Rotation Diagnostics Plan

## Goal

Add diagnostic/I/O helpers that rotate grid-relative MOM6 velocity components into geographic
east/north components using native `angle_dx`. The model timestep remains grid-relative.

## Implementation

- Add `mom6_hgrid_cell_angle(hgrid)` by averaging the four surrounding supergrid `angle_dx`
  vertices to cell centers.
- Add `grid_to_geographic_velocity(u, v, angle)` using:
  - `u_east = u * cos(angle) - v * sin(angle)`
  - `v_north = u * sin(angle) + v * cos(angle)`
- Add `geographic_to_grid_velocity(u_east, v_north, angle)` as the inverse transpose rotation.
- Support 2D and 3D velocity tensors through PyTorch broadcasting.
- Update the MOM6 hgrid example to report geographic surface speed.

## Tests

- Zero angle leaves velocities unchanged.
- A 90 degree angle maps grid-x velocity to geographic north.
- Grid/geographic roundtrip reproduces the original components.
- Rotation broadcasts cell-centered angles over vertical levels.
- Gradients flow through velocity components and angle.
- Native hgrid angle interpolation has the expected shape and finite values.

## Scope Limits

This is diagnostic rotation only. The prognostic model state remains grid-relative, and the timestep
dynamics do not yet use `angle_dx` internally.
