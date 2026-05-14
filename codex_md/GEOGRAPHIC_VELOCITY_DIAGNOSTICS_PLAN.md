# Geographic Velocity Diagnostic Output Plan

## Goal

Add state-level helpers for converting grid-relative model velocity components to geographic
east/north diagnostics without changing model dynamics.

## Implementation

- Add `state_grid_to_geographic_velocity(state, angle)` for full 3D state velocities.
- Add `surface_geographic_speed(state, angle)` for plotting and quick diagnostics.
- Add `state_with_geographic_velocity(state, angle)` as a diagnostic tuple with geographic velocity
  components and original `h`, `T`, `S` references.
- Update the MOM6 hgrid example to use the state-level speed helper.

## Tests

- Verify state-level rotation matches direct component rotation.
- Verify surface speed matches the norm of rotated surface velocities.
- Verify zero-angle diagnostic state preserves velocities and nonvelocity tensors.
- Verify gradients flow through velocity components and angle.
- Verify tiny and provided MOM6 hgrids produce finite geographic speed diagnostics.

## Scope Limits

This is diagnostic output only. Prognostic state variables and timestep dynamics remain
grid-relative.
