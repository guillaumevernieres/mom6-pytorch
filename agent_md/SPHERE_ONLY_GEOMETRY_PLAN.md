# Sphere-Only Geometry Cleanup Plan

## Summary

Make `mom6torch` fully sphere-only in code, tests, examples, docs, and plans. `ZCoordinateOceanCore` and subclasses require longitude/latitude coordinates and always use spherical metric operators.

## Key Changes

- Require longitude/latitude in model constructors.
- Remove scalar-spacing model construction and the dual-geometry timestep branch.
- Promote spherical metric operators to the primary horizontal operator API.
- Update examples, tests, exports, and docs to use longitude/latitude grids.

## Test Plan

- Confirm no active references remain to scalar-spacing model construction or alternate horizontal geometry.
- Run the full Python test suite.

## Assumptions

- Longitude/latitude are 1D regular coordinates in degrees by default.
- No periodic longitude, polar treatment, latitude-dependent Coriolis, or new physics is added in this cleanup.
