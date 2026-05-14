# Modern Export Milestone

## Summary

Add modern `torch.export` coverage for the base unforced `ZCoordinateOceanCore` while keeping existing TorchScript and C++ smoke tests intact. This gives the project a current PyTorch export path without disrupting the stable tuple ABI or the legacy compatibility path.

## Key Changes

- Add `torchzcore.exporting` with deterministic example-state, example-parameter, and base-core export helpers.
- Use `torch.export.export` on the base `ZCoordinateOceanCore` one-step forward only.
- Keep `ZCoordinateOceanCore.forward(u, v, h, T, S, dt, viscosity, diffusivity, drag, alpha, beta)` unchanged.
- Keep forced wrapper export out of scope for this milestone.

## Test Plan

- Keep the full `tests/torchzcore` suite passing.
- Add tests that exported base-core output matches eager output for default and masked models.
- Add optional export save/load roundtrip when the installed PyTorch exposes stable save/load APIs.

## Assumptions

- Modern export is for the base one-step core only.
- Fixed-shape export is acceptable; dynamic-shape export is deferred.
- Exported artifacts are test artifacts, not committed files.
