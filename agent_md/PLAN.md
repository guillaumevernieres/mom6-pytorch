# V0 Plan: Differentiable PyTorch Z-Coordinate Ocean Core

## Summary

Create a standalone minimal PyTorch project implementing a MOM6-inspired fixed z-coordinate ocean core. V0 must prioritize PyTorch autodiff, TorchScript export, and a C++ forward-load smoke test.

## Key Changes

- Build a small Python package with a `torch.nn.Module` ocean model using tensors for `u`, `v`, `h`, `T`, and `S`.
- Implement one explicit differentiable timestep on a closed rectangular grid with fixed z layers.
- Include simple momentum, continuity, tracer advection/diffusion, and linear EOS pressure coupling.
- Use only TorchScript-compatible PyTorch ops: no NumPy in model code, no `.detach()`, no custom kernels, and no gradient-breaking in-place updates.
- Define a stable tensor ABI for scripted execution: model inputs are state tensors plus optional scalar/tensor parameters; outputs are the updated state tensors.

## Tests

- Python tests for shape stability, deterministic one-step output, and multi-step differentiability.
- Autodiff tests verifying gradients with respect to initial `u`, `v`, `h`, `T`, `S`, and selected parameters.
- JVP/VJP dot-product test for TLM/adjoint consistency.
- TorchScript test using `torch.jit.script` and save/load roundtrip.
- C++ smoke test that loads the scripted artifact and runs one forward timestep.

## Assumptions

- V0 is not a line-by-line MOM6 port; it is a differentiable PyTorch prototype shaped by MOM6 z-coordinate concepts.
- No ALE remapping, barotropic split solver, open boundaries, vertical mixing schemes, MPI, restarts, diagnostics, sea ice, or forcing files.
- PyTorch autodiff is mandatory; any implementation choice that prevents autodiff is rejected.
