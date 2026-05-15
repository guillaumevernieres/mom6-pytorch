# Visual Example Plan

## Summary

Add a runnable visual example that integrates the ocean core for several timesteps and saves a plot of the evolving solution. Use optional `matplotlib` so the core package remains lightweight and existing non-visual examples still run with only `torch`.

## Key Changes

- Add an optional plotting dependency extra in `pyproject.toml`.
- Add `examples/visual_solution.py` that runs a deterministic model for several timesteps and saves `examples/output/visual_solution.png`.
- Use a non-interactive plotting backend and degrade gracefully when `matplotlib` is unavailable.
- Update README examples with the optional visual command and output location.

## Test Plan

- Include the visual example in the subprocess example test.
- When `matplotlib` is importable, verify the PNG is created and non-empty.
- Run the full Python suite.

## Assumptions

- The plot is saved to disk, not displayed interactively.
- `matplotlib` remains optional.
- The example prioritizes deterministic, fast execution over physical realism.
