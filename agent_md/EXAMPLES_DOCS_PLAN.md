# Examples And README Milestone

## Summary

Add tested, runnable examples and concise README guidance so users can exercise the current `mom6torch` capabilities: unforced forward integration, forced integration, masks/bathymetry, TLM products, adjoint products, and parameter/forcing gradients. Use scripts plus Markdown docs, not notebooks, so examples stay lightweight and CI-testable.

## Key Changes

- Add `mom6torch/README.md` with install/test instructions, ABI notes, examples, and current limitations.
- Add runnable scripts under `mom6torch/examples/` for forward integration, forced integration, TLM/adjoint, masked domains, and gradients.
- Add a test that executes every example script and requires exit code `0`.

## Test Plan

- Keep the full `tests/torchzcore` suite passing.
- Each example asserts finite outputs or gradient/adjoint invariants internally.
- Example tests run scripts with `subprocess.run(...)` from the `mom6torch` directory.

## Assumptions

- Examples are documentation-quality smoke workflows, not benchmarks.
- Notebook tutorials are deferred until the API stabilizes further.
