# Validation Harness Milestone

## Summary

Add a small public validation module that centralizes finite-difference, conservation, and TLM/adjoint consistency checks. This reduces duplicated test logic and gives users reusable tools for validating their own masked, forced, differentiable experiments.

## Key Changes

- Add `torchzcore.validation` as public API.
- Add helpers for centered finite-difference directional derivative checks, TLM/adjoint dot-product checks, finite-output checks, static fixed-z `h` checks, closed-domain continuity conservation checks, and masked dry-cell zero checks.
- Add a runnable validation example.

## Test Plan

- Keep the full `tests/torchzcore` suite passing.
- Add tests covering validation helpers on unforced, forced, fixed-z, and masked workflows.
- Refactor at least one duplicated TLM/adjoint test to use the new helper.

## Assumptions

- Validation helpers are diagnostics, not a formal verification framework.
- Helpers return tensors or simple tuples and leave tolerances to callers.
