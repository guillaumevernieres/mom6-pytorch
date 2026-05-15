"""Export a trivial identity ocean step as a TorchScript artifact (model.pt).

Exports both the nonlinear model (forward, forward_forced_atmos) and the
linearized model methods (set_trajectory, step_tl, step_ad), all with identity
implementations for smoke-testing the C++ Model and LinearModel classes.
"""

import torch
from torch import Tensor
import torch.nn as nn


class IdentityOceanStep(nn.Module):
    """Return state unchanged — a no-op stand-in for a real ocean kernel."""

    # ------------------------------------------------------------------ #
    # Nonlinear model                                                      #
    # ------------------------------------------------------------------ #

    def forward(
        self,
        u_face: Tensor, v_face: Tensor, h: Tensor,
        T: Tensor, S: Tensor, eta: Tensor,
        dt: Tensor, viscosity: Tensor, diffusivity: Tensor,
        drag: Tensor, alpha: Tensor, beta: Tensor, gravity: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return (u_face, v_face, h, T, S, eta)

    @torch.jit.export
    def forward_forced_atmos(
        self,
        u_face: Tensor, v_face: Tensor, h: Tensor,
        T: Tensor, S: Tensor, eta: Tensor,
        dt: Tensor, viscosity: Tensor, diffusivity: Tensor,
        drag: Tensor, alpha: Tensor, beta: Tensor, gravity: Tensor,
        u10: Tensor, v10: Tensor, t_air: Tensor, q_air: Tensor,
        p_air: Tensor, sw_down: Tensor, lw_down: Tensor, precip: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return (u_face, v_face, h, T, S, eta)

    # ------------------------------------------------------------------ #
    # Linear model                                                         #
    # ------------------------------------------------------------------ #

    @torch.jit.export
    def set_trajectory(
        self,
        u_face: Tensor, v_face: Tensor, h: Tensor,
        T: Tensor, S: Tensor, eta: Tensor,
        dt: Tensor, viscosity: Tensor, diffusivity: Tensor,
        drag: Tensor, alpha: Tensor, beta: Tensor, gravity: Tensor,
    ) -> None:
        # No-op: a real implementation would store these as trajectory buffers.
        pass

    @torch.jit.export
    def step_tl(
        self,
        du_face: Tensor, dv_face: Tensor, dh: Tensor,
        dT: Tensor, dS: Tensor, deta: Tensor,
        dt: Tensor, viscosity: Tensor, diffusivity: Tensor,
        drag: Tensor, alpha: Tensor, beta: Tensor, gravity: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        # Identity TL: a real implementation applies M_k * dx using the
        # stored trajectory to linearise the nonlinear step.
        return (du_face, dv_face, dh, dT, dS, deta)

    @torch.jit.export
    def step_ad(
        self,
        du_face: Tensor, dv_face: Tensor, dh: Tensor,
        dT: Tensor, dS: Tensor, deta: Tensor,
        dt: Tensor, viscosity: Tensor, diffusivity: Tensor,
        drag: Tensor, alpha: Tensor, beta: Tensor, gravity: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        # Identity AD: a real implementation applies M_k^T * dx using the
        # stored trajectory.
        return (du_face, dv_face, dh, dT, dS, deta)


if __name__ == "__main__":
    import pathlib
    import sys

    default = pathlib.Path("model.pt")
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else default
    scripted = torch.jit.script(IdentityOceanStep())
    scripted.save(str(out))
    print(f"Saved {out}")
