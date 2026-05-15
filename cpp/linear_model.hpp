#pragma once

#include "model.hpp"  // State, Params, ModelAuxControl

// Perturbation of State: same tensor shapes, different semantics.
// Maps to OOPS Increment<MODEL>.
struct Increment {
    torch::Tensor u_face;  // [nz, ny,   nx]
    torch::Tensor v_face;  // [nz, ny+1, nx]
    torch::Tensor h;       // [nz, ny,   nx]
    torch::Tensor T;       // [nz, ny,   nx]
    torch::Tensor S;       // [nz, ny,   nx]
    torch::Tensor eta;     // [    ny,   nx]
    double time_s = 0.0;
};

// Perturbation of ModelAuxControl: atmospheric state perturbation.
// Maps to OOPS ModelAuxIncrement<MODEL>.
// Leave tensors default-constructed (undefined) to signal "no aux perturbation".
struct ModelAuxIncrement {
    torch::Tensor u10;
    torch::Tensor v10;
    torch::Tensor t_air;
    torch::Tensor q_air;
    torch::Tensor p_air;
    torch::Tensor sw_down;
    torch::Tensor lw_down;
    torch::Tensor precip;

    bool has_forcing() const { return u10.defined(); }
};

// LinearModel: thin wrapper around a TorchScript module exposing TL and AD steps.
//
// Expected TorchScript methods:
//
//   set_trajectory(u_face, v_face, h, T, S, eta,
//                  dt, viscosity, diffusivity, drag, alpha, beta, gravity)
//   -> None
//     Stores the nonlinear trajectory at the current time for use in stepTL / stepAD.
//     Called after each nonlinear forecast step via setTrajectory().
//
//   step_tl(du_face, dv_face, dh, dT, dS, deta,
//           dt, viscosity, diffusivity, drag, alpha, beta, gravity)
//   -> Tuple[Tensor x6]
//     Applies one tangent-linear step: dx_{k+1} = M_k * dx_k.
//
//   step_ad(du_face, dv_face, dh, dT, dS, deta,
//           dt, viscosity, diffusivity, drag, alpha, beta, gravity)
//   -> Tuple[Tensor x6]
//     Applies one adjoint step: dx_k = M_k^T * dx_{k+1}.
//     NOTE: the AD forecast loop runs backward through time; the caller is
//     responsible for providing the correct trajectory checkpoint before
//     each stepAD() call.
class LinearModel {
public:
    explicit LinearModel(const std::string& script_path);

    // Store the linearization point; call after each nonlinear step.
    void setTrajectory(const State& traj, const Params& params,
                       const ModelAuxControl& aux = {});

    // Tangent-linear interface (forward in time).
    void initializeTL(Increment& dx) const;
    void stepTL(Increment& dx, const Params& params,
                const ModelAuxIncrement& daux = {}) const;
    void finalizeTL(Increment& dx) const;

    // Adjoint interface (backward in time).
    void initializeAD(Increment& dx) const;
    void stepAD(Increment& dx, const Params& params,
                ModelAuxIncrement& daux) const;  // daux is non-const: AD accumulates into it
    void finalizeAD(Increment& dx) const;

    // Convenience forecast loops.
    void forecastTL(Increment& dx, const Params& params, int n_steps,
                    const ModelAuxIncrement& daux = {}) const;

    // NOTE: forecastAD runs backward through time (k = n_steps-1 .. 0).
    // A production implementation would replay stored trajectory checkpoints
    // before each stepAD call.  This prototype issues a single setTrajectory
    // before the loop and steps backward with the same stored state.
    void forecastAD(Increment& dx, const Params& params, int n_steps,
                    ModelAuxIncrement& daux) const;

private:
    void unpack_increment(const torch::jit::IValue& output, Increment& dx) const;

    mutable torch::jit::script::Module module_;  // forward() is not const in libtorch
};
