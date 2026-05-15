#include "linear_model.hpp"

#include <iostream>
#include <stdexcept>

LinearModel::LinearModel(const std::string& script_path) {
    try {
        module_ = torch::jit::load(script_path);
        module_.eval();
    } catch (const c10::Error& e) {
        throw std::runtime_error(
            "Failed to load TorchScript linear model from '" + script_path + "': " + e.what());
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

static std::vector<torch::jit::IValue> state_param_inputs(
    const State& traj, const Params& params)
{
    return {
        traj.u_face, traj.v_face, traj.h, traj.T, traj.S, traj.eta,
        params.dt, params.viscosity, params.diffusivity,
        params.drag, params.alpha, params.beta, params.gravity,
    };
}

static std::vector<torch::jit::IValue> increment_param_inputs(
    const Increment& dx, const Params& params)
{
    return {
        dx.u_face, dx.v_face, dx.h, dx.T, dx.S, dx.eta,
        params.dt, params.viscosity, params.diffusivity,
        params.drag, params.alpha, params.beta, params.gravity,
    };
}

void LinearModel::unpack_increment(const torch::jit::IValue& output,
                                    Increment& dx) const {
    if (!output.isTuple()) {
        throw std::runtime_error("LinearModel: TorchScript method did not return a tuple");
    }
    const auto& elems = output.toTuple()->elements();
    if (elems.size() != 6) {
        throw std::runtime_error(
            "LinearModel: expected 6-tuple, got " + std::to_string(elems.size()));
    }
    dx.u_face = elems[0].toTensor();
    dx.v_face = elems[1].toTensor();
    dx.h      = elems[2].toTensor();
    dx.T      = elems[3].toTensor();
    dx.S      = elems[4].toTensor();
    dx.eta    = elems[5].toTensor();
}

// ---------------------------------------------------------------------------
// Trajectory
// ---------------------------------------------------------------------------

void LinearModel::setTrajectory(const State& traj, const Params& params,
                                  const ModelAuxControl& /*aux*/) {
    auto inputs = state_param_inputs(traj, params);
    auto result = module_.get_method("set_trajectory")(inputs);
    // set_trajectory returns None; nothing to unpack.
    (void)result;
}

// ---------------------------------------------------------------------------
// Tangent-linear
// ---------------------------------------------------------------------------

void LinearModel::initializeTL(Increment& /*dx*/) const {
    // Hook point: future home of halo setup for the increment.
}

void LinearModel::stepTL(Increment& dx, const Params& params,
                          const ModelAuxIncrement& /*daux*/) const {
    auto inputs = increment_param_inputs(dx, params);
    auto output = module_.get_method("step_tl")(inputs);
    unpack_increment(output, dx);
    dx.time_s += params.dt.item<double>();
}

void LinearModel::finalizeTL(Increment& /*dx*/) const {
    // Hook point: future home of increment output / cleanup.
}

// ---------------------------------------------------------------------------
// Adjoint
// ---------------------------------------------------------------------------

void LinearModel::initializeAD(Increment& /*dx*/) const {
    // Hook point: future home of adjoint halo setup.
}

void LinearModel::stepAD(Increment& dx, const Params& params,
                          ModelAuxIncrement& /*daux*/) const {
    auto inputs = increment_param_inputs(dx, params);
    auto output = module_.get_method("step_ad")(inputs);
    unpack_increment(output, dx);
    // AD propagates backward: subtract dt so time_s decreases each step.
    dx.time_s -= params.dt.item<double>();
}

void LinearModel::finalizeAD(Increment& /*dx*/) const {
    // Hook point: adjoint cleanup.
}

// ---------------------------------------------------------------------------
// Forecast loops
// ---------------------------------------------------------------------------

void LinearModel::forecastTL(Increment& dx, const Params& params,
                               int n_steps,
                               const ModelAuxIncrement& daux) const {
    if (n_steps < 0) {
        throw std::invalid_argument("LinearModel::forecastTL: n_steps must be non-negative");
    }
    initializeTL(dx);
    for (int i = 0; i < n_steps; ++i) {
        stepTL(dx, params, daux);
        std::cout << "TL step " << (i + 1) << "/" << n_steps
                  << "  t=" << dx.time_s << " s\n";
    }
    finalizeTL(dx);
}

void LinearModel::forecastAD(Increment& dx, const Params& params,
                               int n_steps, ModelAuxIncrement& daux) const {
    if (n_steps < 0) {
        throw std::invalid_argument("LinearModel::forecastAD: n_steps must be non-negative");
    }
    // AD loop runs backward: k = n_steps-1 .. 0.
    // A production implementation would load the trajectory checkpoint for
    // step k (stored during the nonlinear forecast) before calling stepAD.
    initializeAD(dx);
    for (int i = n_steps - 1; i >= 0; --i) {
        stepAD(dx, params, daux);
        std::cout << "AD step " << (n_steps - i) << "/" << n_steps
                  << "  t=" << dx.time_s << " s\n";
    }
    finalizeAD(dx);
}
