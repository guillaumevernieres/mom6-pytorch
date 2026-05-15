#include "model.hpp"

#include <iostream>
#include <stdexcept>

Model::Model(const std::string& script_path) {
    try {
        module_ = torch::jit::load(script_path);
        module_.eval();
    } catch (const c10::Error& e) {
        throw std::runtime_error(
            "Failed to load TorchScript model from '" + script_path + "': " + e.what());
    }
}

void Model::initialize(State& /*state*/) const {
    // Hook point: future home of atlas halo setup, restart read, etc.
}

void Model::unpack_state(const torch::jit::IValue& output, State& state) const {
    if (!output.isTuple()) {
        throw std::runtime_error("Model: forward did not return a tuple");
    }
    const auto& elems = output.toTuple()->elements();
    if (elems.size() != 6) {
        throw std::runtime_error(
            "Model: expected 6-tuple from forward, got " + std::to_string(elems.size()));
    }
    state.u_face = elems[0].toTensor();
    state.v_face = elems[1].toTensor();
    state.h      = elems[2].toTensor();
    state.T      = elems[3].toTensor();
    state.S      = elems[4].toTensor();
    state.eta    = elems[5].toTensor();
}

void Model::step(State& state, const Params& params, const ModelAuxControl& aux) const {
    std::vector<torch::jit::IValue> inputs = {
        state.u_face,
        state.v_face,
        state.h,
        state.T,
        state.S,
        state.eta,
        params.dt,
        params.viscosity,
        params.diffusivity,
        params.drag,
        params.alpha,
        params.beta,
        params.gravity,
    };

    torch::jit::IValue output;
    if (aux.has_forcing()) {
        inputs.push_back(aux.u10);
        inputs.push_back(aux.v10);
        inputs.push_back(aux.t_air);
        inputs.push_back(aux.q_air);
        inputs.push_back(aux.p_air);
        inputs.push_back(aux.sw_down);
        inputs.push_back(aux.lw_down);
        inputs.push_back(aux.precip);
        output = module_.get_method("forward_forced_atmos")(inputs);
    } else {
        output = module_.forward(inputs);
    }

    unpack_state(output, state);
    state.time_s += params.dt.item<double>();
}

void Model::finalize(State& /*state*/) const {
    // Hook point: future home of restart write, diagnostics flush, etc.
}

void Model::forecast(State& state, const Params& params, int n_steps,
                     const ModelAuxControl& aux) const {
    if (n_steps < 0) {
        throw std::invalid_argument("Model::forecast: n_steps must be non-negative");
    }
    initialize(state);
    const char* mode = aux.has_forcing() ? "forced" : "free";
    for (int i = 0; i < n_steps; ++i) {
        step(state, params, aux);
        std::cout << "step " << (i + 1) << "/" << n_steps
                  << "  [" << mode << "]"
                  << "  t=" << state.time_s << " s\n";
    }
    finalize(state);
}
