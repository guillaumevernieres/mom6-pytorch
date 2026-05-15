#pragma once

#include <string>
#include <torch/script.h>

// Ocean state: six prognostic fields + elapsed time in seconds.
// Tensor shapes follow the Python ABI:
//   u_face  [nz, ny,   nx]
//   v_face  [nz, ny+1, nx]
//   h       [nz, ny,   nx]
//   T       [nz, ny,   nx]
//   S       [nz, ny,   nx]
//   eta     [    ny,   nx]
struct State {
    torch::Tensor u_face;
    torch::Tensor v_face;
    torch::Tensor h;
    torch::Tensor T;
    torch::Tensor S;
    torch::Tensor eta;
    double time_s = 0.0;
};

// Runtime parameters matching Python CGridOceanParams:
//   (dt, viscosity, diffusivity, drag, alpha, beta, gravity) — all scalars.
struct Params {
    torch::Tensor dt;
    torch::Tensor viscosity;
    torch::Tensor diffusivity;
    torch::Tensor drag;
    torch::Tensor alpha;
    torch::Tensor beta;
    torch::Tensor gravity;
};

// Atmospheric boundary conditions matching Python CGridAtmosphericForcing:
//   (u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip)
//
// The COARE bulk flux conversion and the scaling into model units are handled
// inside the TorchScript forward_forced_atmos() method — no flux math in C++.
//
// Leave tensors default-constructed (undefined) to signal "no forcing";
// Model::step() dispatches to forward() vs forward_forced_atmos() accordingly.
struct ModelAuxControl {
    torch::Tensor u10;      // [ny, nx]  10m zonal wind speed        [m s-1]
    torch::Tensor v10;      // [ny, nx]  10m meridional wind speed    [m s-1]
    torch::Tensor t_air;    // [ny, nx]  near-surface air temperature [K]
    torch::Tensor q_air;    // [ny, nx]  near-surface specific humidity [kg kg-1]
    torch::Tensor p_air;    // [ny, nx]  surface air pressure         [Pa]
    torch::Tensor sw_down;  // [ny, nx]  downwelling shortwave        [W m-2]
    torch::Tensor lw_down;  // [ny, nx]  downwelling longwave         [W m-2]
    torch::Tensor precip;   // [ny, nx]  precipitation                [m s-1]

    bool has_forcing() const { return u10.defined(); }
};

// Thin Model wrapper around a TorchScript module.
//
// Expected TorchScript methods:
//   forward(u_face, v_face, h, T, S, eta,
//           dt, viscosity, diffusivity, drag, alpha, beta, gravity)
//   -> Tuple[Tensor x6]
//
//   forward_forced_atmos(u_face, v_face, h, T, S, eta,
//                        dt, viscosity, diffusivity, drag, alpha, beta, gravity,
//                        u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip)
//   -> Tuple[Tensor x6]
class Model {
public:
    explicit Model(const std::string& script_path);

    void initialize(State& state) const;
    void step(State& state, const Params& params,
              const ModelAuxControl& aux = {}) const;
    void finalize(State& state) const;
    void forecast(State& state, const Params& params, int n_steps,
                  const ModelAuxControl& aux = {}) const;

private:
    void unpack_state(const torch::jit::IValue& output, State& state) const;

    mutable torch::jit::script::Module module_;  // forward() is not const in libtorch
};
