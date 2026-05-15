#include "linear_model.hpp"
#include "model.hpp"

#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    const std::string script_path = (argc > 1) ? argv[1] : "model.pt";

    const int nz = 3, ny = 3, nx = 4;
    auto opts = torch::TensorOptions().dtype(torch::kFloat64);

    auto make_state = [&]() {
        State s;
        s.u_face = torch::zeros({nz, ny,     nx}, opts);
        s.v_face = torch::zeros({nz, ny + 1, nx}, opts);
        s.h      = torch::full ({nz, ny,     nx}, 4.0,  opts);
        s.T      = torch::full ({nz, ny,     nx}, 10.0, opts);
        s.S      = torch::full ({nz, ny,     nx}, 35.0, opts);
        s.eta    = torch::zeros({ny, nx},         opts);
        s.time_s = 0.0;
        return s;
    };

    auto make_increment = [&]() {
        Increment dx;
        dx.u_face = torch::randn({nz, ny,     nx}, opts) * 1.0e-3;
        dx.v_face = torch::randn({nz, ny + 1, nx}, opts) * 1.0e-3;
        dx.h      = torch::randn({nz, ny,     nx}, opts) * 1.0e-2;
        dx.T      = torch::randn({nz, ny,     nx}, opts) * 1.0e-2;
        dx.S      = torch::randn({nz, ny,     nx}, opts) * 1.0e-3;
        dx.eta    = torch::randn({ny, nx},         opts) * 1.0e-4;
        dx.time_s = 0.0;
        return dx;
    };

    Params params;
    params.dt          = torch::tensor(3600.0, opts);
    params.viscosity   = torch::tensor(8.0e-4, opts);
    params.diffusivity = torch::tensor(4.0e-4, opts);
    params.drag        = torch::tensor(1.0e-4, opts);
    params.alpha       = torch::tensor(2.0e-4, opts);
    params.beta        = torch::tensor(8.0e-4, opts);
    params.gravity     = torch::tensor(9.81,   opts);

    std::cout << "Loading model from: " << script_path << "\n\n";
    Model        model(script_path);
    LinearModel  lmodel(script_path);

    // ------------------------------------------------------------------ //
    // 1. Nonlinear forecast with atmospheric forcing                      //
    // ------------------------------------------------------------------ //
    std::cout << "=== Nonlinear forecast ===\n";
    ModelAuxControl aux;
    aux.u10     = torch::full({ny, nx},  5.0,    opts);
    aux.v10     = torch::zeros({ny, nx},         opts);
    aux.t_air   = torch::full({ny, nx},  285.0,  opts);
    aux.q_air   = torch::full({ny, nx},  5.0e-3, opts);
    aux.p_air   = torch::full({ny, nx},  1013e2, opts);
    aux.sw_down = torch::full({ny, nx},  200.0,  opts);
    aux.lw_down = torch::full({ny, nx},  300.0,  opts);
    aux.precip  = torch::zeros({ny, nx},         opts);

    State state = make_state();
    const int n_steps = 3;
    model.initialize(state);
    for (int k = 0; k < n_steps; ++k) {
        lmodel.setTrajectory(state, params, aux);  // store linearization point
        model.step(state, params, aux);
        std::cout << "NL step " << (k + 1) << "/" << n_steps
                  << "  t=" << state.time_s << " s\n";
    }
    model.finalize(state);
    std::cout << "NL final time: " << state.time_s / 3600.0 << " h\n\n";

    // ------------------------------------------------------------------ //
    // 2. Tangent-linear forecast                                          //
    // ------------------------------------------------------------------ //
    std::cout << "=== TL forecast ===\n";
    Increment dx = make_increment();
    const double dx_norm0 = dx.T.norm().item<double>();
    lmodel.forecastTL(dx, params, n_steps);
    const double dx_norm1 = dx.T.norm().item<double>();
    std::cout << "TL final time: " << dx.time_s / 3600.0 << " h"
              << "  ||dT|| " << dx_norm0 << " -> " << dx_norm1 << "\n\n";

    // ------------------------------------------------------------------ //
    // 3. Adjoint forecast (backward through time)                        //
    // ------------------------------------------------------------------ //
    std::cout << "=== AD forecast ===\n";
    Increment gx = make_increment();
    gx.time_s = n_steps * params.dt.item<double>();  // start at tf
    ModelAuxIncrement daux;
    const double gx_norm0 = gx.T.norm().item<double>();
    lmodel.forecastAD(gx, params, n_steps, daux);
    const double gx_norm1 = gx.T.norm().item<double>();
    std::cout << "AD final time: " << gx.time_s / 3600.0 << " h"
              << "  ||gT|| " << gx_norm0 << " -> " << gx_norm1 << "\n";

    return 0;
}
