# MOM6Torch Model Class Building Blocks

## Goal

Build an OOPS-like nonlinear `Model` wrapper, but keep it thin.

```text
oops-style Model
  -> owns ModelBase implementation
  -> runs forecast loop
  -> delegates one step to local-tile MOM6Torch model
```

## Core design split

```text
Model / ModelBase / Geometry / State
  = C++ / OOPS / Atlas / MPI-facing layer

mom6torch tile kernel
  = Python / PyTorch / TorchScript local differentiable dynamics
```

## Immediate building blocks

```text
Geometry
  - describes local tile ownership
  - knows halo width
  - knows C-grid staggering
  - owns/derives local metrics and masks

State
  - holds local model fields
  - includes interior + halo storage
  - exposes valid time
  - supports pack/unpack to torch tensors

ModelAuxControl
  - holds forcing and auxiliary fields
  - same local tile/halo convention as State

ModelBase
  - abstract nonlinear model interface

Model
  - thin wrapper around ModelBase
  - owns forecast loop
```

## `ModelBase` contract

```cpp
class ModelBase {
 public:
  virtual ~ModelBase() = default;

  virtual void initialize(State &) const = 0;
  virtual void step(State &, const ModelAuxControl &) const = 0;
  virtual void finalize(State &) const = 0;

  virtual const util::Duration & timeResolution() const = 0;
  virtual void print(std::ostream &) const = 0;
};
```

## `Model` responsibility

```text
forecast(xx, aux, len, post)
  - call initialize(xx)
  - post initial state
  - loop over len using timeResolution()
  - call step(xx, aux)
  - post updated state
  - call finalize(xx)
```

## Concrete MOM6Torch model responsibility

```text
Mom6TorchModel : ModelBase
  - owns TorchScript module
  - asks State/Aux/Geometry for local tensors
  - runs one local-tile step
  - writes updated interior back into State
```

## What not to put in TorchScript

```text
MPI
halo exchange
global indexing
Atlas mesh ownership
OOPS postprocessors
restart I/O
forecast loop
```

## First implementation target

```text
1. Define local tile tensor contract.
2. Implement State/Geometry enough to expose local tensors.
3. Implement dummy ModelBase that advances a toy state.
4. Implement Model forecast loop.
5. Add tests for call order, step count, time update, and postprocessor calls.
6. Replace dummy step with TorchScript local tile call.
```

## Clean architecture target

```text
Model::forecast()
  -> Mom6TorchModel::step()
     -> exchange/update halos outside TorchScript
     -> pack local State/Aux tensors
     -> torch_module.forward(...)
     -> unpack updated interior
     -> update State time
```
