# StochParticles.jl

[![CI](https://github.com/VANvonZHANG/StochParticles.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/VANvonZHANG/StochParticles.jl/actions/workflows/CI.yml)
[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://VANvonZHANG.github.io/StochParticles.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://VANvonZHANG.github.io/StochParticles.jl/dev/)
[![Codecov](https://codecov.io/gh/VANvonZHANG/StochParticles.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/VANvonZHANG/StochParticles.jl)

**StochParticles.jl** is a SciML-native Julia framework for particle-resolved Monte Carlo simulation of aerosol and colloidal population dynamics. It models particle populations as Piecewise Deterministic Markov Processes (PDMPs), combining ODE drift (condensation) with stochastic jumps (coagulation, emission, dilution) via the [SciML](https://sciml.ai/) ecosystem.

## Features

- **Trait-based process architecture** — define physics processes as composable modules that declare their contributions (ODE drift and/or jumps)
- **Compile-time specialization** — species count is a type parameter; all inner loops are fully type-stable
- **CNMC particle management** — Constant Number Monte Carlo with mass-conserving merge, clone, and volume rescale
- **Pluggable coagulation kernels** — Brownian diffusion, composable kernels, and extensible sampling strategies
- **SciML integration** — constructs SciML `JumpProblem` objects for compatible time integrators

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/VANvonZHANG/StochParticles.jl")
```

## Quick Start

> **v0.15.0 physics note.** This release retains the v0.14.0 collision kernels.
> The composite kernel returned by `make_kernel` can count differential settling
> twice. Use v0.16.0 for corrected Brownian and Ayala rates and the paper examples.

Simulate continuous condensation and Brownian coagulation in a fixed volume.
Use `VariableRateDirect()` when growth changes the collision rate between events.

```julia
using StochParticles
using StaticArrays
using OrdinaryDiffEq
using Random: Xoshiro

cond = CondensationProcess((μ, g, t) -> 0.01 .* μ)
kernel = BrownianKernel(293.15, 101325.0, SVector(1800.0))
coag = NonCNMCCoagulationProcess(kernel, VariableRateDirect())

particles = fill(SVector(1.0e-18), 50)
gas_fn = t -> SVector(0.0)

prob = ParticleProblem(particles, 1.0e-12, gas_fn, (cond, coag);
    tspan = (0.0, 10.0), rng = Xoshiro(42))
sol = solve(prob, QNDF(); abstol = 1e-26, reltol = 1e-7, dtmax = 0.5)

sys = sol.prob.p
A_val = species_val(sys)
u_final = sol.u[end]
println("Number concentration: ", number_concentration(sys), " particles/m³")
println("Mass concentration:   ", mass_concentration(u_final, A_val, sys), " kg/m³")
```

`ParticleProblem` builds one SciML `VariableRateJump`. `VR_Direct()` integrates
the sum of the active pair kernels divided by the volume along the full ODE
solution. Each event selects a pair in proportion to its kernel at that time,
adds the component masses and removes one particle. The last particle keeps growing.

Use one `NonCNMCCoagulationProcess` with any continuous drifts and start at
time zero. This strategy excludes CNMC, emission, dilution and `solve_split`.
Build a fresh problem and seeded RNG for each replicate. Check convergence
by reducing `dtmax` as well as tightening the ODE tolerances. `saveat` controls
output times only. The solver also saves the state after each jump.

At each event, `StochParticles.sample_upper_pair` uses a single uniform
draw to select an upper-triangular row and then the partner within that row.
The variable-rate process rebuilds the row sums at the event and revisits
only the selected row. Quadrature uses the instantaneous rate throughout
each interval between collisions.

## API Overview

### Core Types

| Type | Description |
|------|-------------|
| `ParticleSystem{A}` | Mutable PDMP parameter container (the `p` in `f(u, p, t)`) |
| `ParticleProblem(...)` | Constructor that assembles a SciML `JumpProblem` |

### Physics Processes

| Process | Type | Mechanism |
|---------|------|-----------|
| `CondensationProcess` | ODE drift | Condensational growth/evaporation |
| `CoagulationProcess` | Stochastic jump | Particle-particle coagulation |
| `NonCNMCCoagulationProcess` | Stochastic jump | Coagulation at fixed volume with a decreasing particle count |
| `EmissionProcess` | Stochastic jump | Particle emission/injection |
| `DilutionProcess` | Stochastic jump | Dilution (death) + entrainment (birth) |

### CNMC Operations

| Function | Description |
|----------|-------------|
| `cnmc_merge!(u, sys, i, j)` | Merge particle j into i |
| `cnmc_clone!(u, sys, slot, source)` | Clone particle into vacated slot |
| `cnmc_volume_rescale!(sys, μ)` | Rescale volume to conserve mass concentration |
| `cnmc_coagulate!(u, sys, Val(A), i, j)` | Full merge + clone + rescale step |

### Diagnostics

| Function | Returns |
|----------|---------|
| `number_concentration(sys)` | N_sim / V [particles/m³] |
| `mass_concentration(u, Val(A), sys)` | Total mass / V [kg/m³] |
| `species_mass_concentration(u, idx, Val(A), sys)` | Single-species mass / V |

## Unit Convention

All quantities use SI units: masses in **kg**, volumes in **m³**, temperatures in **K**, viscosities in **Pa·s**, densities in **kg/m³**.

## Examples

The `examples/` directory contains runnable demonstration scripts.

### Setup

```bash
julia --project=examples -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
```

### Single-Component Coagulation

Simulates single-component aerosol and cloud-droplet coagulation cases, then generates the summary figure with the Python analysis workflow.

```bash
julia --project=examples examples/simulate_single_component_coagulation.jl
python examples/plot_single_component_coagulation.py
```

Outputs: `examples/data/single_component_coagulation.h5` and `examples/fig/single_component_coagulation.png`.

## Testing

```bash
julia --project -e 'using Pkg; Pkg.test()'
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a Pull Request

## License

This project is licensed under the [MIT License](LICENSE).
