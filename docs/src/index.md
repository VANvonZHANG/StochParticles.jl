# StochParticles.jl

```@setup quickstart
using StochParticles
using StaticArrays
using OrdinaryDiffEq
using Random: Xoshiro
```

A SciML-native Julia framework for particle-resolved Monte Carlo simulation of aerosol and colloidal population dynamics.

## Overview

StochParticles.jl models particle populations as Piecewise Deterministic Markov Processes (PDMPs), seamlessly combining continuous ODE dynamics (condensational growth) with discrete stochastic events (coagulation, emission, dilution) through the [SciML](https://sciml.ai/) ecosystem.

### Architecture

```
┌─────────────────────────────────────────────────────┐
│  User API: ParticleProblem, solve, diagnostics      │
├─────────────────────────────────────────────────────┤
│  Physics Processes (pluggable traits)               │
│  Condensation · Coagulation · Emission · Dilution    │
├─────────────────────────────────────────────────────┤
│  Core: ParticleSystem, CNMC, JumpProblem assembly   │
└─────────────────────────────────────────────────────┘
```

### Features

- **Compile-time specialization** — species count `A` is a type parameter; all inner loops are fully type-stable
- **Trait-based process system** — each physics process declares whether it provides ODE drift and/or jumps
- **CNMC particle management** — Constant Number Monte Carlo with mass-conserving merge, clone, and volume rescale
- **SciML integration** — produces standard `JumpProblem` objects solvable with `Tsit5()`, `SSC1()`, or any SciML algorithm
- **QSSA pre-equilibration** — Köhler equilibrium initialization for non-activated particles prevents unphysical negative water masses during condensation solves

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/VANvonZHANG/StochParticles.jl")
```

## Quick Start

Use a variable rate when condensation changes the Brownian kernel between events.
Each collision removes one particle and leaves the volume unchanged.

```@example quickstart
cond = CondensationProcess((μ, g, t) -> 0.01 .* μ)
kernel = BrownianKernel(293.15, 101325.0, SVector(1800.0))
coag = NonCNMCCoagulationProcess(kernel, VariableRateDirect())

particles = fill(SVector(1.0e-18), 50)
gas_fn = t -> SVector(0.0)

prob = ParticleProblem(particles, 1.0e-12, gas_fn, (cond, coag);
    tspan = (0.0, 10.0), rng = Xoshiro(42))
sol = solve(prob, QNDF(); abstol = 1e-26, reltol = 1e-7, dtmax = 0.5)
sol.prob.p.n_active
```

See [`VariableRateDirect`](@ref) for the supported process combinations.

## Unit Convention

All quantities use SI units: masses in **kg**, volumes in **m³**, temperatures in **K**, viscosities in **Pa·s**, densities in **kg/m³**.

## Contents

- [Tutorial](tutorial.md) — step-by-step walkthrough of setting up a simulation
- [API Reference](api/core.md) — complete documentation of all exported types and functions
