# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.16.0] - 2026-12-28

### Fixed
- Corrected Brownian transport and Ayala settling velocities. `make_kernel`
  now counts differential settling once, as part of the complete Ayala kernel.
  The kernel rejects nonfinite Ayala rates (#55, #60).

### Added
- `examples/fig7_vrj/` reproduces the 1,000-particle, 600 s comparison of
  condensation alone and condensation with coagulation over 20 seeds (#60).
- Scripts compare parcel simulations with pyrcel using the same initial
  populations and harmonized physical constants (#51).

### Changed
- The single-component, mixing-state and continuous activation examples
  use the same weighted pair sampler. Seeded trajectories can differ from
  those produced by earlier examples (#58–60).
- The single-component analysis integrates the signed turbulence contribution
  on each replicate's time grid. Mixing-state plots retain pure components at
  both composition boundaries and normalize each replicate by its volume
  (#58–59). Updated drivers protect existing HDF5 archives (#58–60).

### Breaking changes and compatibility
- The composite kernel layout changed from nested gravity and turbulence
  terms to Brownian plus complete Ayala. Recompute results that depend on
  the old kernel, even when using the same random seed.
- Regenerate older archives that lack the new `rate_*` fields before plotting
  kernel contributions. The single-component analysis requires NumPy 2.0+.

## [0.15.0] - 2026-12-28

### Added
- `NonCNMCCoagulationProcess(kernel, VariableRateDirect())` couples continuous
  growth to coagulation at fixed volume. SciML integrates the total collision
  rate along the ODE solution and samples a pair at the event time.
  `ParticleProblem` now accepts `rng` and `jac_prototype` (#57).
- `sample_upper_pair` selects an unordered pair from upper-triangular
  collision weights with one uniform draw (#56).

### Breaking changes and compatibility
- Requires JumpProcesses 9.16.1 or later in the 9.x series. Use
  `VariableRateDirect` through `ParticleProblem` with continuous drifts,
  one jump channel and a forward interval starting at zero. This strategy
  cannot be used with `solve_split`.
- This version retains the v0.14.0 Brownian and Ayala formulas. The
  standard composite kernel can count differential settling twice.
  Use v0.16.0 for corrected collision rates and the manuscript examples.

## [0.14.1] - 2026-12-28

### Fixed
- `LocalMajorant` now refreshes the collision bound at the merged particle's
  actual position when removing its partner moves it out of the last active
  slot. Regression tests cover both orders of the colliding pair (#54).
- The split activation example uses QNDF with mass-scale tolerances to avoid
  negative volumes during stiff water uptake.
- The condensation regression uses mass-scale tolerances. The parcel competition
  check uses the same particles in the separate and combined runs.

## [0.14.0] - 2026-10-14

### Added
- `SP_TEST_TIER` test-suite knob: `fast` (default — unit/AD/io/diagnostics)
  or `full` (adds the real-simulation SLOW tier). CI now runs fast on every
  push and full on PRs + nightly.

### Changed
- Test-suite closed loops route through QNDF + sparse Jacobian prototype
  (the driver `M3_SOLVER=qndf` pattern): kinetic-flux hot block 30+ min →
  42 s, fast tier 109 s.

### Removed
- `activation_gate` from `H2OCondensationFlux` / `H2OCondensationProcess`:
  the gate-free kinetic flux is the only physics (every particle relaxes
  toward its Köhler equilibrium via the Mason flux, pyrcel-equivalent
  class). The `:sc_threshold`/`:branch_aware` arms were the M3
  adjudication's cheap surrogates for ki (3-5% at 1/20 cost); QNDF
  economics (70.5 s/replica vs >=4.3 h explicit, PR #45) retired the
  rationale. `critical_point`/`critical_supersaturation` stay
  (diagnostics-only); `pre_equilibrate!` unchanged. **Breaking** — the
  5-argument positional form is gone.
- `reequilibrate_haze!` and the `solve_split(...; reequil=)` split-step
  hook (was the `sc_re` crutch compensating the gate's haze freeze; a
  near-no-op under the kinetic flux, same-seed A/B revalidated in the PR).
- Driver env knobs `M3_GATE_MODE` / `M3_REEQUIL`; campaign output is
  always `gcvi_closure_parcel_ki*.h5`. Retired sc/ba/sc_re campaign
  shards purged from `examples/data/` (archived outside the repo).
- Tracked `__pycache__/` bytecode from `examples/` (now ignored).

## [0.13.0] - 2026-10-14

Physics-correct H2O condensation. The thermal-resistance fix removes a
spurious `p_sat/p_atm` factor that made the condensation sink 2.5-2.8×
too strong at cloud temperatures — the root cause of the S_max 2× low
bias vs pyrcel found in M4 leg 1 — and the Ghan (2011) split
transition-regime assembly gives the vapor and heat branches independent
kinetic corrections (`a_c`/`a_T`), the M4 sensitivity axis. Breaking:
the H2O flux environment is now `SVector{3}(T, p_v, p_air)`. Validated
against constant-harmonized pyrcel on the C-prime campaign scenario:
q_liq agrees to 0.01%, the S_max residual is 15% (structural layer),
N_act ranges overlap. Campaign driver gains M3_SOLVER/M3_SAVEAT knobs
(real-spectrum economics: QNDF-sparse 70.5 s/replicate vs >4 h explicit).

### Added

- `examples/bench_real_probe.jl`: solver timing probe on the campaign
  population (seed-identical to the shards) — wall-clock profile per
  saveat plus a Tsit5/QNDF/Rodas5P sparse comparison. The instrument
  behind the M3_SOLVER economics numbers.
- `M3_SOLVER` env knob in the GCVI closure example driver
  (`tsit5`|`qndf`|`rodas5`, default `tsit5` — unchanged): the implicit
  options wire the sparse AD Jacobian prototype into the closed-loop
  solve. On the real campaign spectrum (n = 1000, C-prime, 600-s window)
  the kinetic arm measures 70.5 s/replicate under QNDF-sparse vs >4 h
  under explicit Tsit5: the ~20 nm haze tail (relaxation ~40 µs) is
  stability-bound for explicit steppers.
- `M3_SAVEAT` env knob in the GCVI closure example driver: trajectory
  sampling stride (default 60 s, unchanged). 10 s matches pyrcel's
  `output_dt` and resolves the ~15 s supersaturation peak that the legacy
  60-s grid recorded post-peak only.
- `modified_diffusion_coefficient(thermo, T, p_sat, R, p_air; accom_c, accom_T)`:
  the full Ghan (2011) split transition-regime assembly — the vapor branch
  carries its own kinetic correction (condensation coefficient `a_c`,
  `ℓ_v = D_v·√(2πM_w/(R_uT))`) and the heat branch its own (thermal
  accommodation `a_T`, `ℓ_t = (k_a/(ρ_a·c_p))·√(2πM_a/(R_uT))` with
  `ρ_a = p_air/(R_d·T)`). The H2O flux now uses this form. The legacy
  single-factor form (continuum D′ × one vapor-side Fuchs) agreed to ≲3%
  at `a_c = a_T = 1` (`ℓ_v ≈ 0.17 µm` vs `ℓ_t ≈ 0.19 µm` at 285 K) but
  could not express `a_c ≠ 1` — one vapor-side factor wrongly scaled the
  thermal branch too. `H2OCondensationProcess`/`H2OCondensationFlux` gain
  `accom_c`/`accom_T` kwargs (default 1.0): the `a_c` sensitivity axis
  for M4 identifiability scans (literature: `a_c` ∈ [0.002, 0.06] moves
  predicted CDNC by ±30%).

### Changed

- **Breaking**: the H2O flux environment is now `SVector{3}(T, p_v, p_air)`
  — the third slot (total air pressure) feeds the heat-branch correction's
  air density. `parcel_env` and `ParcelCoupled` return the parcel pressure
  directly; `PrescribedProfile(times, T, S, p_air = 101325.0)` gains a
  constant-pressure fourth argument (existing 3-argument call sites are
  unchanged). `rhs_jac_prototype` already marked particle×tail-pressure
  structural entries, so sparse-coloring Jacobians pick up the new p_air
  coupling with no pattern change. Flux gradient tests gain the
  ∂flux/∂p_air channel (structurally nonzero, small — it enters only
  through ℓ_t).

### Fixed

- `modified_diffusion_coefficient` carried a spurious `p_sat/p_atm` factor
  (p_atm hardwired to 101325 Pa) in its thermal-resistance term, shrinking
  the thermal resistance ~40× and making the condensation sink 2.5-2.8×
  too strong at cloud temperatures. Replaced with the first-principles
  Mason/Ghan assembly: `1/D′ = 1/D_v + (L_v/k_a)·(dρ_sat/dT)` with the
  exact Clausius-Clapeyron differential
  `dρ_sat/dT = (ρ_sat/T)·(L_v·M_w/(R_u·T) − 1)` and `R_u = R_v·M_w` —
  term-by-term equivalent to the Ghan (2011) Eq. A1 growth coefficient
  (1/D_v ↔ G_a, thermal term ↔ G_b) and to pyrcel's assembly; no new
  constants, Buck `e_s` and the T-dependent `L_v` are kept (pyrcel's
  L_v = 2.25e6 J/kg stays rejected, 9% low). This was the root cause of
  the S_max 2× low bias vs pyrcel found in M4 leg 1 (ours 0.059-0.060%
  vs pyrcel 0.116-0.126%); the remaining ~16% constant-level D′ gap
  traces to pyrcel's own L_v/ka formulas. Tests: three-anchor unit test
  (independent first-principles algebra at 4 temperatures, regression
  band `0.15·D_v < D′ < 0.5·D_v` at 293.15 K against the old
  `≈0.94·D_v`, pyrcel cross-check 9.13e-6 m²/s at 285 K). All M3-era
  campaign data, three-trigger adjudication, and twin 2×2 results
  predate this fix and must be re-run.

## [0.12.0] - 2026-10-12

M4 ki-enabler: AD-transparent parcel RHS — implicit solvers (Rodas5/QNDF)
unlocked for the `:kinetic` arm, which runs a full n=1000/600-s campaign
window in ~1 minute (was 20 h+/OOM at M3). Breaking for custom drift
processes: the legacy `apply_drift(proc, μ, sys, t)` form is removed
(see Changed).

### Added

- Implicit-solver support for the parcel-coupled RHS: the RHS is now
  AD-transparent end to end — `parcel_drift` takes the tail scalars
  directly and the `Ref{ParcelState}` box is out of the evaluation path —
  so `Rodas5`/`QNDF` with ForwardDiff Jacobians reproduce `Tsit5` to
  ~1e-9 on the `:kinetic` scenario. `solve_split` gains a
  `jac_prototype` kwarg; `rhs_jac_prototype(n_sim, A)` returns the
  block-diagonal + arrowhead sparsity pattern (sparse-coloring Jacobian:
  ~(A+3) RHS evaluations per update instead of dense N). Benchmark:
  `examples/bench_ki_implicit.jl` — at n=1000/120 s kinetic: Tsit5
  137.9 s, Rodas5-dense 919.9 s (dense-Jacobian blow-up, as predicted),
  Rodas5-sparse 109.8 s, QNDF-sparse 21.3 s (**6.5× vs explicit**, all
  four agreeing on S_max/Σm_w to ~1e-9). At the full 600-s campaign
  window: **QNDF-sparse 78.6 s** (Rodas5-sparse 3860 s, same S_max to 4
  digits).
- `parcel_env(T, p, qv)` — pure eltype-generic `(T, p_v)` diagnosis
  (blueprint contract ①); the RHS evaluates the environment ONCE per
  evaluation straight from the parcel tail instead of routing it through
  the `Ref{ParcelState}` box via `ParcelCoupled` (also removes ~1000
  redundant `gas_phase` calls per evaluation in open-loop runs).
- AD-vs-finite-difference tests for the flux functor, thermo helpers and
  the full parcel-coupled Jacobian (`test/ad_flux_test.jl`,
  `test/ad_rhs_test.jl`; `ForwardDiff` added to the test deps).

### Changed

- RHS-path signatures loosened from `::Float64` to `::Real` /
  `SVector{A,<:Real}` / `Vector{<:Real}` (`get_particle`/`set_particle!`,
  the H2O condensation flux functor and all thermodynamic helpers,
  `apply_drift` methods, `parcel_drift`). Values are unchanged for
  `Float64` callers (per-type specialization); automatic differentiation
  can now penetrate the flux layer.
- `apply_drift` interface: processes implement the direct
  `(proc, μ, g, t)` form with a precomputed environment. The legacy
  `(proc, μ, sys, t)` form is REMOVED — kept as a wrapper it is
  dispatch-ambiguous against per-process g-form methods (Aqua), and under
  AD every internal env evaluation is a derivative-truncation risk.
  Callers holding a `sys` evaluate `g = sys.gas_phase(t)` themselves.
  `ParcelCoupled` remains as a public open-loop env source.
## [0.11.0] - 2026-10-10

Milestone release (M3 of the GCVI closure blueprint): closed-loop air-parcel
coupling. No breaking API changes for existing open-loop users.

### Added

- Closed-loop parcel coupling: `ParcelProcess` (block-level drift appending
  the 3-slot state-vector tail `[T, p, qv]`, Σ dm_w accumulation at
  `h2o_idx`, live-state sync before the particle loop) and `ParcelCoupled`
  environment source sharing the live parcel state via `Ref{ParcelState}`
  (blueprint contract ① invariant `p_v = p_sat(T)·(1+S)` preserved).
- `parcel_supersaturation` — diagnosed S = qv·p/(ε·p_sat(T)) − 1.
- `critical_point` returning `(Sc, D_crit)` — single shared Köhler peak
  search (`critical_supersaturation` is now a thin wrapper, values unchanged).
- `activation_gate` keyword on `H2OCondensationProcess`/`H2OCondensationFlux`:
  `:sc_threshold` (default, previous behavior — branch-blind gate that
  freezes activated edge droplets when closed-loop S falls back below Sc) or
  `:branch_aware` (past-peak droplets follow their branch equilibrium instead
  of freezing; haze branch unchanged; flux continuous across D_crit).
- `reequilibrate_haze!` — water-conserving split-step haze re-equilibration
  helper; `solve_split` gains a `reequil` callback hook (default `nothing`).

### Fixed

- **H2O condensation flux was 55.5x too weak since inception**: the Mason
  flux `dm/dt = 4πR·D′·Δp/(R_v·T)` was additionally multiplied by `M_w`,
  but `Δp/(R_v·T)` with per-kg `R_v` is already a mass density. Masked in
  all prescribed-S (open-loop) usage; exposed by the M3 closed-loop
  comparison against pyrcel (S_max biased ~3.5x high). Verified by direct
  unit test against the analytic Mason flux (ratio was exactly `M_w`).
- Non-physical solver trial states no longer throw in the RHS: negative
  particle masses, sub-nanometer dry cores (Dirichlet-corner ghosts, whose
  Kelvin term overflows), and negative trial parcel temperatures/p_v all
  return zero drift so the adaptive solver rejects the step; evaporation
  overshoots are clamped at accepted sub-step boundaries.

- Missing **transition-regime (Fuchs) correction** added: the continuum
  mass-transfer rate is now reduced per particle by the lambda-form factor
  `fuchs_transition_factor` (pyrcel-aligned, mass accommodation α=1.0).
  At haze radii (30–200 nm) the uptake rate is cut by ~0.15–0.55x —
  previously the uncorrected continuum flux overstated the haze vapor sink.

### Changed

- Driver default `reequilibrate_haze` flipped to `true` (config:
  `:sc_threshold` gate + per-split-step haze re-equilibration) by the M3
  three-trigger adjudication: trigger 3 (chatter — 78-158 monotonicity
  violations per replicate on the bare gate under corrected flux) fired;
  the re-equilibrated arm validated against the fully-kinetic mode within
  3-5% (S_max) / 1.4% (N_act) at 1/20 the cost. `M3_REEQUIL=0` restores
  the bare gate.
- `ParcelState` now carries 3 fields `(T, p, qv)`; supersaturation is
  diagnosed, never prognostic. `parcel_drift` signature changed:
  `(parcel, total_cond_rate, w, m_air; thermo, g)` returning
  `SVector{3}(dT, dp, dqv)`, with air density diagnosed as `p/(R_d·T)`
  (was a fixed constant argument) and `L_v` taken from `ThermodynamicsParams`.
- `set_parcel!` (dead code) replaced by `set_parcel_state!` /
  `set_parcel_drift!`.

## [0.10.0] - 2026-09-30

Milestone release (M2 of the GCVI closure blueprint). No breaking API
changes — the minor bump marks the milestone.

### Added

- Synthetic-population initialization subsystem
  (`src/utils/synthetic_population.jl`): `TabulatedSpectrum` (tabulated
  dN/dlogD with exact inverse-CDF sampling), `lognormal_table` (analytic
  CDF-difference discretization), `SizeResolvedComposition`
  (size-resolved mean dry composition with anchor interpolation),
  `constant_fbar`, `SyntheticPopulationSpec`, `synthesize_population`
  (spectrum sampling + Dirichlet(ν·f̄(D)) composition + haze
  pre-equilibration), `nu_for_chi` (Monte-Carlo ν(χ) calibration on the
  exact generation path, cached), and `reachable_chi_max` (χ∞
  reachability bound for size-resolved f̄).
- `Distributions` dependency (Dirichlet sampling).
- Twin experiment v1 in `examples/`: calibrated χ grid
  {0.10, 0.25, 0.40, 0.60, 0.75} with off-grid truth χ = 0.50,
  per-replicate population resampling, σ_χ monitoring, KLD empty-spectrum
  guard, per-replicate pooled J with error bars, and the twin-v1 gate with
  J(χ_true) noise floor.

### Changed

- `cost_curve` now averages J over replicates *after* evaluating J (J is
  nonlinear; the previous mean-of-inputs pooling biased the cost) and
  reports mean ± std per case.

### Fixed

- M2 driver χ gate is now case-level (mean realized χ within tolerance): realized-χ sd ≈ 0.011 at n_sim = 1000 in the sparse-mixing regime, so single-replicate excursions are the resampling noise the twin experiment quantifies, not synthesis errors.
- Twin-v1 gate metric repair: pooled observation (`synthetic-obs-v2` schema, truth-case replicate mean — matching real instruments' sampling-window averaging), half-count KLD floor (one-particle equivalent instead of 1e-12), and J_size on a coarsened 31-bin closure grid; J(χ_true) noise floor σ_J 0.30 → 0.0049 — twin gate now PASS with U-shaped J and argmin inside the truth bracket.
- Pooled-observation Python path cross-checked against the exported `synthetic-obs-v2` file; closure-grid stride unified in a shared `CLOSURE_STRIDE` constant across Julia and Python.

## [0.9.1] - 2026-09-29

### Fixed

- Activation-comparison example unified to sulfate κ = 0.61 (Petters & Kreidenweis, 2007) across config, tests, and setup notes (#23).

### Changed

- CHANGELOG now carries Keep-a-Changelog version links for 0.7.0–0.9.1 (they stopped at 0.6.0); TagBot release-notes prepend step made idempotent.

## [0.9.0] - 2026-09-27
### Added

#### Virtual-GCVI closure toolkit (M0+M1 of the GCVI closure blueprint)
- `mixing_state_index(...; species)` — dry-composition χ over a species mask (water/tracers excluded); water-addition invariance under test.
- `PrescribedProfile` — open-loop environment source (linear S(t)/T(t) interpolation, flat extrapolation); `p_v` derived via `saturation_vapor_pressure` single-source invariant.
- `GCVIResponse` / `transmission` / `classify_cr_ci` — virtual GCVI ideal-classifier semantics (logistic response on endpoint wet diameter, Bernoulli CR/CI assignment).
- `virtual_smps` / `virtual_acsm` — CR/CI subpopulation aggregation to instrument dimensions, reusing `dNdlogD_from_diameters` (promoted from examples to `src/utils/binning.jl`).
- `examples/simulate_gcvi_closure.jl` — M0 walking-skeleton driver: ν scan × replicates under open-loop S(t) ramp, endpoint virtual instrument, twin-observation export (`synthetic-obs-v1` schema).
- `examples/analysis/gcvi_closure.py` + `plot_gcvi_closure.py` — KLD/MSE cost curve J(χ) and twin-recovery figure.

### Changed

- `mixing_state_index` default path (no `species` keyword): particles with zero total mass are now skipped (zero mass weight, no entropy contribution) instead of contributing uniform-fraction entropy; single-species systems still return 1.0.
- `solve_split` now forwards optional `abstol`/`reltol` to the inner ODE solve (defaults unchanged); the activation driver passes mass-scaled tolerances because the OrdinaryDiffEq default `abstol` is ~9 orders above particle masses.

## [0.8.0] - 2026-08-25
### Added

#### Activation-coagulation example redesign (`examples/`)
- Two lognormal modes allocated by number concentration (Aitken 20 nm x 800 / accumulation 200 nm x 200 at n_sim = 1000, V = 1000/1.05e12 m^3) with supersaturation S = 0.005 chosen from the measured Köhler activation window of the realized population.
- Coagulation runs `NonCNMCCoagulationProcess` + `LocalMajorant` through `solve_split` (dt_split = 10 s); per-mode number/activation records and 9-series Brownian/gravitational/turbulent kernel attribution per pair class (A-A, D-D, A-D).
- The configured concentrations drive a coalescence-sweep cascade (droplet number collapses, merged droplets grow to ~39 um and sweep the interstitial mode); full 20-replicate run ~2 h.
- Composite figure redesigned to 8 panels (per-mode N/N0, mean wet diameter, attribution triptych, size-resolved activation, dual KDE heatmaps); all three example figures unified to the Nature 89/183-mm geometry standard with PNG-only export.

#### Mixing-state impact metrics (`examples/`)
- `ccn_error_series` in `examples/analysis/mixing_state_analysis.py`: ε-type CCN mixing-state metric (Riemer et al. 2019) — relative error in CCN number under a fully-internal-mixture assumption, using a vectorized numpy port of the exact κ-Köhler `critical_supersaturation` maximization.
- `optical_error_series` in `examples/analysis/mixing_state_analysis.py`: relative error in bulk absorption/scattering at 550 nm under the same assumption, computed with PyMieScatt core-shell Mie (BC core / sulfate shell; new analysis dependency).
- Mixing-state figure: mass-conservation and composition-PDF panels replaced by ε_CCN (S = 0.1/0.3/1.0%) and ε_optical (ε_abs, ε_sca) panels.

## [0.7.0] - 2026-08-25
### Added

- `LocalMajorant` sampling with exact per-particle bounds, `step_coagulation!`
  frozen-state SSA advancer, and `solve_split` Lie-Trotter operator-splitting
  driver — makes n_sim=1000 coagulation tractable (O(N^2) bound rebuild once
  per split sub-step instead of once per virtual event).

## [0.6.0] - 2026-08-18

### Added

#### Non-CNMC coagulation
- `NonCNMCCoagulationProcess` — stochastic coagulation process without constant-number Monte Carlo resampling: accepted events merge two particles and decrement `n_active`, leaving the computational volume unchanged.
- `make_non_cnmc_coagulation_jump(kernel, sampling)` — `ConstantRateJump` for the non-CNMC path, using a majorant rate with acceptance-rejection thinning.
- Process wiring in `ParticleSystem` assembly and moment diagnostics for the variable-`n_active` regime.
- Tests for the non-CNMC coagulation path and mixing-state example configuration.

#### Example suite overhaul (`examples/`)
- `simulation_io.jl` — HDF5-based simulation record export (schema `examples-v1`), data/figure directory helpers, and replicate control via `STOCHPARTICLES_EXAMPLE_REPLICATES`.
- New simulation scripts: `simulate_single_component_coagulation.jl`, `simulate_activation_coagulation_comparison.jl`, `simulate_mixing_state_coagulation.jl`; coagulation runs via direct SSA (`direct_ssa_non_cnmc`) with dense-then-regular save schedules and configurable particle counts.
- Python analysis package `examples/analysis/` — HDF5 reader, per-study analysis modules (coagulation, activation, mixing state), KDE smoothing, shared figure style — plus top-level plot scripts producing high-DPI PNG figures, including KDE heatmaps with an aerosol-regime zoom panel.

### Changed

- `number_concentration` and zeroth-moment diagnostics now use `n_active` instead of `n_sim`: identical for CNMC processes, correct number decay under non-CNMC coagulation.
- Example HDF5 exports store time-major datasets with a compatibility group for downstream readers.

### Fixed

- Example exports now include the final simulation record (deduplicated coincident timestamps).
- Replicates use fixed initial particles so replicate spread reflects stochasticity only.

### Removed

- Legacy example scripts (`activation_in_updraft.jl`, `aerosol_brownian_coagulation.jl`, `cloud_droplet_turbulent_coagulation.jl`, `compare_distribution_methods.jl`, `mixing_state_coagulation.jl`, and the mixed PDMP demonstration) together with their ad-hoc Python analysis scripts, replaced by the new example suite.

## [0.5.0] - 2026-06-08

### Added

#### Smooth distribution plotting
- `kde_log_diameter(diams; npoints=200)` — kernel density estimation for smooth dN/dlogD curves over log-spaced diameter grids.
- `smooth_histogram_diameter(diams; nbins=100, npoints=200)` — oversampled-bin histogram with linear interpolation for smooth distribution curves.
- Two new `compute_size_distribution` methods: `:kde` and `:histogram_smooth`, adding smooth alternatives to the existing `:histogram` method.
- Method parameter forwarding through `plot_simulation_summary` for seamless smooth-plot integration.

#### Dependencies
- KernelDensity.jl — KDE-based smooth distribution estimation.
- Interpolations.jl — linear interpolation for smooth histogram curves.
- StatsBase.jl — `fit(Histogram, ...)` replacing hand-written binning logic.

#### Examples
- `compare_distribution_methods.jl` — side-by-side comparison of `:histogram`, `:kde`, and `:histogram_smooth` distribution methods.

#### Documentation
- New `docs/src/api/diagnostics.md` — reference for all diagnostics functions.
- New `docs/src/api/plotting.md` — reference for all plotting functions.

### Changed

- `bin_size_distribution` refactored to use `StatsBase.fit(Histogram, ...)` internally.
- All source files reformatted with JuliaFormatter (SciML style, indent=4, margin=92).
- Examples updated to use KDE for smooth distribution plots by default.

### Fixed

- Threshold-based spread check for KDE bandwidth to avoid oversmoothing with concentrated distributions.
- Linear interpolation in `smooth_histogram` for sparse data stability.

## [0.4.0] - 2026-05-31

### Added

#### Preset Species Library
- `Species` struct — `@kwdef` struct holding `name`, `density`, `kappa`, `molar_mass` for any aerosol species. Supports both positional and keyword constructors.
- Preset species constants with literature values:
  - `AS` — Ammonium sulfate (NH₄)₂SO₄, κ = 0.61
  - `AN` — Ammonium nitrate NH₄NO₃, κ = 0.67
  - `BC` — Black carbon (elemental carbon), κ = 0.0
  - `OA` — Organic aerosol (bulk surrogate), κ = 0.1
  - `H2O` — Water
- `species_vectors(species::Species...)` — vararg combiner returning a `NamedTuple` with fully type-stable `SVector{A}` parameter vectors (`densities`, `kappas`, `molar_masses`, `names`) plus auto-detected `h2o_idx`.
- Custom species support: users can define `Species(:CUSTOM, ...)` and mix with presets.

#### Testing
- 44 new tests for preset species: struct construction, preset values, combiner correctness, `h2o_idx` positioning, type stability (`@inferred`), error handling, and custom species mixing.

## [0.3.0] - 2026-05-28

### Added

#### QSSA (Quasi-Steady State Approximation) for H2O condensation
- `equilibrium_water_mass(m_dry, thermo, densities, T, p_v)` — binary search for Köhler equilibrium water mass.
- `pre_equilibrate!(particles, thermo, densities, T, p_v; h2o_idx)` — in-place initialization of non-activated particles to Köhler equilibrium before ODE solve.
- `H2OCondensationFlux` now applies QSSA flux freezing: non-activated particles receive zero condensation flux during integration, preventing unphysical negative water masses.

#### Thermodynamics API documentation
- New `docs/src/api/thermodynamics.md` reference page documenting all exported thermodynamics functions: `ThermodynamicsParams`, `saturation_vapor_pressure`, `equilibrium_vapor_pressure`, `modified_diffusion_coefficient`, `water_activity`, `particle_wet_radius`, `critical_supersaturation`, `equilibrium_water_mass`.

#### Documentation updates
- `api/processes.md` now documents `pre_equilibrate!` and `H2OCondensationProcess`.
- `index.md` features list includes QSSA pre-equilibration.
- `tutorial.md` includes a complete QSSA condensation simulation walkthrough.

#### Testing
- Integration test verifying no-negative-mass invariant for 200 particles over 60-second QSSA condensation simulation.
- Unit tests for `equilibrium_water_mass` (equilibrium verification, size ordering).
- Unit tests for `pre_equilibrate!` (in-place modification, activated vs. non-activated behavior).
- Unit tests for QSSA flux freezing (zero flux at equilibrium, positive flux for activated particles).

### Fixed
- `[m/s]` docstring brackets in `condensation.jl` were incorrectly parsed as Markdown links by Documenter.
- `H2OCondensationFlux` and `pre_equilibrate!` loop bounds: changed `1:(A - 1)` to `1:A` to correctly handle `h2o_idx != A` cases.
- JuliaFormatter v2.5.0 formatting applied to all files (parentheses around range endpoints).

## [0.2.0] - 2026-05-16

### Added

#### HDF5/JLD2 I/O subsystem
- `save_checkpoint` / `load_checkpoint` — HDF5 checkpoint with schema v1.0.0.
- `save_checkpoint_jld2` / `load_checkpoint_jld2` — JLD2 fallback for Julia-native workflows.
- `init_diagnostics_file` / `save_diagnostics` — chunked HDF5 append for time-series data.
- `export_diagnostics_to_csv` — convert HDF5 diagnostics to CSV.
- `restore_rng` / `list_checkpoints` — RNG restoration and checkpoint enumeration.
- Diagnostics datasets: `time`, `number_concentration`, `mass_concentration`, `species_mass_concentration`, `mean_diameter`, `volume`, `size_distribution`.
- HDF5 output for mixing state diagnostics (`species_fractions`, `mixing_state_index`, `particle_entropy`).
- Dependencies: `HDF5.jl` and `JLD2.jl`.

#### Multi-species mixing state
- `species_fractions(u, Val(A), sys)` — per-particle species mass fraction matrix.
- `mixing_state_index(u, Val(A), sys)` — diversity-based mixing state index (0 = fully internal, 1 = fully external).
- `particle_entropy(u, Val(A), sys)` — Shannon entropy of particle composition distribution.
- Multi-species density support in `particle_diameters` and `diameters_from_masses`.
- Multi-species initial conditions in `lognormal_masses` via `fractions` keyword.
- `SpeciesDependentCondensation` — per-species condensation growth rates with linear mixing parameterization.
- External-to-internal mixing state coagulation example (`mixing_state_coagulation.jl`).

#### Post-processing and examples
- Python post-processing scripts in `examples/`:
  - `analyze_aerosol_brownian_coagulation.py` — single combined figure from HDF5 diagnostics.
  - `analyze_cloud_droplet_turbulent_coagulation.py` — single combined figure from HDF5 diagnostics.
- Example outputs (`.h5`, `.png`) are now written to the `examples/` folder via `@__DIR__`.

### Fixed

- Edge cases in `mixing_state_index` for single-species and uniform-composition particles.
- Validate that `lognormal_masses` fractions sum to 1.
- HDF5 2D dataset dimension ordering for cross-language compatibility with h5py.
- Missing imports and mass conservation check in mixing state coagulation example.

## [0.1.0] - 2026-05-12

### Added

#### Core simulation framework
- `ParticleSystem` mutable struct: PDMP parameter container with compile-time species count
- `ParticleProblem` constructor: assembles SciML `JumpProblem` from particle states and physics processes
- Particle access utilities: `get_particle`, `set_particle!`, `make_u0`, `total_mass`
- `PhysicsProcess` trait system with `provides_drift` and `apply_drift`

#### Physics processes
- `CondensationProcess`: ODE drift process for condensational growth
- `CoagulationProcess`: stochastic jump process with Majorant/Null-event sampling
- `EmissionProcess`: Poisson point process for particle injection
- `DilutionProcess`: death/birth jumps for entrainment and dilution

#### Coagulation kernels
- `BrownianKernel`: full transition-regime Brownian coagulation kernel (Jacobson 2005 Eq. 15.33)
  - Computes air properties (viscosity, mean free path) from temperature and pressure
  - Cunningham slip correction for Knudsen number regime
  - Covers full particle size range from 1 nm to 100 um
- `GravitationalKernel`: Gravitational settling coagulation kernel
- `AyalaTurbulentKernel`: Turbulent coagulation kernel (Ayala et al.)
- `CompositeKernel`: combine multiple kernels multiplicatively
- `make_kernel(params, epsilon, R_lambda, densities)`: convenience constructor for composite kernel

#### CNMC (Constant Number Monte Carlo)
- Merge, clone, volume rescale, and full coagulate step
- Maintains constant particle count during stochastic coagulation

#### Diagnostics module
- `reconstruct_volumes(sol, prob)`: Reconstruct volume history using mass conservation
- `extract_concentrations(sol, prob)`: Extract number and mass concentration over time
- `particle_diameters(u, sys, rho)`: Compute sphere-equivalent diameters from particle masses
- `compute_size_distribution(sol, prob, bin_edges, rho; n_snapshots)`: Compute dN/dlogD size distribution matrix for heatmap visualization
- `check_mass_conservation(sol, prob; tolerance)`: Validate mass concentration conservation
- `number_concentration(sys)`: Zeroth moment (particles per m^3)
- `mass_concentration(u, Val(A), sys)`: First moment (kg per m^3)
- `species_mass_concentration(u, idx, Val(A), sys)`: Single-species mass concentration

#### Plotting module
- `plot_concentration_evolution(t, N_conc, M_conc; time_unit)`: Low-level concentration evolution plot
- `plot_size_distribution_heatmap(snapshot_times, bin_centers, dNdlogD_matrix; time_unit, diameter_unit)`: Low-level size distribution heatmap
- `plot_kernel_contributions(labels, values)`: Bar chart for kernel contribution comparison
- `plot_simulation_summary(sol, prob, bin_edges, rho; ...)`: High-level convenience function combining concentration evolution and size distribution heatmap

#### Utils module
- `bin_size_distribution(diams, bin_edges)`: Histogram particle diameters into bins
- `standard_aerosol_atmosphere()`: Standard atmospheric parameters for near-surface aerosol simulations
- `standard_cloud_atmosphere()`: Standard atmospheric parameters for cumulus cloud simulations
- `lognormal_masses(N, d_g, sigma_g, rho)`: Generate particle masses from log-normal diameter distribution
- `diameters_from_masses(masses, rho)`: Convert mass vectors back to diameters

#### Examples
- Aerosol Brownian coagulation example with bimodal initial distribution and heatmap visualization
- Cloud droplet turbulent coagulation example with composite kernel and kernel contribution comparison

#### Testing and quality
- 98 tests across 11 test files
- Aqua.jl code quality checks (unbound type params, undefined exports, stale deps, piracy)
- Brownian kernel transition-regime precision tests

[0.1.0]: https://github.com/VANvonZHANG/StochParticles.jl/releases/tag/v0.1.0
[0.2.0]: https://github.com/VANvonZHANG/StochParticles.jl/releases/tag/v0.2.0
[0.3.0]: https://github.com/VANvonZHANG/StochParticles.jl/releases/tag/v0.3.0
[0.4.0]: https://github.com/VANvonZHANG/StochParticles.jl/releases/tag/v0.4.0
[0.5.0]: https://github.com/VANvonZHANG/StochParticles.jl/releases/tag/v0.5.0
[0.6.0]: https://github.com/VANvonZHANG/StochParticles.jl/releases/tag/v0.6.0
[0.7.0]: https://github.com/VANvonZHANG/StochParticles.jl/releases/tag/v0.7.0
[0.8.0]: https://github.com/VANvonZHANG/StochParticles.jl/releases/tag/v0.8.0
[0.9.0]: https://github.com/VANvonZHANG/StochParticles.jl/releases/tag/v0.9.0
[0.9.1]: https://github.com/VANvonZHANG/StochParticles.jl/releases/tag/v0.9.1
[0.10.0]: https://github.com/VANvonZHANG/StochParticles.jl/compare/v0.9.1...v0.10.0
[0.11.0]: https://github.com/VANvonZHANG/StochParticles.jl/compare/v0.10.0...v0.11.0
[0.12.0]: https://github.com/VANvonZHANG/StochParticles.jl/compare/v0.11.0...v0.12.0
[0.13.0]: https://github.com/VANvonZHANG/StochParticles.jl/compare/v0.12.0...v0.13.0
[0.14.0]: https://github.com/VANvonZHANG/StochParticles.jl/compare/v0.13.0...v0.14.0
[0.14.1]: https://github.com/VANvonZHANG/StochParticles.jl/compare/v0.14.0...v0.14.1
[0.15.0]: https://github.com/VANvonZHANG/StochParticles.jl/compare/v0.14.1...v0.15.0
[0.16.0]: https://github.com/VANvonZHANG/StochParticles.jl/compare/v0.15.0...v0.16.0
[unreleased]: https://github.com/VANvonZHANG/StochParticles.jl/compare/v0.16.0...HEAD
