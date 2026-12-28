# Figure 7. Continuous condensation and coagulation

This example compares condensation alone with condensation coupled to stochastic
coagulation at a fixed supersaturation of 0.5%. Both cases start from the same
1,000 sulfate particles. The two dry modes have geometric mean diameters of
20 and 200 nm and number concentrations of 680 and 170 cm⁻³. The chamber
volume is fixed at 1,000 / (8.5 × 10⁸) m³. The run lasts 600 s.

## Reproduce the comparison

Run these commands from the repository root. The reference calculation used
Julia 1.10.10, JumpProcesses 9.29.0, OrdinaryDiffEq 6.111.0 and HDF5 0.17.3.
The callback configuration below depends on the JumpProcesses version.
The analysis requires Python 3.10+ with h5py, NumPy and Matplotlib.

```sh
julia --project=examples -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
src=examples/fig7_vrj
mkdir -p examples/data
out=$(mktemp -d examples/data/fig7_XXXXXXXX)
julia --project=examples -t auto "$src/framework.jl" "$out"
julia --project=examples -t auto "$src/pack_framework.jl" "$out"
python3 "$src/validate.py" "$out"
python3 "$src/plot.py" "$out"
```

The first command in the simulation stage runs a small consistency check,
then saves one Julia serialization file per replicate. Limit the thread count
if memory is constrained. Only load files from your own run. Use the same Julia
environment for simulation and packing. The packer solves the deterministic
control once and writes both cases to `activation_coagulation_comparison.h5`.
Each new batch needs a fresh output directory. To repeat just the analysis,
copy the HDF5 file into a new directory and run the last two commands there.

For a shorter check, run
`julia --project=examples test/test_activation_comparison_example_config.jl`.
This includes a 20-particle run and a check of the saved event times and counts.

## Numerical setup

[framework.jl](framework.jl) builds a separate `ParticleProblem` for each
replicate with `H2OCondensationProcess` and
`NonCNMCCoagulationProcess(kernel, VariableRateDirect())`.
The initialization seed is 2026072200. Each replicate has its own Xoshiro
stream, seeded with 2026072201 through 2026072220, for event times and pairs.
The parent [activation example](../simulate_activation_coagulation_comparison.jl)
supplies the initial population and diagnostics. Its standalone split solver
is separate from this simulation.

QNDF advances the particle masses with absolute tolerance 10⁻²⁶ kg,
relative tolerance 10⁻⁶ and maximum step 10 s. The native `VR_Direct` callback
integrates the total collision intensity along this solution. Since the
integrated intensity is nondecreasing, the example checks threshold crossings
at step endpoints and uses the callback's root finder within a crossing step.
The initial check compares the native and endpoint settings on a small system.
Transport properties are recalculated at each quadrature node and event.
At an event, `sample_upper_pair` uses the current pre-event kernel weights
and one uniform draw to select an unordered pair.

Snapshots are sampled every second. If a jump coincides with a sample, the
sample is the left limit. The separate `event_times` dataset records all
coagulations. [validate.py](validate.py) checks the event history, initial
samples, spectra, mass and rate identities and writes `times.csv`,
`counts.csv` and `statistics.csv`.

[plot.py](plot.py) produces `activation_coagulation_comparison.png`. Particles
are grouped by current dry diameter at 60 nm. Activation requires a wet radius
of at least 1 µm. Rate contributions are normalized within each pair class
and replicate, then averaged over replicates with positive class rate.
Panels c–e fade where fewer than 10 runs contribute.
