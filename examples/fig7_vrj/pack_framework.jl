include("framework.jl")
using SHA

function diagnostics(cfg, r, kernel)
    sys = ParticleSystem(Val(2), cfg.n_sim, cfg.volume, gas_fn(cfg))
    @assert r.t == collect(0.0:(cfg.saveat):cfg.tspan[2])
    @assert length(r.u) == length(r.counts) == length(r.t)
    map(r.t, r.u, r.counts) do t, u, n
        sys.n_active = n
        @assert all(x -> isfinite(x) && x >= 0, u)
        @assert count(>(0.0), u[1:2:end]) == n
        @assert all(iszero, @view u[(2n + 1):end])
        @assert n == cfg.n_sim - searchsortedfirst(r.events, t) + 1
        rates = isnothing(kernel) ? ZERO_RATES : kernel_rates_by_class(u, sys, kernel, cfg)
        merge(base_diagnostic_record(t, u, sys, Val(2), cfg.densities, cfg.bin_edges),
            record_extras(u, sys, cfg), rates)
    end
end

function save_rep!(group, idx, cfg, records, dry, labels, events, stats)
    rep = create_replicate_group(group, idx)
    a = Dict{String, Any}(
        "initial_seed" => cfg.initial_seed, "process_seed" => cfg.seed_base+idx,
        "seed" => cfg.seed_base+idx)
    for (k, v) in pairs(stats)
        a[string(k)] = v
    end
    a["last_event_s"] = isempty(events) ? NaN : last(events)
    exhausted = findfirst(x -> x.active_particles==1, records)
    a["first_single_grid_s"] = isnothing(exhausted) ? NaN : records[exhausted].time
    a["exhaustion_s"] = isnothing(exhausted) ? NaN : last(events)
    write_records_common!(
        rep, records, cfg.n_sim, cfg.bin_edges; dry_diameter_initial = dry,
        matrix_options = SAMPLE_COMPRESSION, extra_attrs = a)
    write_vector(rep, "thermo_kappa_initial", labels)
    write_vector(rep, "event_times", events)
    write_datasets_compat_group!(rep)
end

function framework_attributes(cfg)
    a = case_attributes(cfg, :activation_with_coagulation)
    delete!(a, "dt_split")
    a["coagulation_process"] = "NonCNMCCoagulationProcess / VariableRateDirect / VariableRateJump / VR_Direct"
    a["dtmax_s"] = 10.0
    a["interp_points"] = 0
    a["pair_evaluation"] = "Recompute per-particle transport properties at each quadrature node and event before summing unordered pairs."
    a["pair_selection"] = "sample_upper_pair: one uniform draw, upper row sums at the event left limit"
    a["rng"] = "Xoshiro(process_seed), shared by jump clock and conditional pair draws"
    a["output_convention"] = "Left limit if a jump coincides exactly with a grid point"
    a["notes"] = "ParticleProblem integrates all particle masses with QNDF at fixed supersaturation. The output grid samples the continuous solution."
    return a
end

function framework_records(cfg, path, idx, u0, kernel)
    r = deserialize(path)
    info = r.info
    get(info, :method, nothing) == "VariableRateDirect" &&
    info.seed == cfg.seed_base + idx &&
    info.retcode == "Success" || error("unexpected method, seed or return code in $path")
    first(r.u) == u0 && all(u -> length(u) == length(u0), r.u) ||
        error("unexpected initial state or state dimension in $path")
    info.events_count == length(r.events) < cfg.n_sim &&
    all(t -> cfg.tspan[1] < t <= cfg.tspan[2], r.events) &&
    all(>(0), diff(r.events)) || error("invalid jump history in $path")
    return (diagnostics(cfg, r, kernel), r.events, info)
end

function pack_framework(dir)
    cfg = fig7_config()
    outfile = joinpath(dir, "activation_coagulation_comparison.h5")
    (ispath(outfile) || islink(outfile)) && error("refusing to overwrite $outfile")
    paths = [joinpath(dir, "run$i.jls") for i in 1:20]
    all(isfile, paths) || error("requires all 20 framework trajectories")

    parts, dry, labels = initial_activation_particles(cfg, cfg.initial_seed)
    u0 = make_u0(parts)
    sol = solve(cloud_ode(cfg, parts), QNDF(); cfg.abstol, cfg.reltol, cfg.saveat)
    sol.retcode == ReturnCode.Success && first(sol.u) == u0 || error("invalid QNDF control")
    control = (; sol.t, sol.u, counts = fill(cfg.n_sim, length(sol.t)), events = Float64[])
    base = diagnostics(cfg, control, nothing)
    stats = (; steps = sol.stats.naccept, rejected = sol.stats.nreject,
        retcode = string(sol.retcode))
    kernel = cloud_kernel(cfg)
    results = Vector{Any}(undef, length(paths))
    Threads.@threads for i in eachindex(paths)
        results[i] = framework_records(cfg, paths[i], i, u0, kernel)
    end

    mktempdir(dir) do tmp
        file = joinpath(tmp, "activation_coagulation_comparison.h5")
        recreate_h5(file; scene_name = ACTIVATION_BASENAME, n_replicates = length(paths),
            notes = "Figure 7. Full-state ParticleProblem with VariableRateDirect and QNDF. The pure condensation control was solved once.")
        h5open(file, "r+") do h
            meta = attrs(h["meta"])
            meta["julia_version"] = string(VERSION)
            for mod in (JumpProcesses, OrdinaryDiffEq, HDF5, StochParticles)
                meta[string(nameof(mod))] = string(pkgversion(mod))
            end
            control_attrs = case_attributes(cfg, :activation_only)
            delete!(control_attrs, "dt_split")
            control_attrs["notes"] = "Pure QNDF ODE, solved once. Identical initial states, no stochastic draws."
            pure = ensure_case_group(h, "activation_only"; attrs_dict = control_attrs)
            coupled = ensure_case_group(h, "activation_with_coagulation";
                attrs_dict = framework_attributes(cfg))
            for i in eachindex(paths)
                save_rep!(pure, i, cfg, base, dry, labels, control.events, stats)
                records, events, info = results[i]
                save_rep!(coupled, i, cfg, records, dry, labels, events, info)
            end
        end
        # A concurrent packer can create the destination after the initial check.
        hardlink(file, outfile)
    end
    @show outfile bytes2hex(open(sha256, outfile))
    return outfile
end

if abspath(PROGRAM_FILE) == @__FILE__
    pack_framework(only(ARGS))
end
