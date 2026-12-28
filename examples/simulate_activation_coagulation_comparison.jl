using HDF5
using OrdinaryDiffEq
using Random
using StaticArrays
using StochParticles

include("simulation_io.jl")

const ACTIVATION_BASENAME = "activation_coagulation_comparison"
const A = 2
const SAMPLE_COMPRESSION = (shuffle = true, deflate = 3)
const SO4_KAPPA = 0.61  # ammonium sulfate, Petters & Kreidenweis (2007)
const TIME_MAJOR_COMPAT_DATASETS = Set([
    "activation_flag_samples",
    "diameter_samples",
    "dry_diameter_samples",
    "size_distribution_raw",
    "species_mass_concentration"
])

function write_datasets_compat_group!(rep_group)
    datasets_group = create_group(rep_group, "datasets")
    for name in collect(keys(rep_group))
        name == "datasets" && continue
        obj = rep_group[name]
        if obj isa HDF5.Dataset
            data = read(obj)
            if name in TIME_MAJOR_COMPAT_DATASETS && ndims(data) == 2
                write_matrix(datasets_group, name, permutedims(data); SAMPLE_COMPRESSION...)
            else
                datasets_group[name] = data
            end
        end
    end
    return datasets_group
end

function overwrite_initial_diameter_datasets!(
        rep_group, diameter_initial, bin_edges, volume; dry_diameter_initial = nothing)
    diameters = Float64.(collect(diameter_initial))
    summary = diameter_summary(diameters)
    rep_group["mean_diameter"][1] = summary.mean
    rep_group["median_diameter"][1] = summary.median
    rep_group["p90_diameter"][1] = summary.p90
    rep_group["diameter_samples"][1, :] = diameters
    rep_group["size_distribution_raw"][1, :] = dNdlogD_from_diameters(diameters, bin_edges, volume)
    if dry_diameter_initial !== nothing && haskey(rep_group, "dry_diameter_samples")
        rep_group["dry_diameter_samples"][1, :] = Float64.(collect(dry_diameter_initial))
    end
    return nothing
end

Base.@kwdef struct ActivationComparisonConfig
    species_names::Vector{String} = ["SO4", "H2O"]
    n_sim::Int = 1000
    aitken_dg::Float64 = 2.0e-8
    aitken_sigma_g::Float64 = 1.25
    aitken_concentration::Float64 = 8.4e11
    accumulation_dg::Float64 = 2.0e-7
    accumulation_sigma_g::Float64 = 1.4
    accumulation_concentration::Float64 = 2.1e11
    volume::Float64 = 1000.0 / (8.4e11 + 2.1e11)
    tspan::Tuple{Float64, Float64} = (0.0, 600.0)
    saveat::Float64 = 1.0
    dt_split::Float64 = 1.0
    abstol::Float64 = 1.0e-26  # kg
    reltol::Float64 = 1.0e-6
    densities::SVector{2, Float64} = SVector(1770.0, 1000.0)
    h2o_idx::Int = 2
    T::Float64 = 293.15
    p::Float64 = 1.01325e5
    supersaturation::Float64 = 0.005
    activation_radius::Float64 = 1.0e-6
    mode_dry_diameter_threshold::Float64 = 6.0e-8
    rho_f::Float64 = 1.06
    mu_f::Float64 = 1.75e-5
    nu::Float64 = 1.65e-5
    rho_p::Float64 = 1000.0
    g::Float64 = 9.81
    epsilon::Float64 = 0.01
    r_lambda::Float64 = 50.0
    bin_edges::Vector{Float64} = collect(10.0 .^ range(-8.3; step = 0.04, length = 116))
    initial_seed::Int = 2026072200
    seed_base::Int = 2026072200
end

function mode_particle_counts(cfg::ActivationComparisonConfig)
    total = cfg.aitken_concentration + cfg.accumulation_concentration
    n_aitken = round(Int, cfg.n_sim * cfg.aitken_concentration / total)
    return n_aitken, cfg.n_sim - n_aitken
end

function average_thermo(_cfg::ActivationComparisonConfig)
    return ThermodynamicsParams(
        SVector(SO4_KAPPA, 0.0),
        0.072,
        1000.0,
        18.015e-3,
        2.5e6,
        461.5,
        2.5e-5,
        2.4e-2
    )
end

function vapor_pressure(cfg::ActivationComparisonConfig)
    saturation_vapor_pressure(cfg.T) * (1.0 + cfg.supersaturation)
end

function gas_fn(cfg::ActivationComparisonConfig)
    _t -> SVector(cfg.T, vapor_pressure(cfg), cfg.p)
end

function dry_diameter_from_so4_mass(mass::Real, density::Real)
    return (6.0 * max(Float64(mass), 0.0) / (pi * Float64(density)))^(1.0 / 3.0)
end

function initial_activation_particles(cfg::ActivationComparisonConfig, seed)
    Random.seed!(seed)
    n_aitken, n_accum = mode_particle_counts(cfg)
    particles_aitken = lognormal_masses(
        n_aitken, cfg.aitken_dg, cfg.aitken_sigma_g, cfg.densities)
    particles_accum = lognormal_masses(
        n_accum, cfg.accumulation_dg, cfg.accumulation_sigma_g, cfg.densities)
    dry_particles = [SVector{2, Float64}(m[1], 0.0)
                     for m in vcat(particles_aitken, particles_accum)]
    dry_diams = [dry_diameter_from_so4_mass(p[1], cfg.densities[1])
                 for p in dry_particles]
    thermo_labels = fill(SO4_KAPPA, cfg.n_sim)
    particles = deepcopy(dry_particles)
    pre_equilibrate!(
        particles,
        average_thermo(cfg),
        cfg.densities,
        cfg.T,
        vapor_pressure(cfg);
        h2o_idx = cfg.h2o_idx
    )
    return (particles, dry_diams, thermo_labels)
end

function cloud_params(cfg::ActivationComparisonConfig)
    return AtmosphericParameters(
        cfg.T,
        cfg.p;
        rho_f = cfg.rho_f,
        mu_f = cfg.mu_f,
        nu = cfg.nu,
        rho_p = cfg.rho_p,
        g = cfg.g
    )
end

function dry_diameters_from_state(u, sys, cfg::ActivationComparisonConfig)
    diameters = Vector{Float64}(undef, sys.n_active)
    for i in 1:(sys.n_active)
        particle = get_particle(u, i, Val(A))
        diameters[i] = dry_diameter_from_so4_mass(particle[1], cfg.densities[1])
    end
    return diameters
end

function activation_flags_from_state(u, sys, cfg::ActivationComparisonConfig)
    flags = Vector{Float64}(undef, sys.n_active)
    for i in 1:(sys.n_active)
        particle = get_particle(u, i, Val(A))
        wet_volume = 0.0
        for k in 1:A
            wet_volume += max(particle[k], 0.0) / cfg.densities[k]
        end
        wet_radius = cbrt(3.0 * wet_volume / (4.0 * pi))
        flags[i] = wet_radius >= cfg.activation_radius ? 1.0 : 0.0
    end
    return flags
end

function mode_id_from_dry_diameter(dry_diameter::Real, cfg::ActivationComparisonConfig)
    return dry_diameter >= cfg.mode_dry_diameter_threshold ? 2 : 1
end

function mode_ids_from_state(u, sys, cfg::ActivationComparisonConfig)
    ids = Vector{Int}(undef, sys.n_active)
    for i in 1:(sys.n_active)
        particle = get_particle(u, i, Val(A))
        dry_diameter = dry_diameter_from_so4_mass(particle[1], cfg.densities[1])
        ids[i] = mode_id_from_dry_diameter(dry_diameter, cfg)
    end
    return ids
end

function per_mode_counts(ids, flags)
    n_aitken = count(==(1), ids)
    n_droplet = count(==(2), ids)
    activated_aitken = count(i -> ids[i] == 1 && flags[i] == 1.0, eachindex(ids))
    activated_droplet = count(i -> ids[i] == 2 && flags[i] == 1.0, eachindex(ids))
    return (n_aitken, n_droplet, activated_aitken, activated_droplet)
end

function per_mode_record(u, sys, cfg::ActivationComparisonConfig)
    ids = mode_ids_from_state(u, sys, cfg)
    flags = activation_flags_from_state(u, sys, cfg)
    n_aitken, n_droplet, act_aitken, act_droplet = per_mode_counts(ids, flags)
    return (
        number_concentration_aitken = n_aitken / sys.volume,
        number_concentration_droplet = n_droplet / sys.volume,
        activation_fraction_aitken = n_aitken == 0 ? 0.0 : act_aitken / n_aitken,
        activation_fraction_droplet = n_droplet == 0 ? 0.0 : act_droplet / n_droplet
    )
end

const RATE_COMPONENTS = (
    :brownian, :gravity_still, :ayala_total, :turbulence_increment, :total)
const PAIR_CLASSES = (:aitken, :droplet, :cross)
const RATE_FIELDS = Tuple(Symbol("rate_", component) for component in RATE_COMPONENTS)
const CLASS_RATE_FIELDS = Tuple(Symbol("rate_", component, "_", cls)
for component in RATE_COMPONENTS for cls in PAIR_CLASSES)
const ZERO_RATES = NamedTuple{(RATE_FIELDS..., CLASS_RATE_FIELDS...)}(
    ntuple(_ -> 0.0, length(RATE_FIELDS) + length(CLASS_RATE_FIELDS)))

function kernel_rates_by_class(u, sys, kernel, cfg::ActivationComparisonConfig)
    n = sys.n_active
    n < 2 && return ZERO_RATES
    particles = [get_particle(u, i, Val(A)) for i in 1:n]
    classes = mode_ids_from_state(u, sys, cfg)
    brownian = [StochParticles.brownian_particle(kernel.k1, p) for p in particles]
    ayala = [StochParticles.ayala_particle(kernel.k2, p) for p in particles]
    rates = zeros(3, 5)
    for i in 1:(n - 1), j in (i + 1):n

        cls = classes[i] == classes[j] ? classes[i] : 3
        b = StochParticles.brownian_pair(brownian[i], brownian[j])
        g = StochParticles.gravity_pair(ayala[i], ayala[j])
        gt = StochParticles.ayala_pair(kernel.k2, ayala[i], ayala[j])
        rates[cls, 1] += b
        rates[cls, 2] += g
        rates[cls, 3] += gt
        rates[cls, 4] += gt - g
        rates[cls, 5] += b + gt
    end
    rates ./= sys.volume
    return merge(NamedTuple{RATE_FIELDS}(Tuple(sum(rates; dims = 1))),
        NamedTuple{CLASS_RATE_FIELDS}(Tuple(rates)))
end

function record_extras(u, sys, cfg::ActivationComparisonConfig)
    return merge(
        (
            activation_fraction = activation_fraction(
                u,
                sys,
                Val(A);
                mode = :radius_threshold,
                threshold = cfg.activation_radius,
                densities = cfg.densities
            ),
            cloud_droplet_concentration = cloud_droplet_concentration(
                u,
                sys,
                Val(A);
                mode = :radius_threshold,
                threshold = cfg.activation_radius,
                densities = cfg.densities
            ),
            dry_diameter_samples = dry_diameters_from_state(u, sys, cfg),
            activation_flag_samples = activation_flags_from_state(u, sys, cfg)
        ),
        per_mode_record(u, sys, cfg)
    )
end

function solve_activation_scenario(cfg::ActivationComparisonConfig, particles, scenario)
    thermo = average_thermo(cfg)
    condensation = H2OCondensationProcess(
        thermo, cfg.densities; h2o_idx = cfg.h2o_idx, w = 0.0)

    kernel = if scenario == :activation_only
        nothing
    elseif scenario == :activation_with_coagulation
        make_kernel(cloud_params(cfg), cfg.epsilon, cfg.r_lambda, cfg.densities)
    else
        throw(ArgumentError("unknown activation scenario '$scenario'"))
    end
    processes = isnothing(kernel) ? (condensation,) :
                (condensation, NonCNMCCoagulationProcess(kernel, LocalMajorant()))
    record_func = (t,
        u,
        sys) -> begin
        all(x -> isfinite(x) && x >= 0.0, @view(u[1:(A * sys.n_active)])) ||
            error("invalid particle mass at t=$t")
        base = base_diagnostic_record(t, u, sys, Val(A), cfg.densities, cfg.bin_edges)
        rates = isnothing(kernel) ? ZERO_RATES : kernel_rates_by_class(u, sys, kernel, cfg)
        return merge(base, record_extras(u, sys, cfg), rates)
    end

    # Prescribed vapor pressure decouples the per-particle drift Jacobian blocks.
    n = A * cfg.n_sim
    jac = rhs_jac_prototype(cfg.n_sim, A)[1:n, 1:n]
    return solve_split(
        deepcopy(particles), cfg.volume, gas_fn(cfg), processes, QNDF();
        tspan = cfg.tspan, n_sim = cfg.n_sim, dt_split = cfg.dt_split,
        saveat = cfg.saveat, record_func = record_func, jac_prototype = jac,
        abstol = cfg.abstol, reltol = cfg.reltol)
end

function case_attributes(cfg::ActivationComparisonConfig, scenario)
    notes = scenario == :activation_only ?
            "Fixed-supersaturation activation with H2O condensation only." :
            "Fixed-supersaturation activation with H2O condensation and composite coagulation."
    return Dict{String, Any}(
        "species_names" => cfg.species_names,
        "n_sim" => cfg.n_sim,
        "volume" => cfg.volume,
        "t_start" => Float64(cfg.tspan[1]),
        "t_end" => Float64(cfg.tspan[2]),
        "saveat" => cfg.saveat,
        "dt_split" => cfg.dt_split,
        "aitken_dg" => cfg.aitken_dg,
        "aitken_sigma_g" => cfg.aitken_sigma_g,
        "aitken_concentration" => cfg.aitken_concentration,
        "accumulation_dg" => cfg.accumulation_dg,
        "accumulation_sigma_g" => cfg.accumulation_sigma_g,
        "accumulation_concentration" => cfg.accumulation_concentration,
        "mode_dry_diameter_threshold" => cfg.mode_dry_diameter_threshold,
        "coagulation_process" =>
            scenario == :activation_only ? "disabled" :
            "NonCNMCCoagulationProcess+LocalMajorant+solve_split",
        "drift_solver" => "QNDF",
        "drift_abstol_kg" => cfg.abstol,
        "drift_reltol" => cfg.reltol,
        "temperature_K" => cfg.T,
        "pressure_Pa" => cfg.p,
        "epsilon_m2_s3" => cfg.epsilon,
        "R_lambda" => cfg.r_lambda,
        "rate_units" => "s^-1",
        "rate_definition" => "Unordered-pair kernel sum divided by volume. Ayala includes differential settling. Total = Brownian + Ayala. Turbulence increment = Ayala - still-air gravity.",
        "pair_classes" => "Current dry diameter: aitken < threshold, droplet >= threshold, cross = one of each. Kernels use wet particles.",
        "supersaturation" => cfg.supersaturation,
        "activation_radius" => cfg.activation_radius,
        "notes" => notes
    )
end

function write_scenario_replicate!(
        case_group, io_lock, cfg::ActivationComparisonConfig, replicate_idx, seed,
        initial_seed, particles, dry_diameter_initial, thermo_labels, scenario)
    scenario_particles = deepcopy(particles)
    diameter_initial = diameters_from_masses(scenario_particles, cfg.densities)
    Random.seed!(seed)
    sol, records = solve_activation_scenario(cfg, scenario_particles, scenario)
    @assert sol.retcode == ReturnCode.Success

    lock(io_lock) do
        rep_group = create_replicate_group(case_group, replicate_idx)
        seed_attrs = Dict{String, Any}(
            "initial_seed" => initial_seed,
            "process_seed" => seed,
            "seed" => seed
        )
        write_records_common!(
            rep_group,
            records,
            cfg.n_sim,
            cfg.bin_edges;
            dry_diameter_initial = dry_diameter_initial,
            matrix_options = SAMPLE_COMPRESSION,
            extra_attrs = seed_attrs
        )
        write_vector(rep_group, "thermo_kappa_initial", thermo_labels)
        overwrite_initial_diameter_datasets!(
            rep_group,
            diameter_initial,
            cfg.bin_edges,
            cfg.volume;
            dry_diameter_initial = dry_diameter_initial
        )
        write_datasets_compat_group!(rep_group)
    end
    return nothing
end

function run_replicate!(case_groups, io_lock, cfg::ActivationComparisonConfig, replicate_idx)
    process_seed = cfg.seed_base + replicate_idx
    particles, dry_diameter_initial,
    thermo_labels = initial_activation_particles(cfg, cfg.initial_seed)

    write_scenario_replicate!(
        case_groups.activation_only, io_lock,
        cfg,
        replicate_idx,
        process_seed,
        cfg.initial_seed,
        particles,
        dry_diameter_initial,
        thermo_labels,
        :activation_only
    )
    write_scenario_replicate!(
        case_groups.activation_with_coagulation, io_lock,
        cfg,
        replicate_idx,
        process_seed,
        cfg.initial_seed,
        particles,
        dry_diameter_initial,
        thermo_labels,
        :activation_with_coagulation
    )
    return nothing
end

function main(; cfg = ActivationComparisonConfig(), n_replicates = example_replicates(),
        h5_path = joinpath(example_data_dir(), ACTIVATION_BASENAME * ".h5"))
    (ispath(h5_path) || islink(h5_path)) &&
        throw(ArgumentError("Refusing to overwrite $h5_path. Supply a new HDF5 path."))
    mkpath(dirname(abspath(h5_path)))
    staged_path = tempname(dirname(abspath(h5_path)))
    recreate_h5(
        staged_path;
        scene_name = ACTIVATION_BASENAME,
        n_replicates = n_replicates,
        notes = "Paired activation-only and activation-with-coagulation simulations."
    )

    try
        h5open(staged_path, "r+") do file
            case_groups = (
                activation_only = ensure_case_group(
                    file,
                    "activation_only";
                    attrs_dict = case_attributes(cfg, :activation_only)
                ),
                activation_with_coagulation = ensure_case_group(
                    file,
                    "activation_with_coagulation";
                    attrs_dict = case_attributes(cfg, :activation_with_coagulation)
                )
            )
            io_lock = ReentrantLock()
            Threads.@threads for replicate_idx in 1:n_replicates
                run_replicate!(case_groups, io_lock, cfg, replicate_idx)
                @info "Completed activation pair" replicate_idx n_replicates
            end
        end
        # Fail atomically if another run created the output during simulation.
        hardlink(staged_path, h5_path)
    finally
        rm(staged_path; force = true)
    end
    println("Wrote activation coagulation comparison simulations to $h5_path")
    return h5_path
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
