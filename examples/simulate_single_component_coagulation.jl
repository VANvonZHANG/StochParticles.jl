using HDF5
using Random
using StaticArrays
using StochParticles

include("simulation_io.jl")

const SINGLE_COMPONENT_BASENAME = "single_component_coagulation"
const SINGLE_COMPONENT_DEFAULT_N_SIM = 5000
const TIME_MAJOR_COMPAT_DATASETS = Set([
    "diameter_samples",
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
            datasets_group[name] = name in TIME_MAJOR_COMPAT_DATASETS && ndims(data) == 2 ?
                                   permutedims(data) : data
        end
    end
    return datasets_group
end

function overwrite_initial_diameter_datasets!(rep_group, diameter_initial, bin_edges, volume)
    diameters = Float64.(collect(diameter_initial))
    summary = diameter_summary(diameters)
    rep_group["mean_diameter"][1] = summary.mean
    rep_group["median_diameter"][1] = summary.median
    rep_group["p90_diameter"][1] = summary.p90
    rep_group["diameter_samples"][1, :] = diameters
    rep_group["size_distribution_raw"][1, :] = dNdlogD_from_diameters(diameters, bin_edges, volume)
    return nothing
end

function initial_particles(n_sim, mode_small, sigma_small, mode_large, sigma_large, density)
    n_half = div(n_sim, 2)
    particles_small = lognormal_masses(n_half, mode_small, sigma_small, density)
    particles_large = lognormal_masses(n_sim - n_half, mode_large, sigma_large, density)
    return vcat(particles_small, particles_large)
end

function single_component_n_sim(default::Int = SINGLE_COMPONENT_DEFAULT_N_SIM)
    default >= 1 || throw(ArgumentError("default n_sim must be at least 1"))
    value = get(ENV, "STOCHPARTICLES_SINGLE_COMPONENT_N_SIM", string(default))
    n_sim = tryparse(Int, value)
    n_sim === nothing &&
        throw(ArgumentError("STOCHPARTICLES_SINGLE_COMPONENT_N_SIM must be an integer, got '$value'"))
    n_sim >= 2 ||
        throw(ArgumentError("STOCHPARTICLES_SINGLE_COMPONENT_N_SIM must be at least 2, got $n_sim"))
    return n_sim
end

function early_dense_then_regular_saveat(
        t_start, dense_end, t_end, dense_step, regular_step)
    dense_times = collect(t_start:dense_step:dense_end)
    regular_times = collect((dense_end + regular_step):regular_step:t_end)
    return vcat(dense_times, regular_times)
end

function case_attributes(cfg)
    return Dict{String, Any}(
        "species_names" => cfg.species_names,
        "density" => Float64(cfg.densities[1]),
        "n_sim" => cfg.n_sim,
        "volume" => cfg.volume,
        "coagulation_method" => "direct_ssa_non_cnmc",
        "pair_selection" => "sample_upper_pair (upper triangle, one uniform draw)",
        "t_start" => Float64(cfg.tspan[1]),
        "t_end" => Float64(cfg.tspan[2]),
        "saveat" => cfg.saveat,
        "rate_units" => "s^-1",
        "rate_definition" => "Unordered active pairs divided by the computational volume; rate_ayala_total includes still-air gravity.",
        "notes" => cfg.notes
    )
end

function build_aerosol_case()
    params = standard_aerosol_atmosphere()
    densities = SVector(1800.0)
    n_sim = single_component_n_sim()
    return (
        name = "aerosol_brownian",
        species_names = ["SO4"],
        densities = densities,
        n_sim = n_sim,
        volume = 2.5e-12 * n_sim,
        tspan = (0.0, 3600.0),
        saveat = early_dense_then_regular_saveat(0.0, 720.0, 3600.0, 10.0, 60.0),
        initial_seed = 2026072100,
        seed_base = 2026072100,
        bin_edges = collect(10.0 .^ range(-9, -5; length = 81)),
        notes = "Single-component sulfate aerosol Brownian coagulation.",
        build_particles = seed -> begin
            Random.seed!(seed)
            initial_particles(n_sim, 5.0e-9, 1.5, 1.0e-7, 1.5, 1800.0)
        end,
        build_kernel = () -> BrownianKernel(params.T, params.p, densities)
    )
end

function build_cloud_case()
    params = standard_cloud_atmosphere()
    densities = SVector(1000.0)
    n_sim = single_component_n_sim()
    return (
        name = "cloud_composite",
        species_names = ["H2O"],
        densities = densities,
        n_sim = n_sim,
        volume = 5.0e-9 * n_sim,
        tspan = (0.0, 200.0),
        saveat = 4.0,
        initial_seed = 2026073100,
        seed_base = 2026073100,
        bin_edges = collect(10.0 .^ range(-6, -3; length = 81)),
        notes = "Single-component water cloud droplet composite coagulation.",
        build_particles = seed -> begin
            Random.seed!(seed)
            initial_particles(n_sim, 5.0e-6, 1.3, 2.5e-5, 1.3, 1000.0)
        end,
        build_kernel = () -> make_kernel(params, 0.01, 50.0, densities)
    )
end

function save_times_for_case(cfg)
    t_start, t_end = cfg.tspan
    if cfg.saveat isa Number
        times = collect(t_start:Float64(cfg.saveat):t_end)
        if isempty(times) || !isapprox(times[end], t_end; rtol = 0.0, atol = eps(Float64))
            push!(times, t_end)
        end
        return times
    end

    times = sort!(unique!(Float64.(collect(cfg.saveat))))
    if isempty(times) || !isapprox(times[1], t_start; rtol = 0.0, atol = eps(Float64))
        pushfirst!(times, t_start)
    end
    if !isapprox(times[end], t_end; rtol = 0.0, atol = eps(Float64))
        push!(times, t_end)
    end
    return times
end

function single_species_diameters(masses, active_particles, density)
    diameters = Vector{Float64}(undef, active_particles)
    for idx in 1:active_particles
        diameters[idx] = cbrt(6.0 * masses[idx] / (π * density))
    end
    return diameters
end

function coagulation_record(t, masses, active_particles, cfg, component_sums)
    diameters = single_species_diameters(masses, active_particles, cfg.densities[1])
    summary = diameter_summary(diameters)
    total_mass = sum(@view masses[1:active_particles]) / cfg.volume
    base = (
        time = Float64(t),
        volume = Float64(cfg.volume),
        active_particles = active_particles,
        number_concentration = active_particles / cfg.volume,
        total_mass_concentration = total_mass,
        species_mass_concentration = [total_mass],
        mean_diameter = summary.mean,
        median_diameter = summary.median,
        p90_diameter = summary.p90,
        diameter_samples = diameters,
        size_distribution_raw = dNdlogD_from_diameters(diameters, cfg.bin_edges, cfg.volume)
    )

    brownian, gravity, ayala = component_rates(component_sums, cfg.volume)
    return merge(base,
        (
            rate_brownian = brownian,
            rate_gravity_still = gravity,
            rate_ayala_total = ayala,
            rate_turbulence_increment = ayala - gravity,
            rate_total = brownian + ayala
        ))
end

component_rates(s::SVector{1}, volume) = (s[1] / volume, 0.0, 0.0)
component_rates(s::SVector{3}, volume) = Tuple(s / volume)
total_kernel(s::SVector{1}) = s[1]
total_kernel(s::SVector{3}) = s[1] + s[3]

function prepare_particle(kernel::BrownianKernel, mass)
    StochParticles.brownian_particle(kernel, SVector(mass))
end
function prepare_particle(kernel::CompositeKernel, mass)
    return (brownian = prepare_particle(kernel.k1, mass),
        ayala = StochParticles.ayala_particle(kernel.k2, SVector(mass)))
end

pair_components(::BrownianKernel, p, q) = SVector(StochParticles.brownian_pair(p, q))
function pair_components(kernel::CompositeKernel, p, q)
    return SVector(StochParticles.brownian_pair(p.brownian, q.brownian),
        StochParticles.gravity_pair(p.ayala, q.ayala), StochParticles.ayala_pair(kernel.k2, p.ayala, q.ayala))
end

# Each unordered pair occupies one slot. Row i contains the sums for partners j > i.
function initial_cache(kernel, initial_masses)
    particles = [prepare_particle(kernel, μ[1]) for μ in initial_masses]
    n = length(particles)
    value = pair_components(kernel, particles[1], particles[2])
    pairs = Vector{typeof(value)}(undef, n * (n - 1) ÷ 2)
    rows = fill(zero(value), n)
    for j in 2:n, i in 1:(j - 1)

        v = pair_components(kernel, particles[i], particles[j])
        pairs[StochParticles.upper_pair_index(i, j)] = v
        rows[i] += v
    end
    return (; particles, pairs, rows)
end

@inline function replace_pair!(pairs, rows, i, j, value)
    index = StochParticles.upper_pair_index(i, j)
    rows[min(i, j)] += value - pairs[index]
    pairs[index] = value
end

function merge_pair!(kernel, masses, particles, pairs, rows, n, i, j)
    masses[i] += masses[j]
    particles[i] = prepare_particle(kernel, masses[i])
    if j < n
        masses[j] = masses[n]
        particles[j] = particles[n]
        for k in 1:(n - 1)
            k == j && continue
            replace_pair!(pairs, rows, k, j, pairs[StochParticles.upper_pair_index(k, n)])
        end
    end
    for k in 1:(n - 1)
        replace_pair!(pairs, rows, k, n, zero(eltype(pairs)))
    end
    for k in 1:(n - 1)
        k == i && continue
        replace_pair!(
            pairs, rows, i, k, pair_components(kernel, particles[i], particles[k]))
    end
    rows[n - 1] = zero(eltype(rows))
end

function sample_pair(pairs, rows, n, total)
    return StochParticles.sample_upper_pair(Random.default_rng(), n, total,
        i -> total_kernel(rows[i]),
        (i, j) -> total_kernel(pairs[StochParticles.upper_pair_index(i, j)]))
end

function direct_coagulation_records(cfg, initial_masses, kernel, initial)
    masses = [μ[1] for μ in initial_masses]
    n = length(masses)
    particles, pairs,
    rows = copy(initial.particles), copy(initial.pairs), copy(initial.rows)
    sums = sum(rows)
    times = save_times_for_case(cfg)
    records = Vector{Any}(undef, length(times))
    current_time = first(times)
    for (idx, time) in enumerate(times)
        while n >= 2 && total_kernel(sums) > 0
            total = total_kernel(sums)
            next_time = current_time - log(rand()) / (total / cfg.volume)
            next_time > time && break
            current_time = next_time
            i, j = sample_pair(pairs, rows, n, total)
            merge_pair!(kernel, masses, particles, pairs, rows, n, i, j)
            n -= 1
            sums = sum(@view rows[1:n])
        end
        current_time = time
        records[idx] = coagulation_record(time, masses, n, cfg, sums)
    end
    return records
end

function write_replicate!(case_group, cfg, replicate_idx, dry_diameter_initial, records)
    process_seed = cfg.seed_base + replicate_idx
    rep_group = create_replicate_group(case_group, replicate_idx)
    seed_attrs = Dict{String, Any}(
        "initial_seed" => cfg.initial_seed,
        "process_seed" => process_seed,
        "seed" => process_seed
    )
    write_records_common!(
        rep_group,
        records,
        cfg.n_sim,
        cfg.bin_edges;
        dry_diameter_initial = dry_diameter_initial,
        extra_attrs = seed_attrs
    )
    overwrite_initial_diameter_datasets!(
        rep_group, dry_diameter_initial, cfg.bin_edges, cfg.volume)
    write_datasets_compat_group!(rep_group)
    return nothing
end

function run_case!(file, cfg, n_replicates)
    case_group = ensure_case_group(file, cfg.name; attrs_dict = case_attributes(cfg))
    kernel = cfg.build_kernel()
    particles = cfg.build_particles(cfg.initial_seed)
    diameters = diameters_from_masses(particles, cfg.densities)
    initial = initial_cache(kernel, particles)
    write_lock = ReentrantLock()
    Threads.@threads :dynamic for idx in 1:n_replicates
        Random.seed!(cfg.seed_base + idx)
        records = direct_coagulation_records(cfg, particles, kernel, initial)
        lock(write_lock) do
            write_replicate!(case_group, cfg, idx, diameters, records)
            @info "Saved coagulation replicate" case=cfg.name replicate=idx
        end
    end
    return nothing
end

function main(h5_path = joinpath(example_data_dir(), SINGLE_COMPONENT_BASENAME * ".h5"))
    ispath(h5_path) &&
        throw(ArgumentError("Refusing to overwrite $h5_path. Supply a new HDF5 path."))
    n_replicates = example_replicates()
    parent = mkpath(dirname(abspath(h5_path)))
    mktempdir(parent) do stage
        temporary = joinpath(stage, basename(h5_path))
        recreate_h5(temporary; scene_name = SINGLE_COMPONENT_BASENAME,
            n_replicates = n_replicates,
            notes = "Single-component aerosol Brownian and cloud composite coagulation simulations.")
        h5open(temporary, "r+") do file
            for cfg in (build_aerosol_case(), build_cloud_case())
                run_case!(file, cfg, n_replicates)
            end
        end
        mv(temporary, h5_path)
    end
    println("Wrote single-component coagulation simulations to $h5_path")
    return h5_path
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) ? main() : main(only(ARGS))
end
