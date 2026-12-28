module ActivationComparisonTests
using Test

include("../examples/fig7_vrj/pack_framework.jl")

@testset "Activation comparison example configuration" begin
    cfg = ActivationComparisonConfig()

    n_aitken, n_accum = mode_particle_counts(cfg)
    @test n_aitken == 800
    @test n_accum == 200
    @test n_aitken + n_accum == cfg.n_sim
    @test cfg.n_sim == 1000
    @test cfg.volume * (cfg.aitken_concentration + cfg.accumulation_concentration) ≈
          cfg.n_sim
    @test cfg.supersaturation == 0.005
    @test cfg.mode_dry_diameter_threshold == 6.0e-8

    particles, dry_diams,
    thermo_labels = initial_activation_particles(cfg, cfg.initial_seed)
    @test length(particles) == cfg.n_sim
    @test length(dry_diams) == cfg.n_sim
    @test length(thermo_labels) == cfg.n_sim
    @test all(thermo_labels .== 0.61)

    aitken_diams = dry_diams[1:n_aitken]
    accum_diams = dry_diams[(n_aitken + 1):end]
    @test maximum(aitken_diams) < cfg.mode_dry_diameter_threshold
    @test minimum(accum_diams) > cfg.mode_dry_diameter_threshold

    thermo = average_thermo(cfg)
    sc_aitken = minimum(critical_supersaturation(
                            SVector{2, Float64}(m[1], 0.0), thermo, cfg.densities, cfg.T)
    for m in particles[1:n_aitken])
    sc_accum = maximum(critical_supersaturation(
                           SVector{2, Float64}(m[1], 0.0), thermo, cfg.densities, cfg.T)
    for m in particles[(n_aitken + 1):end])
    @test sc_accum < cfg.supersaturation
    @test cfg.supersaturation < sc_aitken
end

@testset "Mode classification and per-mode counts" begin
    cfg = ActivationComparisonConfig()
    @test mode_id_from_dry_diameter(2.0e-8, cfg) == 1
    @test mode_id_from_dry_diameter(5.9e-8, cfg) == 1
    @test mode_id_from_dry_diameter(6.0e-8, cfg) == 2
    @test mode_id_from_dry_diameter(2.0e-7, cfg) == 2

    ids = [1, 1, 2, 2, 2]
    flags = [1.0, 0.0, 1.0, 1.0, 0.0]
    n_aitken, n_droplet, act_aitken, act_droplet = per_mode_counts(ids, flags)
    @test (n_aitken, n_droplet) == (2, 3)
    @test (act_aitken, act_droplet) == (1, 2)
    @test per_mode_counts(Int[], Float64[]) == (0, 0, 0, 0)
end

@testset "Kernel attribution by pair class" begin
    cfg = ActivationComparisonConfig()
    kernel = make_kernel(cloud_params(cfg), cfg.epsilon, cfg.r_lambda, cfg.densities)
    particles = [SVector(m, 0.0) for m in (1e-20, 2e-20, 1e-15, 2e-15)]
    sys = ParticleSystem(Val(A), length(particles), cfg.volume, gas_fn(cfg))
    rates = kernel_rates_by_class(make_u0(particles), sys, kernel, cfg)
    expected(pairs) = sum(kernel(particles[i], particles[j]) for (i, j) in pairs) /
                      cfg.volume
    @test rates.rate_total_aitken ≈ expected([(1, 2)])
    @test rates.rate_total_droplet ≈ expected([(3, 4)])
    @test rates.rate_total_cross ≈ expected([(1, 3), (1, 4), (2, 3), (2, 4)])
    for suffix in ("", "_aitken", "_droplet", "_cross")
        rate(field) = rates[Symbol("rate_", field, suffix)]
        @test rate(:total) ≈ rate(:brownian) + rate(:ayala_total)
        @test rate(:ayala_total) ≈ rate(:gravity_still) + rate(:turbulence_increment)
    end
    for field in RATE_COMPONENTS
        @test rates[Symbol("rate_", field)] ≈ sum(
            rates[Symbol("rate_", field, "_", cls)] for cls in PAIR_CLASSES)
    end
    sys.n_active = 1
    @test kernel_rates_by_class(make_u0(particles), sys, kernel, cfg) == ZERO_RATES
end

@testset "Activation comparison integration (short)" begin
    cfg = ActivationComparisonConfig(tspan = (0.0, 30.0), saveat = 10.0)
    particles, _, _ = initial_activation_particles(cfg, cfg.initial_seed)

    sol_only, rec_only = solve_activation_scenario(cfg, particles, :activation_only)
    @test sol_only.retcode == ReturnCode.Success
    last = rec_only[end]
    @test last.activation_fraction_droplet == 1.0
    @test last.rate_total == 0.0
    @test last.activation_fraction_aitken == 0.0
    @test last.number_concentration_aitken ≈ rec_only[1].number_concentration_aitken
    @test last.number_concentration_droplet ≈ rec_only[1].number_concentration_droplet

    cfg_coag = ActivationComparisonConfig(tspan = (0.0, 30.0), saveat = 10.0)
    sol_coag,
    rec_coag = solve_activation_scenario(
        cfg_coag, deepcopy(particles), :activation_with_coagulation)
    @test sol_coag.retcode == ReturnCode.Success
    @test rec_coag[end].number_concentration_aitken <
          rec_coag[1].number_concentration_aitken
    @test rec_coag[end].volume == rec_coag[1].volume
    @test rec_coag[end].active_particles < rec_coag[1].active_particles
    widths = diff(log10.(cfg_coag.bin_edges))
    @test all(r -> sum(r.size_distribution_raw .* widths) ≈ r.number_concentration,
        rec_coag)
end

@testset "Activation output preserves existing files" begin
    mktempdir() do dir
        path = joinpath(dir, "existing.h5")
        write(path, "original")
        @test_throws ArgumentError main(; h5_path = path, n_replicates = 1)
        @test read(path, String) == "original"
        @test readdir(dir) == ["existing.h5"]
    end
end

@testset "Continuous activation and coagulation" begin
    paper = fig7_config()
    @test paper.n_sim == 1000
    @test paper.tspan == (0.0, 600.0)
    @test paper.saveat == 1.0
    @test paper.volume == 1000 / 850e6
    @test mode_particle_counts(paper) == (800, 200)
    cfg = fig7_config(20, 200.0)
    particles, dry, labels = initial_activation_particles(cfg, cfg.initial_seed)
    r = framework(cfg, particles, cfg.seed_base + 1)
    @test !isempty(r.events)
    @test r.counts == [cfg.n_sim - count(<(t), r.events) for t in r.t]
    records = diagnostics(cfg, r, cloud_kernel(cfg))
    @test first(records).active_particles == cfg.n_sim
    @test last(records).active_particles == cfg.n_sim - length(r.events)
    mktempdir() do dir
        path = joinpath(dir, "trial.h5")
        recreate_h5(path; scene_name = ACTIVATION_BASENAME, n_replicates = 1, notes = "test")
        h5open(path, "r+") do h
            group = ensure_case_group(h, "activation_with_coagulation";
                attrs_dict = framework_attributes(cfg))
            save_rep!(group, 1, cfg, records, dry, labels, r.events, (; r.steps))
            out = group["replicates/replicate_001/datasets"]
            @test read(out["active_particles"]) == r.counts
            @test read(out["event_times"]) == r.events
            @test all(isfinite, read(out["species_mass_concentration"]))
            @test !haskey(attrs(group), "dt_split")
        end
    end
end
end
