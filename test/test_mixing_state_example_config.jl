module MixingStateExampleTests
using Test

include("../examples/simulate_mixing_state_coagulation.jl")

@testset "Mixing-state example configuration" begin
    cfg = MixingStateCoagulationConfig()

    @test cfg.n_sim == 4000
    @test cfg.volume == 1.0e-7
    @test cfg.tspan == (0.0, 24.0 * 3600.0)

    save_times = save_times_for_case(cfg)
    @test first(save_times) == cfg.tspan[1]
    @test last(save_times) == cfg.tspan[2]
    @test length(save_times) <= 40
    @test maximum(diff(save_times)) <= 3600.0

    particles = initial_mixing_particles(cfg, cfg.initial_seed)
    @test length(particles) == 4000
    @test count(μ -> μ[1] > 0.0 && μ[2] == 0.0, particles) == 2000
    @test count(μ -> μ[1] == 0.0 && μ[2] > 0.0, particles) == 2000
    @test all(μ -> (μ[1] > 0.0) != (μ[2] > 0.0), particles)
end

@testset "Mixing-state upper triangle after each merge" begin
    cfg = MixingStateCoagulationConfig(n_sim = 6)
    kernel = BrownianKernel(cfg.T, cfg.p, cfg.densities)
    particles = initial_mixing_particles(cfg, cfg.initial_seed)
    mass = sum(particles)
    n = length(particles)
    cache = zeros(n * (n - 1) ÷ 2)
    rows = zeros(n)
    total = initialize_kernel_cache!(cache, rows, particles, n, kernel)
    @test total ≈ sum(cache)

    # Exercise both moving the last particle into j and merging it directly.
    for (i, j) in ((2, 4), (1, 5), (2, 3), (1, 2), (1, 2))
        n = update_after_coagulation!(cache, rows, particles, n, kernel, i, j)
        @test sum(particles[1:n]) ≈ mass
        @test all(iszero, particles[(n + 1):end])
        @test all(iszero, rows[n:end])
        @test all(iszero, cache[(n * (n - 1) ÷ 2 + 1):end])
        for a in 1:(n - 1)
            expected = [kernel(particles[a], particles[b]) for b in (a + 1):n]
            @test rows[a] ≈ sum(expected)
            @test [cache[StochParticles.upper_pair_index(a, b)] for b in (a + 1):n] ≈
                  expected
        end
    end
end

@testset "Mixing-state draw consumes one variate and skips zero weights" begin
    cache = [0.0, 0.0, 1.0]
    rows = [0.0, 1.0, 0.0]
    Random.seed!(101)
    expected = rand(2)
    Random.seed!(101)
    @test sample_pair_from_cache(cache, rows, 3, 1.0) == (2, 3)
    @test rand() == expected[2]
end

end # module
