module SingleComponentPairTests
using Test
include("../examples/simulate_single_component_coagulation.jl")

@testset "Single-component upper triangle after each merge" begin
    withenv("STOCHPARTICLES_SINGLE_COMPONENT_N_SIM" => "12") do
        for cfg in (build_aerosol_case(), build_cloud_case())
            kernel = cfg.build_kernel()
            initial = cfg.build_particles(cfg.initial_seed)
            masses = first.(initial)
            cache = initial_cache(kernel, initial)
            Random.seed!(cfg.seed_base + 1)
            for n in (cfg.n_sim):-1:2
                total = total_kernel(sum(cache.rows))
                i, j = sample_pair(cache.pairs, cache.rows, n, total)
                @test 1 <= i < j <= n
                merge_pair!(
                    kernel, masses, cache.particles, cache.pairs, cache.rows, n, i, j)
                @test sum(masses[1:(n - 1)]) ≈ sum(first, initial)
                if n > 2
                    fresh = initial_cache(kernel, SVector{1}.(masses[1:(n - 1)]))
                    @test cache.rows[1:(n - 1)] ≈ fresh.rows
                    @test cache.pairs[1:length(fresh.pairs)] == fresh.pairs
                end
            end
        end
    end
end
end # module
