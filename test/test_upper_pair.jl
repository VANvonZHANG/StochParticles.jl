using Test, StochParticles
using Random: Xoshiro

@testset "Shared upper-triangular pair draw" begin
    index = StochParticles.upper_pair_index
    draw = StochParticles.sample_upper_pair
    @test [index(i, j) for j in 2:5 for i in 1:(j - 1)] == collect(1:10)
    @test all(index(i, j) == index(j, i) for i in 1:5 for j in 1:5 if i != j)

    # Compare to a flat inverse CDF. Nonuniform weights exercise the
    # residual within a row, zero rows, and zero-weight partners.
    K = [0 0 3 0 1; 0 0 0 0 0; 0 0 0 2 4; 0 0 0 0 0; 0 0 0 0 0]
    rows = vec(sum(K; dims = 2))
    pairs = [(i, j) for i in 1:4 for j in (i + 1):5]
    cdf = cumsum([K[i, j] for (i, j) in pairs])
    rng, reference = Xoshiro(975), Xoshiro(975)
    draws = [draw(rng, 5, sum(rows), i -> rows[i], (i, j) -> K[i, j]) for _ in 1:1024]
    expected = [pairs[searchsortedlast(cdf, rand(reference) * last(cdf)) + 1]
                for _ in 1:1024]
    @test draws == expected
    @test rand(rng) == rand(reference)
    @test draw(rng, 2, 1.0e-22, _ -> 1.0e-22, (_, _) -> 1.0e-22) == (1, 2)
    @test_throws ArgumentError draw(rng, 1, 1.0, identity, +)
    for total in (0.0, -1.0, Inf, NaN)
        @test_throws DomainError draw(rng, 2, total, identity, +)
    end
    @test_throws DomainError draw(rng, 2, 1.0, _ -> -1.0, +)
    @test_throws DomainError draw(rng, 2, 1.0, _ -> 1.0, (_, _) -> NaN)
    @test_throws ErrorException draw(rng, 2, 1.0, _ -> 1.0, (_, _) -> 0.0)
end
