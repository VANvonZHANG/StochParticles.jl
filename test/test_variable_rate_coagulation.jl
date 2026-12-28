using StochParticles, OrdinaryDiffEq, StaticArrays, Test
using Random: Xoshiro

struct VariableRateTestKernel{F} <: CoagulationKernel{2}
    weight::F
end

(k::VariableRateTestKernel)(x, y) = k.weight(x, y)

@testset "Full-state variable-rate coagulation" begin
    growth = CondensationProcess((μ, g, t) -> SVector(0.0, 1.0))
    particles = [SVector(1.0, 0.0), SVector(2.0, 0.0), SVector(4.0, 0.0)]
    stop = 20
    function simulate(weight; n = 2, volume = 1.0, seed = 42)
        coag = NonCNMCCoagulationProcess(VariableRateTestKernel(weight), VariableRateDirect())
        prob = ParticleProblem(particles[1:n], volume, identity, (growth, coag);
            tspan = (0.0, stop), n_sim = 4, rng = Xoshiro(seed))
        sol = solve(prob, Tsit5(); abstol = 1e-11, reltol = 1e-10, dtmax = 0.5)
        @test sol.retcode == ReturnCode.Success
        @test sol.prob.p.volume == volume
        @test sum(sol.u[end][1:2:end]) == sum(x[1] for x in particles[1:n])
        return sol.u[end]
    end

    @test simulate((x, y) -> 0.0) ≈ [1, stop, 2, stop, 0, 0, 0, 0]

    constant = simulate((x, y) -> 1.0)
    threshold = constant[2] - stop
    @test 0 < threshold < stop
    @test constant[1:2:end] == [3, 0, 0, 0]

    @testset "Initially zero rate, integrated intensity t² / 2" begin
        growing = simulate((x, y) -> x[2] + y[2]; volume = 2.0)
        @test growing ≈ [3, stop + sqrt(2 * threshold), 0, 0, 0, 0, 0, 0] atol = 1e-8
    end

    @testset "Only pair (1, 2) is eligible at the event" begin
        function switching_weight(x, y)
            at_event = abs(x[2] - threshold) < 1e-7
            return x[1] + y[1] == (at_event ? 3 : 6) ? 1.0 : 0.0
        end
        merged = simulate(switching_weight; n = 3)
        @test merged ≈ [3, stop + threshold, 4, stop, 0, 0, 0, 0] atol = 1e-8
    end

    @testset "Pair selection is proportional to kernel weight" begin
        function unequal_weights(x, y)
            dry = x[1] + y[1]
            return dry == 3 ? 4.0 : dry == 6 ? 1.0 : 0.0
        end
        wins = count(1:128) do seed
            simulate(unequal_weights; n = 3, seed)[1] == 3.0
        end
        @test abs(wins / 128 - 0.8) < 0.16
    end

    @testset "Full-state QNDF continues after the last collision" begin
        kernel = VariableRateTestKernel((x, y) -> 1.0)
        coag = NonCNMCCoagulationProcess(kernel, VariableRateDirect())
        jac = rhs_jac_prototype(3, 2)[1:6, 1:6]
        prob = ParticleProblem(particles, 1.0, identity, (growth, coag);
            rng = Xoshiro(42), tspan = (0, stop), jac_prototype = jac)
        sol = solve(prob, QNDF(); abstol = 1e-11, reltol = 1e-10, save_everystep = false)
        @test sol.retcode == ReturnCode.Success
        @test sol.prob.p.n_active == 1
        @test sol.t[2] ≈ threshold / 3 atol = 1e-8
        @test sol.u[end] ≈ [7, stop + sol.t[2] + sol.t[3], 0, 0, 0, 0] atol = 1e-8
    end

    @testset "Unsupported combinations" begin
        kernel = VariableRateTestKernel((x, y) -> 1.0)
        coag = NonCNMCCoagulationProcess(kernel, VariableRateDirect())
        emit = EmissionProcess(1.0, t -> SVector(1.0, 0.0))
        @test_throws ArgumentError ParticleProblem(particles, 1.0, identity, (coag, emit))
        @test_throws ArgumentError ParticleProblem(particles, 1.0, identity, (coag,);
            tspan = (10.0, 20.0))
        @test_throws ArgumentError ParticleProblem(particles, 1.0, identity, (coag,);
            n_sim = 2)
        @test_throws ArgumentError ParticleProblem(particles, 0.0, identity, (coag,))
        @test_throws ArgumentError ParticleProblem(particles, 1.0, identity,
            (CoagulationProcess(kernel, VariableRateDirect()),))
        @test_throws ArgumentError solve_split(particles, 1.0, identity, (coag,), Tsit5();
            dt_split = 1.0, saveat = 1.0, record_func = identity)
        @test_throws DomainError simulate((x, y) -> -1.0)
        @test_throws DomainError simulate((x, y) -> NaN)
    end
end
