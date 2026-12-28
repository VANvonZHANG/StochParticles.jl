include("solver.jl")
using Serialization

# Per-replicate workspace, rebuilt at every quadrature node and event.
mutable struct CloudPairs{T} <: StochParticles.CoagulationKernel{2}
    transport::T
    seed::Int
    last_n::Int
end
(k::CloudPairs)(x, y) = k.transport.kernel(x, y)

function StochParticles.variable_rate_pair_weight(k::CloudPairs, u, p)
    n = p.n_active
    if n != k.last_n && n % 100 == 0
        println("seed=$(k.seed) active=$n at $(now())")
        flush(stdout)
    end
    k.last_n = n
    prepare!(k.transport, u, n)
    return (i, j) -> weight(k.transport, i, j)
end

function framework(cfg, particles, seed; prepared = true, endpoints = true, dtmax = 10.0)
    kernel = cloud_kernel(cfg)
    k = prepared ? CloudPairs(Transport(kernel, particles), seed, cfg.n_sim) : kernel
    drift = H2OCondensationProcess(average_thermo(cfg), cfg.densities; h2o_idx = 2, w = 0.0)
    coag = NonCNMCCoagulationProcess(k, VariableRateDirect())
    n = 2cfg.n_sim
    jac = rhs_jac_prototype(cfg.n_sim, 2)[1:n, 1:n]
    jp = ParticleProblem(particles, cfg.volume, gas_fn(cfg), (drift, coag);
        cfg.tspan, rng = Xoshiro(seed), jac_prototype = jac)
    cb = only(jp.jump_callback.continuous_callbacks)
    @assert isempty(jp.jump_callback.discrete_callbacks) &&
            Tuple(cb.save_positions)==(false, true)
    if endpoints
        # JumpProcesses 9.29 ignores jump.interp_points for VR_Direct.
        # Keep its clock, quadrature, initialization, root finder and effect.
        native = ContinuousCallback(cb.condition, cb.affect!; initialize = cb.initialize,
            save_positions = Tuple(cb.save_positions), abstol = cb.abstol, reltol = cb.reltol, interp_points = 0)
        jp.jump_callback = CallbackSet(native)
    end
    sol = solve(jp, QNDF(); alias_jump = true, cfg.abstol, cfg.reltol, dtmax,
        cfg.saveat, save_everystep = false)
    @assert sol.retcode == ReturnCode.Success && sol.t[end] == cfg.tspan[end]
    grid = collect(0.0:(cfg.saveat):cfg.tspan[end])
    u = Vector{Float64}[]
    counts = Int[]
    events = Float64[]
    dry = sum(first, particles)
    for (t, x) in zip(sol.t, sol.u)
        @assert all(isfinite, x) && minimum(x) >= 0
        @assert isapprox(sum(@view x[1:2:end]), dry; rtol = 1e-11)
        active = count(>(0), @view x[1:2:end])
        @assert all(iszero, @view x[(2active + 1):end])
        if active == cfg.n_sim - length(events) - 1
            push!(events, t)
        else
            @assert active == cfg.n_sim - length(events) && t == grid[length(u) + 1]
            push!(u, x)
            push!(counts, active)
        end
    end
    @assert length(grid)==length(u) && all(diff(events) .> 0)
    @assert length(events)==cfg.n_sim-jp.prob.p.n_active
    (; t = grid, u, counts, events, steps = sol.stats.naccept, rejected = sol.stats.nreject)
end

function check_framework()
    cfg = fig7_config(20, 200.0)
    particles = first(initial_activation_particles(cfg, cfg.initial_seed))
    seed = cfg.seed_base+1
    plain = framework(cfg, particles, seed; prepared = false, endpoints = false)
    prepared = framework(cfg, particles, seed; endpoints = false)
    result = framework(cfg, particles, seed)
    @assert !isempty(plain.events) && plain == prepared
    @assert plain.counts == result.counts
    @assert isapprox(plain.events, result.events; rtol = 1e-9)
    @assert all(isapprox(x, y; rtol = 1e-9) for (x, y) in zip(plain.u, result.u))
    println(
        "check: events=$(length(plain.events)), prepared identical, max event deviation=",
        maximum(abs.(plain.events-result.events)), ", max mass deviation=",
        maximum(maximum(abs.(x-y)) for (x, y) in zip(plain.u, result.u)))
end

function batch_framework(dest)
    cfg = fig7_config()
    particles = first(initial_activation_particles(cfg, cfg.initial_seed))
    println("Julia $VERSION threads=$(Threads.nthreads()) at $(now())")
    mkpath(dest)
    for m in (StochParticles, JumpProcesses, OrdinaryDiffEq, HDF5)
        println(nameof(m), " ", pkgversion(m))
    end
    flush(stdout)
    check_framework()
    println("Start batch at $(now())");
    flush(stdout)
    elapsed = @elapsed Threads.@threads :static for idx in 1:20
        path = joinpath(dest, "run$idx.jls")
        ispath(path) && error("refusing to overwrite $path")
        seed = cfg.seed_base+idx
        m = @timed framework(cfg, particles, seed)
        r = m.value
        info = (;
            seed, seconds = m.time, r.steps, r.rejected, events_count = length(r.events),
            retcode = "Success", method = "VariableRateDirect")
        mktempdir(dest) do tmp
            file = joinpath(tmp, "run.jls")
            serialize(file, (; r.t, r.u, r.counts, r.events, info))
            hardlink(file, path)
        end
        println("done $info at $(now())");
        flush(stdout)
    end
    @show elapsed Int(Sys.maxrss())
end
abspath(PROGRAM_FILE)==(@__FILE__) && batch_framework(only(ARGS))
