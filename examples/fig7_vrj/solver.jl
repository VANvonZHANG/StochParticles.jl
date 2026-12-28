using JumpProcesses
include("../simulate_activation_coagulation_comparison.jl")

function fig7_config(n = 1000, stop = 600.0; reltol = 1e-6, abstol = 1e-26)
    ActivationComparisonConfig(
        n_sim = n, tspan = (0.0, stop), reltol = reltol, abstol = abstol,
        aitken_concentration = 680e6, accumulation_concentration = 170e6, volume = n/850e6,
        bin_edges = collect(10.0 .^ range(-8.3; step = 0.04, length = 126)))
end

struct Transport{K, B, T}
    kernel::K
    brownian::Vector{B}
    ayala::Vector{T}
end

function Transport(kernel, particles)
    b = [StochParticles.brownian_particle(kernel.k1, x) for x in particles]
    a = [StochParticles.ayala_particle(kernel.k2, x) for x in particles]
    Transport(kernel, b, a)
end

function prepare!(pair::Transport, u, n)
    @inbounds for i in 1:n
        x = get_particle(u, i, Val(2))
        x[1] > 0 && x[2] >= 0 || error("invalid mass at rate evaluation: $x")
        pair.brownian[i] = StochParticles.brownian_particle(pair.kernel.k1, x)
        pair.ayala[i] = StochParticles.ayala_particle(pair.kernel.k2, x)
    end
end
@inline function weight(p::Transport, i, j)
    @inbounds StochParticles.brownian_pair(p.brownian[i], p.brownian[j]) +
              StochParticles.ayala_pair(p.kernel.k2, p.ayala[i], p.ayala[j])
end

function cloud_ode(cfg, particles)
    proc = H2OCondensationProcess(average_thermo(cfg), cfg.densities; h2o_idx = 2, w = 0.0)
    sys = ParticleSystem(Val(2), cfg.n_sim, cfg.volume, gas_fn(cfg))
    n = 2cfg.n_sim
    jac = rhs_jac_prototype(cfg.n_sim, 2)[1:n, 1:n]
    ODEProblem(ODEFunction(make_ode_func((proc,)); jac_prototype = jac),
        make_u0(particles), cfg.tspan, sys)
end
cloud_kernel(cfg) = make_kernel(cloud_params(cfg), cfg.epsilon, cfg.r_lambda, cfg.densities)
