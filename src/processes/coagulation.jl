# src/processes/coagulation.jl

# ---- Kernel implementations ----

using Random: randexp

"""
    compute_air_properties(T, p) -> NamedTuple

Compute air properties from temperature [K] and pressure [Pa].

References:
- Air density: ideal gas law (Jacobson 2005, Eq. 4.54)
- Viscosity: Sutherland formula (Jacobson 2005, Eq. 4.48)
- Mean free path: kinetic theory derivation
"""
function compute_air_properties(T::Float64, p::Float64)
    T > 0 || throw(DomainError(T, "temperature must be positive"))
    p > 0 || throw(DomainError(p, "pressure must be positive"))

    M_air = 0.0289647       # kg/mol, molar mass of dry air
    R_univ = 8.314462618   # J/(mol*K), universal gas constant
    N_A = 6.02214076e23    # mol^-1, Avogadro's number
    kb = 1.380649e-23      # J/K, Boltzmann constant

    rho_air = p * M_air / (R_univ * T)
    mu_f = 1.8325e-5 * (416.16 / (T + 120.0)) * (T / 296.16)^1.5
    nu_f = mu_f / rho_air
    gasspeed = sqrt((8.0 * kb * T * N_A) / (pi * M_air))
    gasfreepath = 2.0 * nu_f / gasspeed

    return (rho_air = rho_air, mu_f = mu_f, nu_f = nu_f,
        gasspeed = gasspeed, gasfreepath = gasfreepath)
end

"""
    BrownianKernel{A} <: CoagulationKernel

Full transition-regime Brownian diffusion coagulation kernel
(Jacobson 2005, Eq. 15.33). Covers 1 nm – 100 um spherical particles
via Cunningham slip correction and delta-correction.

# Fields
- `T::Float64` — temperature [K]
- `p::Float64` — pressure [Pa]
- `rho_air::Float64` — air density [kg/m³]
- `mu_f::Float64` — dynamic viscosity of carrier fluid [Pa·s]
- `nu_f::Float64` — kinematic viscosity [m²/s]
- `gasspeed::Float64` — mean molecular speed [m/s]
- `gasfreepath::Float64` — mean free path [m]
- `densities::SVector{A, Float64}` — per-species densities [kg/m³]
- `kb::Float64` — Boltzmann constant
"""
struct BrownianKernel{A} <: CoagulationKernel{A}
    T::Float64
    p::Float64
    rho_air::Float64
    mu_f::Float64
    nu_f::Float64
    gasspeed::Float64
    gasfreepath::Float64
    densities::SVector{A, Float64}
    kb::Float64
end

function BrownianKernel(T::Float64, p::Float64, densities::SVector{A, Float64}) where {A}
    BrownianKernel{A}(T, p, compute_air_properties(T, p)..., densities, 1.380649e-23)
end

"""
    CompositeKernel{A, K1, K2} <: CoagulationKernel

Sum of two kernels: K(μ_i, μ_j) = K1(μ_i, μ_j) + K2(μ_i, μ_j).
"""
struct CompositeKernel{A, K1 <: CoagulationKernel{A}, K2 <: CoagulationKernel{A}} <:
       CoagulationKernel{A}
    k1::K1
    k2::K2
end

function CompositeKernel(k1::BrownianKernel{A}, k2::BrownianKernel{A}) where {A}
    CompositeKernel{A, BrownianKernel{A}, BrownianKernel{A}}(k1, k2)
end

# ---- Kernel evaluation ----

function particle_diameter(μ::SVector{A, Float64}, densities::SVector{A, Float64}) where {A}
    V_p = sum(μ[k] / densities[k] for k in 1:A)
    return (6.0 * V_p / π)^(1.0 / 3.0)
end

"""
    terminal_velocity_stokes(a, rho_p, rho_f, mu_f, g) -> Float64

Stokes terminal settling velocity for a spherical particle [m/s].
Formula: v_g = 2 ρ_p g a² (1 - ρ_f/ρ_p) / (9 μ_f)
"""
function terminal_velocity_stokes(
        a::Float64, rho_p::Float64, rho_f::Float64, mu_f::Float64, g::Float64)
    return 2.0 * rho_p * g * a^2 * (1.0 - rho_f / rho_p) / (9.0 * mu_f)
end

"""
    terminal_velocity_nld(a, rho_p, rho_f, mu_f, g, nu) -> Float64

Terminal speed with implicit Schiller–Naumann drag (Ayala et al. 2008,
Part II, Eq. 91). Solve v (1 + 0.15 (2a |v| / ν)^0.687) = v_Stokes.
"""
function terminal_velocity_nld(a, rho_p, rho_f, mu_f, g, nu)
    stokes = terminal_velocity_stokes(a, rho_p, rho_f, mu_f, g)
    correction = 0.15 * (2a * abs(stokes) / nu)^0.687
    ratio = inv(1 + correction)
    for _ in 1:16
        drag = correction * ratio^0.687
        step = (ratio * (1 + drag) - 1) / (1 + 1.687 * drag)
        ratio -= step
        abs(step) <= 4eps(Float64) * ratio && break
    end
    return stokes * ratio
end

"""
    GravitationalKernel{A} <: CoagulationKernel

Geometric collision kernel due to differential gravitational settling.

K_grav = π (a_i + a_j)² |v_i - v_j|

# Fields
- `mu_f::Float64` — dynamic viscosity [Pa·s]
- `rho_f::Float64` — air density [kg/m³]
- `rho_p::Float64` — particle density [kg/m³]
- `g::Float64` — gravity [m/s²]
- `densities::SVector{A, Float64}` — per-species densities [kg/m³]
"""
struct GravitationalKernel{A} <: CoagulationKernel{A}
    mu_f::Float64
    rho_f::Float64
    rho_p::Float64
    g::Float64
    densities::SVector{A, Float64}
end

function CompositeKernel(k1::GravitationalKernel{A}, k2::GravitationalKernel{A}) where {A}
    CompositeKernel{A, GravitationalKernel{A}, GravitationalKernel{A}}(k1, k2)
end

function (kernel::GravitationalKernel{A})(μ_i::SVector{A, Float64}, μ_j::SVector{
        A, Float64}) where {A}
    a_i = particle_diameter(μ_i, kernel.densities) / 2.0
    a_j = particle_diameter(μ_j, kernel.densities) / 2.0
    if a_i <= 0.0 || a_j <= 0.0
        return 0.0
    end
    nu = kernel.mu_f / kernel.rho_f
    v_i = terminal_velocity_nld(a_i, kernel.rho_p, kernel.rho_f, kernel.mu_f, kernel.g, nu)
    v_j = terminal_velocity_nld(a_j, kernel.rho_p, kernel.rho_f, kernel.mu_f, kernel.g, nu)
    R = a_i + a_j
    return π * R^2 * abs(v_i - v_j)
end

# ---- Ayala turbulent kernel helpers ----

"""
    AyalaFlowParams

Pre-computed turbulence flow scales for Ayala 2008 parameterization.
All fields are Float64 in SI units.
"""
struct AyalaFlowParams
    tau_k::Float64    # Kolmogorov time scale [s]
    eta::Float64      # Kolmogorov length scale [m]
    v_k::Float64      # Kolmogorov velocity scale [m/s]
    u_prime::Float64  # RMS velocity fluctuation [m/s]
    T_L::Float64      # Lagrangian integral time scale [s]
    L_e::Float64      # Eulerian integral length scale [m]
    lambda::Float64   # Taylor microscale [m]
    tau_T::Float64    # Turbulence time scale [s]
    a_0::Float64      # Low-Reynolds parameter
    R_lambda::Float64 # Taylor microscale Reynolds number (passed through)
    g::Float64        # gravity [m/s²] (passed through)
end

"""
    compute_flow_params(epsilon, R_lambda, nu, g) -> AyalaFlowParams

Compute turbulence scales following Ayala 2008 Part 2, Table 2.
"""
function compute_flow_params(epsilon::Float64, R_lambda::Float64, nu::Float64, g::Float64)
    tau_k = sqrt(nu / epsilon)
    eta = (nu^3 / epsilon)^(1.0 / 4.0)
    v_k = (nu * epsilon)^(1.0 / 4.0)
    u_prime = sqrt(R_lambda) * v_k / 15.0^(1.0 / 4.0)
    T_L = u_prime^2 / epsilon
    L_e = 0.5 * u_prime^3 / epsilon
    lambda = u_prime * sqrt(15.0 * nu / epsilon)
    a_0 = (11.0 + 7.0 * R_lambda) / (205.0 + R_lambda)
    tau_T = sqrt(2.0 * R_lambda / (sqrt(15.0) * a_0)) * tau_k
    return AyalaFlowParams(
        tau_k, eta, v_k, u_prime, T_L, L_e, lambda, tau_T, a_0, R_lambda, g)
end

# Signed exponential modes of the two-scale correlation (Eqs. 57, 58, 63).
# The negative discriminant gives the real damped sinusoid via conjugate poles.
function correlation_modes(scale, ratio_squared)
    discriminant = 1 - 2ratio_squared
    # At a repeated pole, evaluate the continuous limit from the conjugate side.
    # This perturbation of the squared scale ratio is below 1e-13.
    root = if abs(discriminant) < 1e-13
        complex(0.0, sqrt(1e-13))
    elseif discriminant < 0
        sqrt(complex(discriminant))
    else
        sqrt(discriminant)
    end
    plus = 1 + root
    minus = 2ratio_squared / plus
    return ((weight = plus / (2root), rate = 2 / (plus * scale)),
        (weight = -minus / (2root), rate = 2 / (minus * scale)))
end

function covariance_modes(time, space)
    # When just the spatial poles are conjugate, their contributions are
    # conjugate as well. Taking twice the real part halves pair evaluations.
    if first(time).rate isa Real && !(first(space).rate isa Real)
        return map(
            t -> (weight = 2t.weight * first(space).weight,
                time = t.rate, space = first(space).rate), time)
    end
    return Tuple((weight = t.weight * x.weight, time = t.rate, space = x.rate)
    for t in time for x in space)
end

# 1-f(R), with the exact Taylor-scale curvature preserved for tiny particles.
function contact_decorrelation(R, fp, space)
    x = R / fp.lambda
    if maximum(m -> abs(m.rate), space) * R < 0.01
        z = fp.L_e * R / fp.lambda^2
        return 0.5x^2 * (1 - z/3 + (z^2 - x^2)/12 -
                         z * (z^2 - 2x^2)/60)
    end
    return -sum(m -> real(m.weight * expm1(-R * m.rate)), space)
end

function brownian_particle(k::BrownianKernel{A}, mass::SVector{A, Float64}) where {A}
    volume = sum(mass ./ k.densities)
    radius = cbrt(3volume / (4pi))
    radius <= 0 && return (radius = 0.0, diffus = 0.0, delta2 = 0.0, speed2 = 0.0)
    kn = k.gasfreepath / radius
    slip = 1 + kn * (1.249 + 0.42 * exp(-0.87 / kn))
    diffus = k.kb * k.T * slip / (6pi * radius * k.mu_f)
    speed2 = 8k.kb * k.T / (pi * sum(mass))
    path = 8diffus / (pi * sqrt(speed2))
    delta = ((2radius + path)^3 - (4radius^2 + path^2)^1.5) /
            (6radius * path) - 2radius
    return (radius = radius, diffus = diffus, delta2 = delta^2, speed2 = speed2)
end

@inline function brownian_pair(i, j)
    (i.radius <= 0 || j.radius <= 0) && return 0.0
    R = i.radius + j.radius
    D = i.diffus + j.diffus
    return 4pi * R * D / (R / (R + sqrt(i.delta2 + j.delta2)) +
            4D / (R * sqrt(i.speed2 + j.speed2)))
end

function (k::BrownianKernel{A})(i::SVector{A, Float64}, j::SVector{A, Float64}) where {A}
    return brownian_pair(brownian_particle(k, i), brownian_particle(k, j))
end

function (kernel::CompositeKernel{A})(μ_i::SVector{A, Float64}, μ_j::SVector{
        A, Float64}) where {A}
    return kernel.k1(μ_i, μ_j) + kernel.k2(μ_i, μ_j)
end

"""
    f_ayala(b) -> Float64

Auxiliary function for folded-normal mean (Ayala 2008 Part 2, Eq. 80).
f(b) = 0.5 √π (b + 0.5/b) erf(b) + 0.5 exp(-b²)
"""
function f_ayala(b::Float64)
    if b < 1e-8
        # Series expansion for small b: f(b) ≈ 1 + b²/3 + O(b⁴)
        return 1.0 + b^2 / 3.0
    end
    return 0.5 * sqrt(π) * (b + 0.5 / b) * erf(b) + 0.5 * exp(-b^2)
end

"""
    AyalaTurbulentKernel{A} <: CoagulationKernel

Turbulence-enhanced geometric collision kernel following Ayala et al. (2008).

Γ = 2π R² ⟨|w_r|⟩ g₁₂

# Fields
- `epsilon::Float64` — turbulent dissipation rate [m²/s³]
- `R_lambda::Float64` — Taylor microscale Reynolds number
- `nu::Float64` — kinematic viscosity [m²/s]
- `rho_f::Float64` — air density [kg/m³]
- `rho_p::Float64` — particle (water) density [kg/m³]
- `g::Float64` — gravity [m/s²]
- `densities::SVector{A, Float64}` — per-species densities [kg/m³]
"""
struct AyalaTurbulentKernel{A, F} <: CoagulationKernel{A}
    epsilon::Float64
    R_lambda::Float64
    nu::Float64
    rho_f::Float64
    rho_p::Float64
    g::Float64
    densities::SVector{A, Float64}
    flow::F
end

function AyalaTurbulentKernel(epsilon, R_lambda, nu, rho_f, rho_p, g,
        densities::SVector{A, Float64}) where {A}
    epsilon, R_lambda, nu, rho_f, rho_p,
    g = Float64.((epsilon, R_lambda, nu, rho_f, rho_p, g))
    epsilon >= 0 || throw(DomainError(epsilon, "epsilon must be nonnegative"))
    R_lambda > 0 || throw(DomainError(R_lambda, "R_lambda must be positive"))
    flow = if epsilon == 0
        nothing
    else
        g > 0 || throw(DomainError(g, "Ayala RDF requires sedimenting particles (g > 0)"))
        fp = compute_flow_params(epsilon, R_lambda, nu, g)
        time = correlation_modes(fp.T_L, (fp.tau_T / fp.T_L)^2)
        space = correlation_modes(fp.L_e, 2(fp.lambda / fp.L_e)^2)
        modes = covariance_modes(time, space)
        gravity_ratio = g * fp.tau_k / fp.v_k
        cscale = gravity_ratio^(-0.1886 * exp(20.306 / R_lambda))
        isfinite(cscale) ||
            throw(DomainError(R_lambda, "nonfinite Ayala radial distribution scale"))
        rcscale = fp.eta^2 * 20.115 * sqrt((fp.a_0 + pi/8 * gravity_ratio^2) / R_lambda)
        (; fp, space, modes, cscale, rcscale)
    end
    return AyalaTurbulentKernel{A, typeof(flow)}(epsilon, R_lambda, nu,
        rho_f, rho_p, g, densities, flow)
end

function AyalaTurbulentKernel{A}(epsilon, R_lambda, nu, rho_f, rho_p, g,
        densities::SVector{A, Float64}) where {A}
    return AyalaTurbulentKernel(epsilon, R_lambda, nu, rho_f, rho_p, g, densities)
end

"""Construct the still-air kernel with the identical settling parameters."""
function GravitationalKernel(k::AyalaTurbulentKernel)
    return GravitationalKernel(k.nu * k.rho_f, k.rho_f, k.rho_p, k.g, k.densities)
end

# Eq. 73 and 78, normalized by u'^2. Save the exponential integrals used
# again in the two-particle covariance.
@inline function single_velocity_mode(m, tau, speed)
    h = inv(1 + tau * (m.time + speed * m.space))
    d = 0.5 * speed * tau * m.space * h
    return (; h, d, variance = real(m.weight * h * (1 - d)))
end

function ayala_particle(k::AyalaTurbulentKernel{A}, mass::SVector{A, Float64}) where {A}
    radius = particle_diameter(mass, k.densities) / 2
    mu = k.rho_f * k.nu
    velocity = terminal_velocity_nld(radius, k.rho_p, k.rho_f, mu, k.g, k.nu)
    # Response uses particle inertia; terminal speed additionally includes buoyancy.
    tau = (2k.rho_p * radius^2 / (9mu)) /
          (1 + 0.15 * (2radius * abs(velocity) / k.nu)^0.687)
    k.flow === nothing && return (; radius, tau, velocity)
    modes = map(m -> single_velocity_mode(m, tau, abs(velocity)), k.flow.modes)
    variance = sum(m -> m.variance, modes)
    st = tau / k.flow.fp.tau_k
    c1 = k.flow.cscale * max(0.0, st * evalpoly(st, (5.3406, -4.2942, 1.5275, -0.1988)))
    return (; radius, tau, velocity, modes, variance, st, c1)
end

@inline function gravity_pair(i, j)
    (i.radius <= 0 || j.radius <= 0) && return 0.0
    return pi * (i.radius + j.radius)^2 * abs(i.velocity - j.velocity)
end

# Eq. 72 integrated exactly for one time/space exponential. In the quadrant
# of look-back times (x,y), the rays x=y and x=q*y, q=v2/v1 ≤ 1, split the
# absolute values |x-y| and |v1*x-v2*y| into three linear regions. Along each
# bounding ray the exponential and its first moment integrate analytically.
# This form includes the corrigendum's (v1-v2)/φ and has no equal-speed pole.
@inline function cross_velocity_mode(m, i, j, im, jm, q)
    speed_diff = abs(i.velocity - j.velocity)
    diagonal = inv(inv(i.tau) + inv(j.tau) + speed_diff * m.space)
    equal_position = inv(q / i.tau + inv(j.tau) + (1 - q) * m.time)
    moment = 0.5 * speed_diff * m.space * diagonal
    sector1 = (diagonal / j.tau) * im.h * (1 - im.d - moment)
    sector2 = (1 - q) * (diagonal / i.tau) * (equal_position / j.tau) * (1 - moment)
    sector3 = q * (equal_position / i.tau) * jm.h * (1 - jm.d)
    return real(m.weight * (sector1 + sector2 + sector3))
end

@inline function ayala_pair(k::AyalaTurbulentKernel, p1, p2)
    (p1.radius <= 0 || p2.radius <= 0) && return 0.0
    k.flow === nothing && return gravity_pair(p1, p2)
    i, j = abs(p1.velocity) >= abs(p2.velocity) ? (p1, p2) : (p2, p1)
    R = i.radius + j.radius
    flow = k.flow
    fp = flow.fp
    covariance = if i.tau == j.tau && i.velocity == j.velocity
        i.variance
    else
        q = iszero(i.velocity) ? 1.0 : abs(j.velocity / i.velocity)
        sum(map((m, im, jm) -> cross_velocity_mode(m, i, j, im, jm, q),
            flow.modes, i.modes, j.modes))
    end
    variance = max(0.0, (i.variance - covariance) + (j.variance - covariance)) +
               2covariance * contact_decorrelation(R, fp, flow.space)
    sigma = fp.u_prime * sqrt(max(0.0, variance))
    speed_diff = abs(i.velocity - j.velocity)
    wr = sigma == 0 ? speed_diff / 2 :
         sqrt(2/pi) * sigma * f_ayala(speed_diff / (sqrt(2) * sigma))
    rc2 = flow.rcscale * abs(i.st - j.st)
    c1 = i.st >= j.st ? i.c1 : j.c1
    rdf = ((fp.eta^2 + rc2) / (R^2 + rc2))^(c1 / 2)
    rate = 2pi * R^2 * wr * rdf
    isfinite(rate) ||
        throw(DomainError((i.radius, j.radius, k.R_lambda), "nonfinite Ayala collision kernel"))
    return rate
end

function (k::AyalaTurbulentKernel{A})(i::SVector{A, Float64}, j::SVector{
        A, Float64}) where {A}
    return ayala_pair(k, ayala_particle(k, i), ayala_particle(k, j))
end

# ---- Atmospheric parameters and kernel factory ----

"""
    AtmosphericParameters

Container for consistent fluid and environmental parameters used
across all coagulation kernels.

# Fields
- `T::Float64` — temperature [K]
- `p::Float64` — pressure [Pa]
- `rho_f::Float64` — air density [kg/m³]
- `mu_f::Float64` — dynamic viscosity [Pa·s]
- `nu::Float64` — kinematic viscosity [m²/s]
- `rho_p::Float64` — particle density [kg/m³]
- `g::Float64` — gravity [m/s²]
"""
struct AtmosphericParameters
    T::Float64
    p::Float64
    rho_f::Float64
    mu_f::Float64
    nu::Float64
    rho_p::Float64
    g::Float64
end

"""
    AtmosphericParameters(T, p; rho_f=1.225, mu_f=1.81e-5, nu=1.48e-5, rho_p=1000.0, g=9.81)

Convenience constructor with standard atmospheric defaults.
"""
function AtmosphericParameters(T::Float64, p::Float64;
        rho_f::Float64 = 1.225,
        mu_f::Float64 = 1.81e-5,
        nu::Float64 = 1.48e-5,
        rho_p::Float64 = 1000.0,
        g::Float64 = 9.81)
    return AtmosphericParameters(T, p, rho_f, mu_f, nu, rho_p, g)
end

"""
    make_kernel(params, epsilon, R_lambda, densities) -> CompositeKernel

Create the Brownian + complete Ayala kernel. The Ayala term includes differential
settling. Its still-air baseline is available through `gravity_pair`.
"""
function make_kernel(params::AtmosphericParameters, epsilon::Float64, R_lambda::Float64,
        densities::SVector{A, Float64}) where {A}
    K_brown = BrownianKernel(params.T, params.p, densities)
    K_turb = AyalaTurbulentKernel(
        epsilon, R_lambda, params.nu, params.rho_f, params.rho_p, params.g, densities)
    return CompositeKernel(K_brown, K_turb)
end

# ---- Sampling strategy implementations ----

"""
    GlobalMajorant <: CoagulationSampling

Use a single global upper bound K_max over all particle pairs.
Simple but can have low acceptance rate for broad size distributions.
"""
struct GlobalMajorant <: CoagulationSampling end

"""
    VariableRateDirect()

Use `NonCNMCCoagulationProcess(kernel, VariableRateDirect())` when continuous
growth changes collision rates. `ParticleProblem` integrates the total rate
with `VR_Direct()` and draws one unordered pair at each event. The volume
stays fixed. This strategy requires a zero start time and no other jumps.
"""
struct VariableRateDirect <: CoagulationSampling end

"""
    compute_majorant(sampling, kernel, u, sys) -> Float64

Compute the majorant kernel value K_max ≥ K(μ_i, μ_j) for all active pairs.
"""
function compute_majorant(
        sampling::GlobalMajorant, kernel, u::Vector{Float64}, sys::ParticleSystem{A}) where {A}
    K_max = 0.0
    for i in 1:(sys.n_active)
        μ_i = get_particle(u, i, Val(A))
        for j in (i + 1):(sys.n_active)
            μ_j = get_particle(u, j, Val(A))
            K_max = max(K_max, kernel(μ_i, μ_j))
        end
    end
    return K_max
end

"""
    LocalMajorant() <: CoagulationSampling

Per-particle exact local majorant sampling for frozen-state sub-steps
(operator splitting). Bounds `K_i^max = max_{j != i} K(i, j)` are rebuilt
exactly at each sub-step and maintained incrementally per accepted event.
Use via `step_coagulation!` / `solve_split`.
"""
struct LocalMajorant <: CoagulationSampling end

"""
    local_majorant_bounds(kernel, u, sys) -> Vector{Float64}

Per-particle exact kernel maxima `K_i^max = max_{j != i} K(mu_i, mu_j) >= 0`
over the currently active particles. O(N^2) kernel evaluations, exploiting
kernel symmetry.
"""
function local_majorant_bounds(kernel, u::Vector{Float64}, sys::ParticleSystem{A}) where {A}
    n = sys.n_active
    A_val = Val(A)
    particles = [get_particle(u, i, A_val) for i in 1:n]
    bounds = zeros(n)
    for i in 1:(n - 1)
        for j in (i + 1):n
            K = max(kernel(particles[i], particles[j]), 0.0)
            K > bounds[i] && (bounds[i] = K)
            K > bounds[j] && (bounds[j] = K)
        end
    end
    return bounds
end

"""
    refresh_local_bounds!(kernel, u, sys, bounds, process, i, j)

Restore the invariant `bounds[k] >= max_j K(k, j)` after a merge of `i` and
`j` (call AFTER the merge was applied). Only the merged particle's row, the
merged particle's column, and the slot reshuffled by the swap/clone can
change; bounds are raised, never lowered.
"""
function refresh_local_bounds!(
        kernel, u, sys::ParticleSystem{A}, bounds, process, i, j) where {A}
    n = sys.n_active
    # Swap-delete moved the merged last particle into j and cleared i.
    if i > n
        i, j = j, i
    end
    A_val = Val(A)
    μ_i = get_particle(u, i, A_val)
    b_i = 0.0
    for k in 1:n
        k == i && continue
        b_i = max(b_i, kernel(μ_i, get_particle(u, k, A_val)))
    end
    bounds[i] = max(bounds[i], b_i)
    for k in 1:n
        k == i && continue
        K_ki = kernel(get_particle(u, k, A_val), μ_i)
        K_ki > bounds[k] && (bounds[k] = K_ki)
    end
    if process isa CoagulationProcess
        # CNMC cloned a particle into the vacated slot: recompute its row exactly.
        if j <= n
            μ_j = get_particle(u, j, A_val)
            b_j = 0.0
            for k in 1:n
                k == j && continue
                b_j = max(b_j, kernel(μ_j, get_particle(u, k, A_val)))
            end
            bounds[j] = max(bounds[j], b_j)
        end
    elseif j <= n
        # NonCNMC swap-delete: the last active particle moved into slot j.
        bounds[j] = max(bounds[j], bounds[n + 1])
    end
    return nothing
end

"""
    step_coagulation!(u, sys, process, dt) -> Int

Advance the frozen-state coagulation SSA for `process` by `dt` simulated
seconds, treating all particle states as constant between events (operator
splitting). Per-particle bounds `K_i^max = max_{j != i} K(i, j)` are rebuilt
exactly at entry and maintained incrementally per accepted event
(`refresh_local_bounds!`). The inflated total rate is
`sum_i K_i^max * (n - 1) / (2V)`; `i` is drawn proportional to `K_i^max`,
`j` uniformly among the other active particles, and the proposal is accepted
with probability `K_ij / K_i^max`, giving an effective unordered-pair rate of
exactly `K_ij / V`. Mutates `u` and `sys` (`n_active`, and `volume` under the
CNMC merge policy); returns the number of accepted events.
"""
function step_coagulation!(u::Vector{Float64}, sys::ParticleSystem{A},
        process, dt::Real) where {A}
    process.sampling isa VariableRateDirect &&
        throw(ArgumentError("VariableRateDirect requires continuous ParticleProblem integration"))
    sys.n_active < 2 && return 0
    kernel = process.kernel
    bounds = local_majorant_bounds(kernel, u, sys)
    A_val = Val(A)
    t = 0.0
    events = 0
    while sys.n_active >= 2
        n = sys.n_active
        B = sum(bounds[1:n])
        Λ = B * (n - 1) / (2 * sys.volume)
        Λ <= 0.0 && break
        t += randexp() / Λ
        t >= dt && break
        c = cumsum(bounds[1:n])
        i = searchsortedfirst(c, rand() * B)
        j = rand(1:(n - 1))
        j >= i && (j += 1)
        K_ij = kernel(get_particle(u, i, A_val), get_particle(u, j, A_val))
        if K_ij > 0.0 && rand() * bounds[i] <= K_ij
            apply_coagulation_merge!(u, sys, A_val, process, i, j)
            refresh_local_bounds!(kernel, u, sys, bounds, process, i, j)
            events += 1
        end
    end
    return events
end

"""
    majorant_rate(sampling, kernel, u, sys) -> Float64

Compute the total coagulation event rate using the majorant method:
    Λ = (K_max / V) × N × (N-1) / 2
"""
function majorant_rate(sampling, kernel, u, sys)
    K_max = compute_majorant(sampling, kernel, u, sys)
    N = sys.n_active
    return K_max / sys.volume * N * (N - 1) / 2
end

# ---- Coagulation Process ----

"""
    CoagulationProcess{K, S} <: PhysicsProcess

Stochastic coagulation process that merges particle pairs via Majorant/Null-event sampling.

# Fields
- `kernel::K` — coagulation rate kernel (e.g. `BrownianKernel`)
- `sampling::S` — pair-selection strategy (e.g. `GlobalMajorant`)
"""
struct CoagulationProcess{K <: CoagulationKernel{<:Any}, S <: CoagulationSampling} <:
       PhysicsProcess
    kernel::K
    sampling::S
end

provides_drift(::CoagulationProcess) = false

"""
    NonCNMCCoagulationProcess{K, S} <: PhysicsProcess

Stochastic coagulation process without constant-number Monte Carlo resampling.
Accepted events merge two particles and remove one active particle, leaving the
computational volume unchanged.
"""
struct NonCNMCCoagulationProcess{K <: CoagulationKernel{<:Any}, S <: CoagulationSampling} <:
       PhysicsProcess
    kernel::K
    sampling::S
end

provides_drift(::NonCNMCCoagulationProcess) = false

function non_cnmc_coagulate!(
        u::Vector{Float64}, sys::ParticleSystem{A}, ::Val{A}, i::Int, j::Int) where {A}
    A_val = Val(A)
    μ_i = get_particle(u, i, A_val)
    μ_j = get_particle(u, j, A_val)
    set_particle!(u, i, A_val, μ_i + μ_j)
    if j < sys.n_active
        μ_last = get_particle(u, sys.n_active, A_val)
        set_particle!(u, j, A_val, μ_last)
    end
    zero_μ = zero(μ_i)
    set_particle!(u, sys.n_active, A_val, zero_μ)
    sys.n_active -= 1
    return nothing
end

"""
    make_coagulation_jump(kernel, sampling) -> ConstantRateJump

Create a SciML ConstantRateJump for the coagulation process using
the Majorant/Null-event method.
"""
function make_coagulation_jump(kernel, sampling)
    sampling isa VariableRateDirect &&
        throw(ArgumentError("VariableRateDirect requires NonCNMCCoagulationProcess"))
    rate = (u, p, t) -> begin
        if p.n_active < 2
            return 0.0
        end
        K_max = compute_majorant(sampling, kernel, u, p)
        p._cached_majorant = K_max
        return K_max / p.volume * p.n_active * (p.n_active - 1) / 2
    end

    affect! = (integrator) -> begin
        u = integrator.u
        p = integrator.p
        N = p.n_active
        if N < 2
            return nothing
        end

        # Select random pair
        i = rand(1:N)
        j = rand(1:(N - 1))
        j = j >= i ? j + 1 : j

        A_val = species_val(p)
        μ_i = get_particle(u, i, A_val)
        μ_j = get_particle(u, j, A_val)

        # Accept/reject using cached K_max from rate evaluation
        K_actual = kernel(μ_i, μ_j)
        K_max = p._cached_majorant
        if K_max > 0 && rand() < K_actual / K_max
            cnmc_coagulate!(u, p, A_val, i, j)
        end
        nothing
    end

    return ConstantRateJump(rate, affect!)
end

"""
    make_non_cnmc_coagulation_jump(kernel, sampling) -> ConstantRateJump
    make_non_cnmc_coagulation_jump(kernel, VariableRateDirect(); rng) -> VariableRateJump

Create a coagulation jump without CNMC cloning or volume rescaling.
With `VariableRateDirect()`, use `ParticleProblem` to select `VR_Direct()`
and share the clock's random number generator with the pair sampler.
"""
function make_non_cnmc_coagulation_jump(kernel, sampling)
    rate = (u, p, t) -> begin
        if p.n_active < 2
            return 0.0
        end
        K_max = compute_majorant(sampling, kernel, u, p)
        p._cached_majorant = K_max
        return K_max / p.volume * p.n_active * (p.n_active - 1) / 2
    end

    affect! = (integrator) -> begin
        u = integrator.u
        p = integrator.p
        N = p.n_active
        if N < 2
            return nothing
        end

        i = rand(1:N)
        j = rand(1:(N - 1))
        j = j >= i ? j + 1 : j

        A_val = species_val(p)
        μ_i = get_particle(u, i, A_val)
        μ_j = get_particle(u, j, A_val)

        K_actual = kernel(μ_i, μ_j)
        K_max = p._cached_majorant
        if K_max > 0 && rand() < K_actual / K_max
            non_cnmc_coagulate!(u, p, A_val, i, j)
        end
        return nothing
    end

    return ConstantRateJump(rate, affect!)
end

"""Packed index of the unordered pair (i, j), for distinct positive indices."""
@inline function upper_pair_index(i, j)
    a, b = minmax(i, j)
    return (b - 1) * (b - 2) ÷ 2 + a
end

# Return both the selected bin and the offset inside it. Skip zero-mass
# bins even at the lower boundary and never fall back to a zero-weight pair.
@inline function _weighted_bin(indices, weight, target, scale)
    last_positive = 0
    for k in indices
        w = weight(k)
        isfinite(w) && w >= 0 || throw(DomainError(w, "invalid sampling weight"))
        w == 0 && continue
        target < w && return k, target
        target -= w
        last_positive = k
    end
    # Row sums and individual subtractions can differ by a few ulps.
    if last_positive > 0 && target <= 8 * length(indices) * eps(scale)
        return last_positive, prevfloat(float(weight(last_positive)))
    end
    error("weights do not cover the sampling threshold")
end

"""
    sample_upper_pair(rng, n, total, row_weight, pair_weight)

Draw one unordered pair i < j with probability K[i,j] / total. The functions
row_weight(i) and pair_weight(i,j) must refer to the same state and return
the sum over j > i and the individual kernel weight, respectively. Reuse the
offset within the selected row so only one uniform variate is needed.
"""
function sample_upper_pair(rng, n, total, row_weight, pair_weight)
    n >= 2 || throw(ArgumentError("pair selection needs at least two particles"))
    isfinite(total) && total > 0 || throw(DomainError(total, "invalid kernel sum"))
    scale = float(total)
    target = min(rand(rng) * scale, prevfloat(scale))
    i, offset = _weighted_bin(1:(n - 1), row_weight, target, scale)
    j, _ = _weighted_bin((i + 1):n, j -> pair_weight(i, j), offset, scale)
    return i, j
end

# Prepare single-particle properties once per state, including the left
# limit of an event. The resulting evaluator is valid only at that state.
function variable_rate_pair_weight(kernel, u, p)
    A = species_val(p)
    return (i, j) -> kernel(get_particle(u, i, A), get_particle(u, j, A))
end

@inline function _checked_pair_weight(weight, i, j)
    k = weight(i, j)
    isfinite(k) && k >= 0 ||
        throw(DomainError(k, "invalid coagulation kernel for pair ($i, $j)"))
    return k
end

function make_non_cnmc_coagulation_jump(kernel, ::VariableRateDirect;
        rng = Random.default_rng())
    function rate(u, p, t)
        weight = variable_rate_pair_weight(kernel, u, p)
        n = p.n_active
        total = 0.0
        # Preserve the original quadrature summation order.
        for i in 1:(n - 1), j in (i + 1):n

            total += _checked_pair_weight(weight, i, j)
        end
        λ = total / p.volume
        isfinite(λ) || throw(DomainError(λ, "nonfinite coagulation rate"))
        return λ
    end

    function affect!(integrator)
        u, p = integrator.u, integrator.p
        n = p.n_active
        weight = variable_rate_pair_weight(kernel, u, p)
        rows = zeros(n - 1)
        for i in eachindex(rows)
            for j in (i + 1):n
                rows[i] += _checked_pair_weight(weight, i, j)
            end
        end
        i, j = sample_upper_pair(rng, n, sum(rows), i -> rows[i], weight)
        non_cnmc_coagulate!(u, p, species_val(p), i, j)
        u_modified!(integrator, true)
        return nothing
    end

    return VariableRateJump(rate, affect!)
end

function apply_coagulation_merge!(
        u, sys, ::Val{A}, process::CoagulationProcess, i, j) where {A}
    cnmc_coagulate!(u, sys, Val(A), i, j)
    return nothing
end

function apply_coagulation_merge!(
        u, sys, ::Val{A}, process::NonCNMCCoagulationProcess, i, j) where {A}
    non_cnmc_coagulate!(u, sys, Val(A), i, j)
    return nothing
end
