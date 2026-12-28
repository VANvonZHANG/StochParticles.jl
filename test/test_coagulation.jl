# test/test_coagulation.jl
using StochParticles
using Test
using StaticArrays

@testset "Coagulation Kernels" begin
    @testset "BrownianKernel" begin
        kernel = BrownianKernel(293.15, 101325.0, SVector(1000.0))  # single species, ρ=1000
        μ_i = SVector(1.0e-18)   # 1 attogram
        μ_j = SVector(1.0e-18)
        K = kernel(μ_i, μ_j)
        @test K > 0  # kernel must be positive
        # Symmetry
        @test kernel(μ_i, μ_j) ≈ kernel(μ_j, μ_i)
    end

    @testset "Brownian transport across aerosol and droplet radii" begin
        kernel = BrownianKernel(288.15, 80000.0, SVector(1000.0))
        mass(r_um) = SVector(4pi/3 * (r_um*1e-6)^3 * 1000.0)
        # Jacobson Eq. 15.33 independently evaluated with 70-decimal precision.
        for (r1,
            r2,
            expected) in ((0.005, 0.08, 4.9426050787368086e-14),
            (0.03, 10.0, 2.5656450052371215e-13),
            (10.0, 30.0, 7.941757152069486e-16),
            (100.0, 250.0, 7.24870622024412e-16))
            i, j = mass(r1), mass(r2)
            @test kernel(i, j) ≈ expected rtol=2e-11
            @test kernel(i, j) == StochParticles.brownian_pair(
                StochParticles.brownian_particle(kernel, i), StochParticles.brownian_particle(kernel, j))
        end
    end

    @testset "CompositeKernel" begin
        k1 = BrownianKernel(293.15, 101325.0, SVector(1000.0))
        k2 = BrownianKernel(293.15, 101325.0, SVector(1000.0))
        comp = CompositeKernel(k1, k2)
        μ = SVector(1.0e-18)
        @test comp(μ, μ) ≈ 2 * k1(μ, μ)  # sum of both kernels
    end

    @testset "compute_majorant" begin
        kernel = BrownianKernel(293.15, 101325.0, SVector(1000.0))
        particles = [SVector(1.0e-18), SVector(2.0e-18), SVector(3.0e-18)]
        u0 = make_u0(particles)
        sys = ParticleSystem(Val(1), 3, 1.0, t -> SVector(0.0))
        K_max = compute_majorant(GlobalMajorant(), kernel, u0, sys)
        # K_max must be >= every pair's actual kernel value
        for i in 1:3, j in (i + 1):3

            K_ij = kernel(get_particle(u0, i, Val(1)), get_particle(u0, j, Val(1)))
            @test K_max >= K_ij
        end
    end

    @testset "GravitationalKernel" begin
        kernel = GravitationalKernel(1.81e-5, 1.225, 1000.0, 9.81, SVector(1000.0))

        # Stagnant air limit: g = 0 -> K = 0
        kernel_zero_g = GravitationalKernel(1.81e-5, 1.225, 1000.0, 0.0, SVector(1000.0))
        μ = SVector(1.0e-15)  # ~12 μm droplet
        @test kernel_zero_g(μ, μ) == 0.0

        # Monodisperse case: identical sizes -> Δv = 0 -> K = 0
        @test kernel(μ, μ) == 0.0

        # Bidisperse case: different sizes -> K > 0
        μ_small = SVector(1.0e-15)   # ~12 μm
        μ_large = SVector(1.0e-12)   # ~124 μm
        K = kernel(μ_small, μ_large)
        @test K > 0.0

        # Symmetry
        @test kernel(μ_small, μ_large) ≈ kernel(μ_large, μ_small)

        # Type stability
        @test @inferred(kernel(μ_small, μ_large)) > 0.0
    end

    @testset "AyalaTurbulentKernel" begin
        kernel = AyalaTurbulentKernel(
            0.01, 50.0, 1.48e-5, 1.225, 1000.0, 9.81, SVector(1000.0))

        @test AyalaTurbulentKernel{1}(0.01, 50, 1.48e-5, 1.225, 1000, 9.81,
            SVector(1000.0)) isa AyalaTurbulentKernel{1}
        @test_throws MethodError AyalaTurbulentKernel{2}(
            0.01, 50, 1.48e-5, 1.225, 1000, 9.81,
            SVector(1000.0))
        # Negative dissipation is invalid. At zero dissipation only settling remains.
        @test_throws DomainError AyalaTurbulentKernel(
            -0.01, 50.0, 1.48e-5, 1.225, 1000.0, 9.81, SVector(1000.0))
        stagnant = AyalaTurbulentKernel(
            0.0, 50.0, 1.48e-5, 1.225, 1000.0, 9.81, SVector(1000.0))
        gravity = GravitationalKernel(stagnant)

        # Zero-size particles -> K = 0
        μ_zero = SVector(0.0)
        μ_nonzero = SVector(1.0e-12)
        @test kernel(μ_zero, μ_nonzero) == 0.0
        @test kernel(μ_nonzero, μ_zero) == 0.0

        # Monodisperse: same-size droplets have K > 0 (turbulence causes same-size collisions)
        μ_20um = SVector(4.0e-15)   # ~20 μm
        K_mono = kernel(μ_20um, μ_20um)
        @test K_mono > 0.0

        # Bidisperse: K > 0
        μ_10um = SVector(5.0e-16)   # ~10 μm
        K_bi = kernel(μ_10um, μ_20um)
        @test K_bi > 0.0
        @test stagnant(μ_10um, μ_20um) ≈ gravity(μ_10um, μ_20um) rtol=5e-15
        @test stagnant(μ_20um, μ_20um) == 0.0

        # Symmetry
        @test K_bi ≈ kernel(μ_20um, μ_10um)

        # Type stability
        @test @inferred(kernel(μ_10um, μ_20um)) > 0.0

        # Stagnant limit: small epsilon should produce positive K
        K_turb_small = AyalaTurbulentKernel(
            1e-6, 50.0, 1.48e-5, 1.225, 1000.0, 9.81, SVector(1000.0))
        K_small_val = K_turb_small(μ_10um, μ_20um)
        @test K_small_val > 0.0
    end

    @testset "AtmosphericParameters + make_kernel" begin
        params = AtmosphericParameters(293.15, 1.0e5)
        densities = SVector(1000.0)
        epsilon = 0.01
        R_lambda = 50.0

        K_total = make_kernel(params, epsilon, R_lambda, densities)
        @test K_total isa CoagulationKernel

        μ_small = SVector(1.0e-18)  # aerosol scale
        μ_large = SVector(1.0e-12)  # cloud droplet scale

        # Total kernel should be positive for all size pairs
        @test K_total(μ_small, μ_small) > 0.0
        @test K_total(μ_large, μ_large) > 0.0
        @test K_total(μ_small, μ_large) > 0.0

        # Type stability
        @test @inferred(K_total(μ_small, μ_large)) > 0.0
    end

    @testset "Brownian plus complete Ayala kernel" begin
        densities = SVector(1000.0)
        params = standard_cloud_atmosphere()
        mass(r_um) = SVector((4pi/3) * (r_um * 1e-6)^3 * densities[1])
        total = make_kernel(params, 0.01, 50.0, densities)
        ayala = total.k2
        gravity = GravitationalKernel(ayala)
        for (r1, r2) in ((0.015, 0.015), (0.03, 0.1), (10.0, 20.0), (30.0, 30.0))
            i, j = mass(r1), mass(r2)
            prepared_i, prepared_j = StochParticles.ayala_particle.(Ref(ayala), (i, j))
            b, gt = total.k1(i, j), StochParticles.ayala_pair(ayala, prepared_i, prepared_j)
            g = StochParticles.gravity_pair(prepared_i, prepared_j)
            @test g ≈ gravity(i, j) rtol=1e-14
            @test total(i, j) ≈ b + gt
            @test total(i, j) ≈ b + g + (gt - g)
        end
    end

    @testset "Ayala velocity covariance and settling" begin
        mass(r_um) = SVector((4pi/3) * (r_um * 1e-6)^3 * 1000)
        model(eps, re) = AyalaTurbulentKernel(
            eps, re, 1.5e-5, 1.2, 1000.0, 9.81, SVector(1000.0))
        # At very low Reynolds numbers either the scale or the radial
        # distribution can overflow before the pair rate is sampled.
        @test_throws DomainError model(1.0, 2.0)
        extreme = model(1.0, 4.0)
        @test_throws DomainError extreme(mass(10), mass(10))
        # Independent numerical quadrature of Eqs. 72–73, using x = zw,
        # y = z(1-w) for the dimensionless particle look-back times.
        for (r1,
            r2,
            e,
            re,
            expected) in (
            (10.0, 20.0, 0.01, 50.0, 1.0233147877995948e-10),
            (15.0, 15.2, 0.01, 50.0, 2.7234829012350805e-12),
            (13.0, 13.0, 0.04, 72.41, 3.114444192576879e-12))
            kernel = model(e, re)
            @test kernel(mass(r1), mass(r2)) ≈ expected rtol=1e-9
        end
        # Part II, Fig. 19a and concluding paragraph: about threefold enhancement.
        cloud = model(0.06, 20_000.0)
        i, j = mass(10), mass(20)
        @test 2.8 < cloud(i, j)/GravitationalKernel(cloud)(i, j) < 3.2

        # Both time and space correlations have a continuous repeated-pole limit.
        time_threshold = (4sqrt(15) - 11 + sqrt((11 - 4sqrt(15))^2 + 28*205*4sqrt(15))) / 14
        for critical in (time_threshold, 60.0)
            reference = model(0.01, critical)(i, j)
            for re in (critical*(1 - 1e-7), critical*(1 + 1e-7))
                @test model(0.01, re)(i, j) ≈ reference rtol=1e-7
            end
        end
        kernel = model(0.01, 50.0)
        for radius in (0.005, 0.03, 0.1, 1.0, 10.0, 29.99, 30.0, 30.01, 100.0, 250.0)
            i = mass(radius)
            almost_i = mass(radius*(1+1e-13))
            @test kernel(i, i) > 0
            @test kernel(i, almost_i) ≈ kernel(i, i) rtol=3e-4
            p = StochParticles.ayala_particle(kernel, i)
            stokes = StochParticles.terminal_velocity_stokes(
                p.radius, 1000.0, 1.2, 1.5e-5*1.2, 9.81)
            @test p.velocity * (1 + 0.15*(2p.radius*p.velocity/1.5e-5)^0.687) ≈ stokes
        end
        @test model(1e-14, 50.0)(mass(10), mass(20)) ≈
              GravitationalKernel(kernel)(mass(10), mass(20)) rtol=1e-6
    end
end

@testset "CoagulationProcess" begin
    @testset "provides no drift" begin
        kernel = BrownianKernel(293.15, 101325.0, SVector(1000.0))
        proc = CoagulationProcess(kernel, GlobalMajorant())
        @test provides_drift(proc) == false
    end

    @testset "coagulation jump preserves mass and n_sim" begin
        kernel = BrownianKernel(293.15, 101325.0, SVector(1000.0))
        sampling = GlobalMajorant()
        proc = CoagulationProcess(kernel, sampling)

        gas_fn = t -> SVector(0.0)
        sys = ParticleSystem(Val(1), 20, 1.0, gas_fn)
        particles = fill(SVector(1.0e-18), 20)
        u0 = make_u0(particles)

        mass_before = total_mass(u0, Val(1), sys.n_active)
        vol_before = sys.volume

        # Manually trigger the affect! function 10 times via a mock integrator
        jump = make_coagulation_jump(kernel, sampling)
        for _ in 1:10
            rate = jump.rate(u0, sys, 0.0)
            if rate > 0
                mock_int = MockIntegrator(u0, sys, 0.0)
                jump.affect!(mock_int)
                u0 = mock_int.u
            end
        end

        @test sys.n_active == sys.n_sim
        mass_after = total_mass(u0, Val(1), sys.n_active)
        # Mass concentration = mass/volume should be conserved
        conc_before = mass_before / vol_before
        conc_after = mass_after / sys.volume
        @test conc_after ≈ conc_before rtol=1e-10
    end
end

@testset "NonCNMCCoagulationProcess" begin
    @testset "provides no drift" begin
        kernel = BrownianKernel(293.15, 101325.0, SVector(1000.0))
        proc = NonCNMCCoagulationProcess(kernel, GlobalMajorant())
        @test provides_drift(proc) == false
    end

    @testset "merge decrements active count without rescaling volume" begin
        A = 2
        u = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        gas_fn = t -> SVector(0.0, 0.0)
        sys = ParticleSystem(Val(A), 3, 2.0, gas_fn)
        mass_before = total_mass(u, Val(A), sys.n_active)
        volume_before = sys.volume

        StochParticles.non_cnmc_coagulate!(u, sys, Val(A), 1, 2)

        @test sys.n_active == 2
        @test sys.volume == volume_before
        @test get_particle(u, 1, Val(A)) == SVector(4.0, 6.0)
        @test get_particle(u, 2, Val(A)) == SVector(5.0, 6.0)
        @test get_particle(u, 3, Val(A)) == SVector(0.0, 0.0)
        @test total_mass(u, Val(A), sys.n_active) ≈ mass_before
    end

    @testset "merge clears last active slot when removing the last particle" begin
        A = 1
        u = [1.0, 2.0, 3.0]
        gas_fn = t -> SVector(0.0)
        sys = ParticleSystem(Val(A), 3, 1.0, gas_fn)
        mass_before = total_mass(u, Val(A), sys.n_active)

        StochParticles.non_cnmc_coagulate!(u, sys, Val(A), 1, 3)

        @test sys.n_active == 2
        @test get_particle(u, 1, Val(A)) == SVector(4.0)
        @test get_particle(u, 2, Val(A)) == SVector(2.0)
        @test get_particle(u, 3, Val(A)) == SVector(0.0)
        @test total_mass(u, Val(A), sys.n_active) ≈ mass_before
    end

    @testset "non-CNMC jump stops below two active particles" begin
        kernel = BrownianKernel(293.15, 101325.0, SVector(1000.0))
        sampling = GlobalMajorant()
        gas_fn = t -> SVector(0.0)
        sys = ParticleSystem(Val(1), 3, 1.0, gas_fn)
        sys.n_active = 1
        u = [1.0, 0.0, 0.0]
        jump = make_non_cnmc_coagulation_jump(kernel, sampling)

        @test jump.rate(u, sys, 0.0) == 0.0
        mock_int = MockIntegrator(u, sys, 0.0)
        jump.affect!(mock_int)
        @test sys.n_active == 1
        @test mock_int.u == u
    end
end
