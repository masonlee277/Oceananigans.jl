include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: div_Uc, materialize_advection, update_advection!, bounds_preserving_limiter,
                              update_bounds_preserving_limiter!, update_bounds_preserving_limiters!,
                              compute_bounds_preserving_limiters!, batched_tracer_flux_divergence!,
                              biased_interpolate_xᶠᶜᶜ, biased_interpolate_yᶜᶠᶜ,
                              biased_interpolate_zᶜᶜᶠ, LeftBias, RightBias, paired_tracer_flux_divergence,
                              advection_workgroup, bias, upwind_reconstructed_tracer_x,
                              upwind_reconstructed_tracer_y, upwind_reconstructed_tracer_z
using Oceananigans.ImmersedBoundaries: GridFittedVerticalBoundaries, immersed_cell, mask_immersed_field!
using Oceananigans.TimeSteppers: AdaptiveVerticallyImplicitDiscretization, ExplicitTimeDiscretization
using Oceananigans.Operators: Vᶜᶜᶜ, V⁻¹ᶜᶜᶜ
using Oceananigans.Utils: SumOfArrays
using Adapt: Adapt
using KernelAbstractions: @kernel, @index
using KernelInterface: KernelInterface
using Random

function periodic_advection_setup(order, bounds, N; maximum_courant_number=5//18)
    grid = RectilinearGrid(CPU(), size=(N, N, N), x=(0, 1), y=(0, 1), z=(0, 1),
                           topology=(Periodic, Periodic, Periodic), halo=(6, 6, 6))

    scheme = materialize_advection(WENO(; order, bounds, maximum_courant_number), grid)

    return grid, scheme, CenterField(grid), (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
end

function advect_forward_euler!(grid, scheme, c, U, N, steps, courant_number)
    ua, va, wa = 1.0, 0.7, -0.3
    set!(U.u, ua)
    set!(U.v, va)
    set!(U.w, wa)
    for field in (c, U.u, U.v, U.w)
        fill_halo_regions!(field)
    end

    Δt = courant_number / N / (abs(ua) + abs(va) + abs(wa))
    tendency = CenterField(grid)
    cᵐⁱⁿ, cᵐᵃˣ = minimum(interior(c)), maximum(interior(c))

    for step in 1:steps
        update_advection!(scheme, (; grid), c)
        for k in 1:N, j in 1:N, i in 1:N
            @inbounds tendency[i, j, k] = - div_Uc(i, j, k, grid, scheme, U, c)
        end
        c .= c .+ Δt .* tendency
        fill_halo_regions!(c)
        cᵐⁱⁿ = min(cᵐⁱⁿ, minimum(interior(c)))
        cᵐᵃˣ = max(cᵐᵃˣ, maximum(interior(c)))
    end

    return cᵐⁱⁿ, cᵐᵃˣ
end

@testset "Bounds-preserving WENO advection" begin
    N = 8

    # These testsets evaluate the `div_Uc` stencil on the host, so they run only in the CPU job
    if child_arch isa CPU
        @testset "Conservation" begin
            for order in (5, 7, 9)
                grid, scheme, c, U = periodic_advection_setup(order, (0, 1), N)

                Random.seed!(1234)
                set!(c, (x, y, z) -> rand())
                set!(U.u, 1)
                set!(U.v, 0.7)
                set!(U.w, -0.3)
                for field in (c, U.u, U.v, U.w)
                    fill_halo_regions!(field)
                end

                update_advection!(scheme, (; grid), c)

                @test abs(sum(div_Uc(i, j, k, grid, scheme, U, c) * Vᶜᶜᶜ(i, j, k, grid)
                              for i in 1:N, j in 1:N, k in 1:N)) < 1e-12
            end
        end

        @testset "Three-dimensional bounds" begin
            sharp_cube(x, y, z) = (0.25 < x < 0.6) && (0.25 < y < 0.6) && (0.25 < z < 0.6) ? 1.0 : 0.0

            for order in (5, 7, 9)
                grid, scheme, c, U = periodic_advection_setup(order, (0, 1), N)
                set!(c, sharp_cube)
                tracer_content = sum(interior(c))

                cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 100, 5//18)

                @test cᵐⁱⁿ ≥ -1e-12
                @test cᵐᵃˣ ≤ 1 + 1e-12
                @test sum(interior(c)) ≈ tracer_content
            end

            # Without the limiter the same setup overshoots, so the bounds above are not vacuous.
            grid, scheme, c, U = periodic_advection_setup(5, nothing, N)
            set!(c, sharp_cube)
            cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 100, 5//18)

            @test cᵐⁱⁿ < -1e-6
        end

        @testset "maximum_courant_number" begin
            sharp_cube(x, y, z) = (0.25 < x < 0.6) && (0.25 < y < 0.6) && (0.25 < z < 0.6) ? 1.0 : 0.0
            courant_number = 9//20

            grid, scheme, c, U = periodic_advection_setup(5, (0, 1), N; maximum_courant_number=courant_number)
            set!(c, sharp_cube)
            cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 100, courant_number)

            @test cᵐⁱⁿ ≥ -1e-12
            @test cᵐᵃˣ ≤ 1 + 1e-12

            grid, scheme, c, U = periodic_advection_setup(5, (0, 1), N)
            set!(c, sharp_cube)
            default_cᵐⁱⁿ, default_cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 100, courant_number)

            @test default_cᵐⁱⁿ < -1e-12 || default_cᵐᵃˣ > 1 + 1e-12
        end
    end

    @testset "Limiter is finite when the undershoot equals the regularizer" begin
        grid = RectilinearGrid(CPU(), Float32, size=16, x=(0, 1), topology=(Periodic, Flat, Flat))
        scheme = materialize_advection(WENO(Float32; order=5, bounds=(0, 1)), grid)
        c = CenterField(grid)
        c[9, 1, 1] = 4.615384f-20 # cell 8 rests on the lower bound and undershoots by ε₂ = 1e-20
        @test isfinite(bounds_preserving_limiter(8, 1, 1, grid, scheme, c))
    end

    @testset "Halo covers the limiter's extended range" begin
        @test Oceananigans.Grids.required_halo_size_x(WENO(order=5, bounds=(0, 1))) == 4
        @test Oceananigans.Grids.required_halo_size_z(WENO(order=5, bounds=(0, 1))) == 3

        grid = RectilinearGrid(CPU(), size=(4, 4, 4), extent=(1, 1, 1), halo=(3, 3, 3))
        @test_throws ArgumentError HydrostaticFreeSurfaceModel(grid; tracers=:c, tracer_advection=WENO(order=5, bounds=(0, 1)))
        @test_throws ArgumentError HydrostaticFreeSurfaceModel(grid; tracers=:c, tracer_advection=(; c=WENO(order=5, bounds=(0, 1))))
        @test_throws ArgumentError NonhydrostaticModel(grid; advection=WENO(order=5, bounds=(0, 1)), tracers=:c)
    end

    @testset "Model integration" begin
        for arch in archs
            underlying_grid = RectilinearGrid(arch, size=(N, N, N), x=(0, 1), y=(0, 1), z=(0, 1),
                                              topology=(Periodic, Periodic, Bounded), halo=(6, 6, 6))

            for model_type in (:nonhydrostatic, :hydrostatic), immersed in (false, true)
                grid = immersed ?
                    ImmersedBoundaryGrid(underlying_grid, GridFittedBottom((x, y) -> x < 0.5 ? -0.5 : -1)) :
                    underlying_grid

                advection = WENO(order=5, bounds=(0, 1))

                model = if model_type === :nonhydrostatic
                    NonhydrostaticModel(grid; advection, tracers=:c)
                else
                    HydrostaticFreeSurfaceModel(grid; tracers=:c,
                                                momentum_advection = WENO(order=5),
                                                tracer_advection = advection)
                end

                set!(model, u=(x, y, z) -> 0.1 * randn(), c=(x, y, z) -> x > 0.5 ? 1.0 : 0.0)
                time_step!(model, 1e-3)

                @test all(isfinite, interior(model.tracers.c))
            end
        end
    end
end

# With adaptive-implicit vertical advection, the bounded divergence must advect only the explicit,
# CFL-limited part of `w`: the implicit solve adds the rest. Far from its bounds (θ = 1) the bounded
# scheme must then reproduce the unbounded one, including where the vertical Courant number exceeds `cfl`.
@testset "Bounded WENO with adaptive-implicit vertical advection" begin
    N = 16
    grid = RectilinearGrid(CPU(), size=(8, 8, N), x=(0, 1), y=(0, 1), z=(-1, 0),
                           topology=(Periodic, Periodic, Bounded), halo=(6, 6, 6))

    Δt = 0.05
    tds = map(1:2) do _
        td = AdaptiveVerticallyImplicitDiscretization(cfl=0.5)
        td.Δt[] = Δt
        td
    end

    bounded   = materialize_advection(WENO(order=5, bounds=(0, 100), time_discretization=tds[1]), grid)
    unbounded = materialize_advection(WENO(order=5, time_discretization=tds[2]), grid)

    c = CenterField(grid)
    set!(c, (x, y, z) -> 34 + 0.5 * sin(2π * x) + 0.3 * cos(3π * z))
    fill_halo_regions!(c)

    U = (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
    set!(U.u, (x, y, z) -> 0.2 * cos(2π * y))
    set!(U.w, (x, y, z) -> -1.5 * sin(π * z)) # |w| Δt / Δz reaches 1.2, above cfl = 0.5
    foreach(fill_halo_regions!, U)

    update_bounds_preserving_limiter!(bounded, grid, c)

    max_difference = 0.0
    for k in 1:N, j in 1:8, i in 1:8
        db = div_Uc(i, j, k, grid, bounded,   U, c)
        du = div_Uc(i, j, k, grid, unbounded, U, c)
        max_difference = max(max_difference, abs(db - du))
    end

    @test max_difference < 1e-10
end

@kernel function _test_reference_limiter!(θ, grid, scheme, c)
    i, j, k = @index(Global, NTuple)
    FT = eltype(c)
    ε₂ = convert(FT, 1e-20)
    cᵐⁱⁿ = scheme.bounds.minimum_value
    cᵐᵃˣ = scheme.bounds.maximum_value
    ω̂₁ = scheme.bounds.maximum_courant_number
    cᵢ = @inbounds c[i, j, k]
    m, M = cᵢ, cᵢ

    cx⁻ = biased_interpolate_xᶠᶜᶜ(i,   j, k, grid, scheme, RightBias, c)
    cx⁺ = biased_interpolate_xᶠᶜᶜ(i+1, j, k, grid, scheme, LeftBias,  c)
    px  = (cᵢ - ω̂₁ * (cx⁻ + cx⁺)) / (one(FT) - 2ω̂₁)
    m = min(m, px, cx⁻, cx⁺); M = max(M, px, cx⁻, cx⁺)

    cy⁻ = biased_interpolate_yᶜᶠᶜ(i, j,   k, grid, scheme, RightBias, c)
    cy⁺ = biased_interpolate_yᶜᶠᶜ(i, j+1, k, grid, scheme, LeftBias,  c)
    py  = (cᵢ - ω̂₁ * (cy⁻ + cy⁺)) / (one(FT) - 2ω̂₁)
    m = min(m, py, cy⁻, cy⁺); M = max(M, py, cy⁻, cy⁺)

    cz⁻ = biased_interpolate_zᶜᶜᶠ(i, j, k,   grid, scheme, RightBias, c)
    cz⁺ = biased_interpolate_zᶜᶜᶠ(i, j, k+1, grid, scheme, LeftBias,  c)
    pz  = (cᵢ - ω̂₁ * (cz⁻ + cz⁺)) / (one(FT) - 2ω̂₁)
    m = min(m, pz, cz⁻, cz⁺); M = max(M, pz, cz⁻, cz⁺)

    θᵐᵃˣ = abs((cᵐᵃˣ - cᵢ) / (M - cᵢ + ε₂))
    θᵐⁱⁿ = abs((cᵐⁱⁿ - cᵢ) / (m - cᵢ - ε₂))
    @inbounds θ[i, j, k] = min(θᵐᵃˣ, θᵐⁱⁿ, one(FT))
end

@kernel function _test_single_div!(G, grid, scheme, U, c)
    i, j, k = @index(Global, NTuple)
    @inbounds G[i, j, k] = div_Uc(i, j, k, grid, scheme, U, c)
end

@kernel function _test_paired_div!(G₁, G₂, grid, scheme_1, scheme_2, U, c₁, c₂)
    i, j, k = @index(Global, NTuple)
    d₁, d₂ = paired_tracer_flux_divergence(i, j, k, grid, scheme_1, scheme_2, 1, U, c₁, c₂)
    @inbounds G₁[i, j, k] = d₁
    @inbounds G₂[i, j, k] = d₂
end

@kernel function _test_ref_rho_div!(G, g, sc, density, vel, c)
    i, j, k = @index(Global, NTuple)
    dx = Oceananigans.Advection.bounded_tracer_flux_divergence_x(i, j, k, g, sc, density, vel.u, c)
    dy = Oceananigans.Advection.bounded_tracer_flux_divergence_y(i, j, k, g, sc, density, vel.v, c)
    dz = Oceananigans.Advection.bounded_tracer_flux_divergence_z(i, j, k, g, sc, density, vel.w, c)
    @inbounds G[i, j, k] = -(V⁻¹ᶜᶜᶜ(i, j, k, g) * (dx + dy + dz))
end

@testset "Paired limiter and paired tracer flux divergence parity" begin
    for arch in archs, FT in float_types
        z_faces = [0.0, 0.03, 0.07, 0.12, 0.18, 0.25, 0.33, 0.42, 0.52, 0.63, 0.75, 0.87, 1.0]
        # Nx = 32, Ny = 8 exercises the (32, 4) CUDA advection workgroup on GPU
        grid = RectilinearGrid(arch, FT; size=(32, 8, 12), halo=(7, 7, 7),
                               x=(0, 1), y=(0, 1), z=z_faces,
                               topology=(Periodic, Periodic, Bounded))

        @testset "Limiter parity [$(typeof(arch)), $FT, order=$order]" for order in (3, 5, 7, 9, 11)
            scheme = materialize_advection(WENO(FT; order, bounds=(zero(FT), one(FT))), grid)
            c = CenterField(grid)
            set!(c, (x, y, z) -> (0.2 < x < 0.7 && 0.2 < y < 0.8 && 0.1 < z < 0.85) ?
                                 0.5 + 0.5 * sin(4π * x) * cos(2π * y) * sin(3π * z) : 0.0)
            fill_halo_regions!(c)

            update_bounds_preserving_limiter!(scheme, grid, c)

            θ_ref = CenterField(grid)
            params = Oceananigans.Grids.horizontally_extended_interior_kernel_parameters(grid)
            Oceananigans.Utils.launch!(arch, grid, params, _test_reference_limiter!, θ_ref, grid, scheme, c)

            got = Array(interior(scheme.bounds.limiter))
            ref = Array(interior(θ_ref))
            @test all(isfinite, got)
            @test maximum(abs, got .- ref) ≤ 8 * eps(FT)
        end

        @testset "Paired divergence parity [$(typeof(arch)), $FT]" begin
            U = (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
            set!(U.u, (x, y, z) -> 0.8 * sin(2π * x) * cos(2π * y))
            set!(U.v, (x, y, z) -> -0.6 * cos(2π * x) * sin(2π * y))
            set!(U.w, (x, y, z) -> 1.5 * sin(π * z) * (sin(2π * x) + 0.3))
            foreach(fill_halo_regions!, U)

            c₁ = CenterField(grid)
            c₂ = CenterField(grid)
            set!(c₁, (x, y, z) -> 0.5 + 0.45 * sin(4π * x) * cos(2π * y) * sin(π * z))
            set!(c₂, (x, y, z) -> (0.25 < x < 0.75 && 0.1 < z < 0.9) ? exp(-4 * (x - 0.5)^2) * sin(2π * z)^2 : 0.0)
            foreach(fill_halo_regions!, (c₁, c₂))

            for use_bounds in (false, true), use_aiva in (false, true)
                td = use_aiva ? AdaptiveVerticallyImplicitDiscretization(FT; cfl=FT(0.5)) : ExplicitTimeDiscretization()
                use_aiva && (td.Δt[] = FT(0.05))
                bounds = use_bounds ? (zero(FT), one(FT)) : nothing

                s₁ = materialize_advection(WENO(FT; order=5, bounds, time_discretization=td), grid)
                s₂ = materialize_advection(WENO(FT; order=5, bounds, time_discretization=td), grid)
                update_bounds_preserving_limiter!(s₁, grid, c₁)
                update_bounds_preserving_limiter!(s₂, grid, c₂)

                G₁_ref = CenterField(grid); G₂_ref = CenterField(grid)
                G₁_got = CenterField(grid); G₂_got = CenterField(grid)

                Oceananigans.Utils.launch!(arch, grid, :xyz, _test_single_div!, G₁_ref, grid, s₁, U, c₁)
                Oceananigans.Utils.launch!(arch, grid, :xyz, _test_single_div!, G₂_ref, grid, s₂, U, c₂)
                Oceananigans.Utils.launch!(arch, grid, :xyz, _test_paired_div!, G₁_got, G₂_got, grid, s₁, s₂, U, c₁, c₂;
                                           workgroup = advection_workgroup(arch))

                a₁_ref = Array(interior(G₁_ref)); a₁_got = Array(interior(G₁_got))
                a₂_ref = Array(interior(G₂_ref)); a₂_got = Array(interior(G₂_got))
                @test isapprox(a₁_got, a₁_ref; rtol=16 * eps(FT), atol=16 * eps(FT) * maximum(abs, a₁_ref))
                @test isapprox(a₂_got, a₂_ref; rtol=16 * eps(FT), atol=16 * eps(FT) * maximum(abs, a₂_ref))
            end
        end

        @testset "Paired divergence with Flat direction [$(typeof(arch)), $FT]" begin
            flat_grid = RectilinearGrid(arch, FT; size=(16, 12), halo=(5, 5),
                                        x=(0, 1), z=(0, 1), topology=(Periodic, Flat, Bounded))
            U = (u = XFaceField(flat_grid), v = YFaceField(flat_grid), w = ZFaceField(flat_grid))
            set!(U.u, (x, z) -> 0.5 * sin(2π * x))
            set!(U.w, (x, z) -> -0.3 * sin(π * z))
            foreach(fill_halo_regions!, U)

            c₁ = CenterField(flat_grid); c₂ = CenterField(flat_grid)
            set!(c₁, (x, z) -> 0.5 + 0.4 * sin(2π * x) * sin(π * z))
            set!(c₂, (x, z) -> 0.5 + 0.4 * cos(2π * x) * sin(2π * z))
            foreach(fill_halo_regions!, (c₁, c₂))

            s₁ = materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT))), flat_grid)
            s₂ = materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT))), flat_grid)
            update_bounds_preserving_limiter!(s₁, flat_grid, c₁)
            update_bounds_preserving_limiter!(s₂, flat_grid, c₂)

            G₁_ref = CenterField(flat_grid); G₂_ref = CenterField(flat_grid)
            G₁_got = CenterField(flat_grid); G₂_got = CenterField(flat_grid)
            Oceananigans.Utils.launch!(arch, flat_grid, :xyz, _test_single_div!, G₁_ref, flat_grid, s₁, U, c₁)
            Oceananigans.Utils.launch!(arch, flat_grid, :xyz, _test_single_div!, G₂_ref, flat_grid, s₂, U, c₂)
            Oceananigans.Utils.launch!(arch, flat_grid, :xyz, _test_paired_div!, G₁_got, G₂_got, flat_grid, s₁, s₂, U, c₁, c₂;
                                       workgroup = advection_workgroup(arch))

            @test isapprox(Array(interior(G₁_got)), Array(interior(G₁_ref)); rtol=16 * eps(FT), atol=16 * eps(FT))
            @test isapprox(Array(interior(G₂_got)), Array(interior(G₂_ref)); rtol=16 * eps(FT), atol=16 * eps(FT))
        end

        @testset "Open/Bounded and Immersed parity [$(typeof(arch)), $FT]" begin
            bg = RectilinearGrid(arch, FT; size=(16, 8, 10), halo=(4, 4, 3),
                                 x=(0, 1), y=(0, 1), z=(0, 1),
                                 topology=(Open, Bounded, Bounded))
            ibg = ImmersedBoundaryGrid(bg, GridFittedBottom((x, y) -> 0.25 * (1 + sin(2π * x)));
                                       active_cells_map=true)
            top_ibg = ImmersedBoundaryGrid(bg, GridFittedVerticalBoundaries(bottom_height=0.1,
                                                                            top_height=(x, y) -> 0.7 - 0.1 * sin(2π * x)))

            for g in (bg, ibg, top_ibg)
                U = (u = XFaceField(g), v = YFaceField(g), w = ZFaceField(g))
                set!(U.u, (x, y, z) -> 0.5 * sin(π * x) * cos(π * y))
                set!(U.v, (x, y, z) -> -0.4 * cos(π * x) * sin(π * y))
                set!(U.w, (x, y, z) -> -0.3 * (1 + sin(π * z)))
                foreach(fill_halo_regions!, U)

                c₁ = CenterField(g)
                c₂ = CenterField(g)
                set!(c₁, (x, y, z) -> 0.5 + 0.4 * sin(2π * x) * cos(π * y) * sin(π * z))
                set!(c₂, (x, y, z) -> (0.2 < x < 0.8) ? 0.5 * sin(2π * z)^2 : 0.0)
                foreach(fill_halo_regions!, (c₁, c₂))

                s₁ = materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT))), g)
                s₂ = materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT))), g)
                update_bounds_preserving_limiter!(s₁, g, c₁)
                update_bounds_preserving_limiter!(s₂, g, c₂)

                θ_ref = CenterField(g)
                params = Oceananigans.Grids.horizontally_extended_interior_kernel_parameters(g)
                Oceananigans.Utils.launch!(arch, g, params, _test_reference_limiter!, θ_ref, g, s₁, c₁)
                @test maximum(abs, Array(interior(s₁.bounds.limiter)) .- Array(interior(θ_ref))) ≤ 8 * eps(FT)

                G₁_ref = CenterField(g); G₂_ref = CenterField(g)
                G₁_got = CenterField(g); G₂_got = CenterField(g)
                Oceananigans.Utils.launch!(arch, g, :xyz, _test_single_div!, G₁_ref, g, s₁, U, c₁)
                Oceananigans.Utils.launch!(arch, g, :xyz, _test_single_div!, G₂_ref, g, s₂, U, c₂)
                Oceananigans.Utils.launch!(arch, g, :xyz, _test_paired_div!, G₁_got, G₂_got, g, s₁, s₂, U, c₁, c₂;
                                           workgroup = advection_workgroup(arch))

                a₁_ref = Array(interior(G₁_ref)); a₁_got = Array(interior(G₁_got))
                a₂_ref = Array(interior(G₂_ref)); a₂_got = Array(interior(G₂_got))
                @test isapprox(a₁_got, a₁_ref; rtol=16 * eps(FT), atol=16 * eps(FT) * max(maximum(abs, a₁_ref), one(FT)))
                @test isapprox(a₂_got, a₂_ref; rtol=16 * eps(FT), atol=16 * eps(FT) * max(maximum(abs, a₂_ref), one(FT)))

                if g === top_ibg
                    # With wide bounds (θ = 1), bounded and paired divergence must match unbounded `_advective_tracer_flux_z`
                    # masking at the immersed top, even with nonzero w across the immersed top.
                    unbounded = materialize_advection(WENO(FT; order=5), g)
                    wide_bounded = materialize_advection(WENO(FT; order=5, bounds=(FT(-100), FT(100))), g)
                    update_bounds_preserving_limiter!(wide_bounded, g, c₁)
                    G_unbounded = CenterField(g); G_bounded = CenterField(g)
                    G_paired_1 = CenterField(g);  G_paired_2 = CenterField(g)
                    Oceananigans.Utils.launch!(arch, g, :xyz, _test_single_div!, G_unbounded, g, unbounded, U, c₁)
                    Oceananigans.Utils.launch!(arch, g, :xyz, _test_single_div!, G_bounded, g, wide_bounded, U, c₁)
                    Oceananigans.Utils.launch!(arch, g, :xyz, _test_paired_div!, G_paired_1, G_paired_2, g, wide_bounded, unbounded, U, c₁, c₁;
                                               workgroup = advection_workgroup(arch))
                    unbounded_array = Array(interior(G_unbounded))
                    bounded_array   = Array(interior(G_bounded))
                    paired_1_array  = Array(interior(G_paired_1))
                    paired_2_array  = Array(interior(G_paired_2))
                    scale = max(maximum(abs, unbounded_array), one(FT))
                    @test isapprox(bounded_array,  unbounded_array; rtol=16 * eps(FT), atol=16 * eps(FT) * scale)
                    @test isapprox(paired_1_array, unbounded_array; rtol=16 * eps(FT), atol=16 * eps(FT) * scale)
                    @test isapprox(paired_2_array, unbounded_array; rtol=16 * eps(FT), atol=16 * eps(FT) * scale)

                    # Immersed-top NaN poison must not leak into wet cells via 0 * NaN under downward w < 0
                    periodic_bg = RectilinearGrid(arch, FT; size=(16, 8, 10), halo=(4, 4, 3),
                                                  x=(0, 1), y=(0, 1), z=(0, 1),
                                                  topology=(Periodic, Periodic, Bounded))
                    flat_top = ImmersedBoundaryGrid(periodic_bg, GridFittedVerticalBoundaries(bottom_height=0.1, top_height=0.7))
                    U_top = (u = XFaceField(flat_top), v = YFaceField(flat_top), w = ZFaceField(flat_top))
                    set!(U_top.u, (x, y, z) -> 0.5 * sin(2π * x) * cos(2π * y))
                    set!(U_top.v, (x, y, z) -> -0.4 * cos(2π * x) * sin(2π * y))
                    set!(U_top.w, (x, y, z) -> -0.3 * (1 + sin(π * z)))
                    foreach(fill_halo_regions!, U_top)

                    c_nan = CenterField(flat_top)
                    set!(c_nan, (x, y, z) -> z > 0.7 ? NaN : 0.5)
                    fill_halo_regions!(c_nan)
                    unbounded_top = materialize_advection(WENO(FT; order=5), flat_top)
                    wide_bounded_top = materialize_advection(WENO(FT; order=5, bounds=(FT(-100), FT(100))), flat_top)
                    update_bounds_preserving_limiter!(wide_bounded_top, flat_top, c_nan)

                    G_top_bounded = CenterField(flat_top)
                    G_top_paired_1 = CenterField(flat_top)
                    G_top_paired_2 = CenterField(flat_top)
                    Oceananigans.Utils.launch!(arch, flat_top, :xyz, _test_single_div!, G_top_bounded, flat_top, wide_bounded_top, U_top, c_nan)
                    Oceananigans.Utils.launch!(arch, flat_top, :xyz, _test_paired_div!, G_top_paired_1, G_top_paired_2, flat_top, wide_bounded_top, unbounded_top, U_top, c_nan, c_nan;
                                               workgroup = advection_workgroup(arch))
                    @test all(isfinite, Array(interior(G_top_bounded))[:, :, 2:7])
                    @test all(isfinite, Array(interior(G_top_paired_1))[:, :, 2:7])
                    @test all(isfinite, Array(interior(G_top_paired_2))[:, :, 2:7])

                    # Batched flux divergence (both :xyz and :xy z-streaming) must remain NaN-free under immersed-top NaN poison
                    G_top_batched = (CenterField(flat_top), CenterField(flat_top))
                    batched_tracer_flux_divergence!(G_top_batched, flat_top, (wide_bounded_top, unbounded_top),
                                                    U_top, (c_nan, c_nan); sign=Val(1))
                    @test all(isfinite, Array(interior(G_top_batched[1]))[:, :, 2:7])
                    @test all(isfinite, Array(interior(G_top_batched[2]))[:, :, 2:7])
                    Oceananigans.Utils.launch!(arch, flat_top, :xy, Oceananigans.Advection._zstream_batched_flux_divergence!,
                                               G_top_batched, flat_top, (wide_bounded_top, unbounded_top),
                                               1, U_top.u, U_top.v, U_top.w, nothing, (c_nan, c_nan), Val(1), Val(false), nothing)
                    @test all(isfinite, Array(interior(G_top_batched[1]))[:, :, 2:7])
                    @test all(isfinite, Array(interior(G_top_batched[2]))[:, :, 2:7])
                end
            end
        end

        @testset "Values at faces in x from the neighbor thread [$(typeof(arch)), $FT]" begin
            dev = Oceananigans.Architectures.device(arch)
            W = KernelInterface.sub_group_size(dev)
            # each thread has one tracer on one level, and is found again by both
            for levels in (8, 16), k₀ in 1 .+ (0, levels, 2levels), thread in 1:32
                x_faces = Oceananigans.Advection.SharedXFaces{32, levels}()
                n, k = Oceananigans.Advection.eastern_task(x_faces, thread, k₀)
                @test Oceananigans.Advection.eastern_thread(x_faces, n, k, k₀) == thread
            end
            levels = Oceananigans.Advection.levels_ahead(W, 1)

            # (a number of levels that isn't a multiple of those that are computed ahead)
            row = RectilinearGrid(arch, FT; size=(2W, 5, 13), halo=(5, 5, 5), x=(0, 1), y=(0, 1), z=(0, 1))
            U = (u = XFaceField(row), v = YFaceField(row), w = ZFaceField(row))
            set!(U.u, (x, y, z) -> sin(6π * x + 9 * z) + 0.2)
            set!(U.v, (x, y, z) -> cos(2π * x) * sin(2π * y))
            set!(U.w, (x, y, z) -> sin(π * z) * sin(2π * x))
            tracers = ntuple(n -> CenterField(row), 4)
            foreach((n, c) -> set!(c, (x, y, z) -> max(0, sin(2π * n * x + 5 * z) * cos(2π * y))), 1:4, tracers)
            foreach(fill_halo_regions!, (U..., tracers...))
            time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl=FT(0.5))
            time_discretization.Δt[] = FT(0.05)
            schemes = ntuple(_ -> materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT)), time_discretization), row), 4)
            update_bounds_preserving_limiters!(schemes, row, tracers)

            function divergences(K, x_faces)
                Gs = ntuple(_ -> CenterField(row), K)
                Oceananigans.Utils.launch!(arch, row, :xy, Oceananigans.Advection._zstream_batched_flux_divergence!,
                                           Gs, row, schemes[1:K], 1, U.u, U.v, U.w, nothing, tracers[1:K], Val(-1), Val(false), x_faces;
                                           workgroup=Val((W, 1)))
                return map(G -> Array(interior(G)), Gs)
            end
            for L in filter(L -> L ≤ W, (8, 16)), K in 1:min(4, W ÷ L)
                shared, computed = divergences(K, Oceananigans.Advection.SharedXFaces{W, L}()), divergences(K, nothing)
                if FT === Float32 && arch isa CPU
                    # compilers for processors choose themselves which products and sums of Float32 they round together
                    @test all(map((G₁, G₂) -> maximum(abs, G₁ - G₂) ≤ 4 * eps(maximum(abs, G₂)), shared, computed))
                else
                    @test shared == computed
                end
            end

            # only where every warp is full, and all tracers have arrays of the same type
            shared(grid, workgroup, K) = Oceananigans.Advection.shared_x_faces(arch, grid, workgroup, schemes[1:K], tracers[1:K])
            @test isnothing(shared(row, nothing, 1))
            @test isnothing(shared(row, Val((W, 1)), 1)) == (W < levels)
            narrow = RectilinearGrid(arch, FT; size=(W + 1, 5, 13), halo=(5, 5, 5), extent=(1, 1, 1))
            @test isnothing(shared(narrow, Val((W, 1)), 1))
            @test isnothing(Oceananigans.Advection.shared_x_faces(arch, row, Val((W, 1)), schemes[1:2], (tracers[1], Oceananigans.Fields.ConstantField(1))))
        end

        @testset "Batched K-scalar divergence, limiters, and bottom/top halos [$(typeof(arch)), $FT]" begin
            U = (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
            set!(U.u, (x, y, z) -> 0.8 * sin(2π * x) * cos(2π * y))
            set!(U.v, (x, y, z) -> -0.6 * cos(2π * x) * sin(2π * y))
            set!(U.w, (x, y, z) -> 1.5 * sin(π * z) * (sin(2π * x) + 0.3))
            ρ = CenterField(grid)
            set!(ρ, (x, y, z) -> 1.2 * exp(-z))
            wˢ₁ = ZFaceField(grid; indices=(1:size(grid, 1), 1:size(grid, 2), 1:size(grid, 3) + 1))
            wˢ₂ = ZFaceField(grid; indices=(1:size(grid, 1), 1:size(grid, 2), 1:size(grid, 3) + 1))
            set!(wˢ₁, (x, y, z) -> -0.7 * (1 + 0.3 * sin(2π * x)))
            set!(wˢ₂, (x, y, z) -> -1.4 * (1 + 0.2 * cos(2π * y)))
            foreach(fill_halo_regions!, (U.u, U.v, U.w, ρ))

            cs = ntuple(4) do n
                f = CenterField(grid)
                set!(f, (x, y, z) -> (0.2 < x < 0.8) ? 0.2 * n * (0.5 + 0.4 * sin(2π * n * x) * cos(2π * y) * sin(π * z)) : 0.0)
                fill_halo_regions!(f)
                f
            end

            td_aiva = AdaptiveVerticallyImplicitDiscretization(FT; cfl=FT(0.5))
            td_aiva.Δt[] = FT(0.05)
            td_exp = ExplicitTimeDiscretization()

            s_bp = ntuple(_ -> materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT)), time_discretization=td_aiva), grid), 4)
            s_ref = ntuple(_ -> materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT)), time_discretization=td_aiva), grid), 4)

            # Batched limiter update (with single batched bottom/top halo fill) matches single-scalar updates bitwise
            foreach((s, c) -> update_bounds_preserving_limiter!(s, grid, c), s_ref, cs)
            update_bounds_preserving_limiters!(s_bp, grid, cs)
            for n in 1:4
                @test Array(parent(s_bp[n].bounds.limiter)) == Array(parent(s_ref[n].bounds.limiter))
            end

            # K = 0 no-op and validation guards
            @test batched_tracer_flux_divergence!((), grid, (), U, ()) === nothing
            @test_throws ArgumentError batched_tracer_flux_divergence!((CenterField(grid),), grid, (s_bp[1],), U, (cs[1],); batch_size=Val(0))
            @test_throws ArgumentError batched_tracer_flux_divergence!((CenterField(grid), CenterField(grid)), grid, s_bp[1:2], U, cs[1:2]; vertical_velocity_offset=(wˢ₁,))
            @test_throws ArgumentError update_bounds_preserving_limiters!(s_bp, grid, cs; batch_size=Val(0))

            # K = 5 chunking (batch_size=Val(4)), mixed bounded/unbounded/UpwindBiased, and sign=Val(1), accumulate=Val(true)
            s_unbounded = materialize_advection(WENO(FT; order=5, time_discretization=td_aiva), grid)
            s_upwind = materialize_advection(UpwindBiased(FT; order=3, time_discretization=td_aiva), grid)
            s5 = (s_bp[1], s_unbounded, s_bp[3], s_bp[4], s_upwind)
            c5 = (cs[1], cs[2], cs[3], cs[4], cs[1])
            G5_ref = ntuple(_ -> CenterField(grid), 5)
            G5_got = ntuple(_ -> CenterField(grid), 5)
            for n in 1:5
                set!(G5_got[n], FT(0.25 * n))
                Oceananigans.Utils.launch!(arch, grid, :xyz, _test_single_div!, G5_ref[n], grid, s5[n], U, c5[n])
            end
            batched_tracer_flux_divergence!(G5_got, grid, s5, U, c5; sign=Val(1), accumulate=Val(true), batch_size=Val(4))
            for n in 1:5
                ref = FT(0.25 * n) .+ Array(interior(G5_ref[n]))
                got = Array(interior(G5_got[n]))
                scale = max(maximum(abs, ref), one(FT))
                @test isapprox(got, ref; rtol=32 * eps(FT), atol=32 * eps(FT) * scale)
            end

            # K = 1..4 shared wˢ (ρ = 1 Boussinesq AND ρ field compressible) + sign & accumulate
            for K in (1, 2, 3, 4), (dens, w_off) in ((1, nothing), (ρ, wˢ₁))
                U_eff = isnothing(w_off) ? U : (u = U.u, v = U.v, w = SumOfArrays{2}(U.w, w_off))
                Gs_ref = ntuple(_ -> CenterField(grid), K)
                Gs_got = ntuple(_ -> CenterField(grid), K)
                for n in 1:K
                    Oceananigans.Utils.launch!(arch, grid, :xyz, _test_ref_rho_div!, Gs_ref[n], grid, s_bp[n], dens, U_eff, cs[n])
                end
                batched_tracer_flux_divergence!(Gs_got, grid, s_bp[1:K], U, cs[1:K];
                                                density=dens, vertical_velocity_offset=w_off)
                for n in 1:K
                    ref = Array(interior(Gs_ref[n])); got = Array(interior(Gs_got[n]))
                    scale = max(maximum(abs, ref), one(FT))
                    @test isapprox(got, ref; rtol=32 * eps(FT), atol=32 * eps(FT) * scale)
                end

                # Accumulate = true with sign = Val(-1) doubles -div
                batched_tracer_flux_divergence!(Gs_got, grid, s_bp[1:K], U, cs[1:K];
                                                density=dens, vertical_velocity_offset=w_off,
                                                sign=Val(-1), accumulate=Val(true))
                for n in 1:K
                    ref = 2 .* Array(interior(Gs_ref[n])); got = Array(interior(Gs_got[n]))
                    scale = max(maximum(abs, ref), one(FT))
                    @test isapprox(got, ref; rtol=32 * eps(FT), atol=32 * eps(FT) * scale)
                end
            end

            # Distinct per-scalar wˢ tuple + heterogeneous Explicit/AVID time discretizations
            s_mix = (s_bp[1], materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT)), time_discretization=td_exp), grid), s_bp[3])
            update_bounds_preserving_limiter!(s_mix[2], grid, cs[2])
            ws_dist = (wˢ₁, wˢ₂, nothing)
            Gs_ref = ntuple(_ -> CenterField(grid), 3)
            Gs_got = ntuple(_ -> CenterField(grid), 3)
            for n in 1:3
                U_eff = isnothing(ws_dist[n]) ? U : (u = U.u, v = U.v, w = SumOfArrays{2}(U.w, ws_dist[n]))
                Oceananigans.Utils.launch!(arch, grid, :xyz, _test_ref_rho_div!, Gs_ref[n], grid, s_mix[n], ρ, U_eff, cs[n])
            end
            batched_tracer_flux_divergence!(Gs_got, grid, s_mix, U, cs[1:3];
                                            density=ρ, vertical_velocity_offset=ws_dist)
            for n in 1:3
                ref = Array(interior(Gs_ref[n])); got = Array(interior(Gs_got[n]))
                scale = max(maximum(abs, ref), one(FT))
                @test isapprox(got, ref; rtol=32 * eps(FT), atol=32 * eps(FT) * scale)
            end

            # Direct parity check of the 1-pass :xy z-streaming kernel (shared-w and distinct-w)
            Oceananigans.Utils.launch!(arch, grid, :xy, Oceananigans.Advection._zstream_batched_flux_divergence!,
                                       Gs_got, grid, s_mix, ρ, U.u, U.v, U.w, ws_dist, cs[1:3], Val(-1), Val(false), nothing)
            for n in 1:3
                ref = Array(interior(Gs_ref[n])); got = Array(interior(Gs_got[n]))
                scale = max(maximum(abs, ref), one(FT))
                @test isapprox(got, ref; rtol=32 * eps(FT), atol=32 * eps(FT) * scale)
            end
            for n in 1:3
                U_eff = (u = U.u, v = U.v, w = SumOfArrays{2}(U.w, wˢ₁))
                Oceananigans.Utils.launch!(arch, grid, :xyz, _test_ref_rho_div!, Gs_ref[n], grid, s_bp[n], ρ, U_eff, cs[n])
            end
            Oceananigans.Utils.launch!(arch, grid, :xy, Oceananigans.Advection._zstream_batched_flux_divergence!,
                                       Gs_got, grid, s_bp[1:3], ρ, U.u, U.v, U.w, wˢ₁, cs[1:3], Val(-1), Val(false), nothing)
            for n in 1:3
                ref = Array(interior(Gs_ref[n])); got = Array(interior(Gs_got[n]))
                scale = max(maximum(abs, ref), one(FT))
                @test isapprox(got, ref; rtol=32 * eps(FT), atol=32 * eps(FT) * scale)
            end

            # Non-5th-order WENO7 + ZFlatGrid fallback (:xyz path)
            s7 = ntuple(_ -> materialize_advection(WENO(FT; order=7, bounds=(zero(FT), one(FT)), time_discretization=td_aiva), grid), 2)
            update_bounds_preserving_limiters!(s7, grid, cs[1:2])
            G7_ref = ntuple(_ -> CenterField(grid), 2)
            G7_got = ntuple(_ -> CenterField(grid), 2)
            for n in 1:2
                Oceananigans.Utils.launch!(arch, grid, :xyz, _test_ref_rho_div!, G7_ref[n], grid, s7[n], ρ, U, cs[n])
            end
            batched_tracer_flux_divergence!(G7_got, grid, s7, U, cs[1:2]; density=ρ)
            for n in 1:2
                ref = Array(interior(G7_ref[n])); got = Array(interior(G7_got[n]))
                scale = max(maximum(abs, ref), one(FT))
                @test isapprox(got, ref; rtol=32 * eps(FT), atol=32 * eps(FT) * scale)
            end

            zflat = RectilinearGrid(arch, FT; size=(16, 8), halo=(5, 5), x=(0, 1), y=(0, 1),
                                    topology=(Periodic, Periodic, Flat))
            U_zf = (u = XFaceField(zflat), v = YFaceField(zflat), w = ZFaceField(zflat))
            set!(U_zf.u, (x, y) -> 0.5 * sin(2π * x)); set!(U_zf.v, (x, y) -> -0.4 * cos(2π * y))
            foreach(fill_halo_regions!, U_zf)
            cz = ntuple(n -> (f = CenterField(zflat); set!(f, (x, y) -> 0.5 + 0.3 * sin(2π * n * x)); fill_halo_regions!(f); f), 2)
            sz = ntuple(_ -> materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT))), zflat), 2)
            update_bounds_preserving_limiters!(sz, zflat, cz)
            Gz_ref = ntuple(_ -> CenterField(zflat), 2); Gz_got = ntuple(_ -> CenterField(zflat), 2)
            for n in 1:2
                Oceananigans.Utils.launch!(arch, zflat, :xyz, _test_single_div!, Gz_ref[n], zflat, sz[n], U_zf, cz[n])
            end
            batched_tracer_flux_divergence!(Gz_got, zflat, sz, U_zf, cz; sign=Val(1))
            for n in 1:2
                @test isapprox(Array(interior(Gz_got[n])), Array(interior(Gz_ref[n])); rtol=32 * eps(FT), atol=32 * eps(FT))
            end

            # Stretched vertical grid parity
            z_faces = FT.(collect(range(0, 1, length=13)).^1.4)
            sgrid = RectilinearGrid(arch, FT; size=(16, 8, 12), halo=(5, 5, 5),
                                    x=(0, 1), y=(0, 1), z=z_faces,
                                    topology=(Periodic, Periodic, Bounded))
            U_s = (u = XFaceField(sgrid), v = YFaceField(sgrid), w = ZFaceField(sgrid))
            set!(U_s.u, (x, y, z) -> 0.5 * sin(2π * x)); set!(U_s.v, (x, y, z) -> -0.3 * cos(2π * y)); set!(U_s.w, (x, y, z) -> 0.8 * sin(π * z))
            foreach(fill_halo_regions!, U_s)
            cs_s = ntuple(n -> (f = CenterField(sgrid); set!(f, (x, y, z) -> 0.5 + 0.3 * sin(2π * x) * sin(π * n * z)); fill_halo_regions!(f); f), 2)
            ss_s = ntuple(_ -> materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT)), time_discretization=td_aiva), sgrid), 2)
            update_bounds_preserving_limiters!(ss_s, sgrid, cs_s)
            Gs_s_ref = ntuple(_ -> CenterField(sgrid), 2); Gs_s_got = ntuple(_ -> CenterField(sgrid), 2)
            for n in 1:2
                Oceananigans.Utils.launch!(arch, sgrid, :xyz, _test_single_div!, Gs_s_ref[n], sgrid, ss_s[n], U_s, cs_s[n])
            end
            batched_tracer_flux_divergence!(Gs_s_got, sgrid, ss_s, U_s, cs_s; sign=Val(1))
            for n in 1:2
                ref = Array(interior(Gs_s_ref[n])); got = Array(interior(Gs_s_got[n]))
                @test isapprox(got, ref; rtol=32 * eps(FT), atol=32 * eps(FT) * max(maximum(abs, ref), one(FT)))
            end

            # ActiveInteriorIBG large dry-cell values (1e6) and sentinel preservation for BOTH limiters and divergence
            active_ibg = ImmersedBoundaryGrid(
                RectilinearGrid(arch, FT; size=(16, 8, 10), halo=(5, 5, 5),
                                x=(0, 1), y=(0, 1), z=(0, 1),
                                topology=(Periodic, Periodic, Bounded)),
                GridFittedBottom((x, y) -> 0.35 + 0.1 * sin(2π * x));
                active_cells_map=true)
            U_ibg = (u = XFaceField(active_ibg), v = YFaceField(active_ibg), w = ZFaceField(active_ibg))
            set!(U_ibg.u, (x, y, z) -> 0.5 * sin(2π * x))
            set!(U_ibg.v, (x, y, z) -> -0.4 * cos(2π * y))
            set!(U_ibg.w, (x, y, z) -> -0.3 * sin(π * z))
            foreach(mask_immersed_field!, U_ibg)
            foreach(fill_halo_regions!, U_ibg)

            dry_sentinel = FT(777)
            c_ibg = ntuple(2) do n
                f = CenterField(active_ibg)
                set!(f, (x, y, z) -> z < 0.35 + 0.1 * sin(2π * x) ? FT(1e6) : FT(0.2 * n) + FT(0.3) * sin(2π * x) * sin(π * z))
                fill_halo_regions!(f)
                f
            end
            for extrap in (MinmodExtrapolation(), BottomExtrapolation())
                s_ibg_ref = ntuple(_ -> materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT)), boundary_extrapolation=extrap), active_ibg), 2)
                s_ibg_got = ntuple(_ -> materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT)), boundary_extrapolation=extrap), active_ibg), 2)
                for n in 1:2
                    fill!(parent(s_ibg_ref[n].bounds.limiter), dry_sentinel)
                    fill!(parent(s_ibg_got[n].bounds.limiter), dry_sentinel)
                    update_bounds_preserving_limiter!(s_ibg_ref[n], active_ibg, c_ibg[n])
                end
                update_bounds_preserving_limiters!(s_ibg_got, active_ibg, c_ibg)
                for n in 1:2
                    ref_θ = Array(interior(s_ibg_ref[n].bounds.limiter))
                    got_θ = Array(interior(s_ibg_got[n].bounds.limiter))
                    @test got_θ == ref_θ
                end

                G_ibg_ref = ntuple(_ -> CenterField(active_ibg), 2)
                G_ibg_got = ntuple(_ -> CenterField(active_ibg), 2)
                for n in 1:2
                    fill!(parent(G_ibg_ref[n]), dry_sentinel)
                    fill!(parent(G_ibg_got[n]), dry_sentinel)
                    Oceananigans.Utils.launch!(arch, active_ibg, :xyz, _test_single_div!, G_ibg_ref[n], active_ibg, s_ibg_ref[n], U_ibg, c_ibg[n])
                end
                batched_tracer_flux_divergence!(G_ibg_got, active_ibg, s_ibg_got, U_ibg, c_ibg; sign=Val(1))
                cpu_ibg = Oceananigans.Architectures.on_architecture(CPU(), active_ibg)
                for n in 1:2
                    ref_G = Array(interior(G_ibg_ref[n]))
                    got_G = Array(interior(G_ibg_got[n]))
                    for k in 1:10, j in 1:8, i in 1:16
                        if !immersed_cell(i, j, k, cpu_ibg)
                            @test isfinite(got_G[i, j, k])
                            @test isapprox(got_G[i, j, k], ref_G[i, j, k]; rtol=32 * eps(FT), atol=32 * eps(FT))
                        else
                            @test got_G[i, j, k] === dry_sentinel
                        end
                    end
                end
            end

            # Periodic Z, XFlat, YFlat, and 1D (Flat, Flat, Bounded) parity
            for (topo, sz_t, halo_t, coords) in (
                ((Periodic, Periodic, Periodic), (8, 8, 8), (5, 5, 5), (; x=(0, 1), y=(0, 1), z=(0, 1))),
                ((Flat, Periodic, Bounded),      (8, 8),    (5, 5),    (; y=(0, 1), z=(0, 1))),
                ((Periodic, Flat, Bounded),      (8, 8),    (5, 5),    (; x=(0, 1), z=(0, 1))),
                ((Flat, Flat, Bounded),          (8,),      (5,),      (; z=(0, 1))),
            )
                gt = RectilinearGrid(arch, FT; size=sz_t, halo=halo_t, topology=topo, coords...)
                Ut = (u = XFaceField(gt), v = YFaceField(gt), w = ZFaceField(gt))
                set!(Ut.u, FT(0.4)); set!(Ut.v, FT(-0.3)); set!(Ut.w, (args...) -> FT(0.5) * sin(FT(2π) * last(args)))
                foreach(fill_halo_regions!, Ut)
                ct = ntuple(n -> (f = CenterField(gt); set!(f, (args...) -> FT(0.5) + FT(0.3) * sin(FT(2π) * n * last(args))); fill_halo_regions!(f); f), 2)
                st_ref = ntuple(_ -> materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT)), time_discretization=td_aiva), gt), 2)
                st_got = ntuple(_ -> materialize_advection(WENO(FT; order=5, bounds=(zero(FT), one(FT)), time_discretization=td_aiva), gt), 2)
                foreach((s, c) -> update_bounds_preserving_limiter!(s, gt, c), st_ref, ct)
                update_bounds_preserving_limiters!(st_got, gt, ct)
                for n in 1:2
                    @test Array(parent(st_got[n].bounds.limiter)) == Array(parent(st_ref[n].bounds.limiter))
                end
                Gt_ref = ntuple(_ -> CenterField(gt), 2); Gt_got = ntuple(_ -> CenterField(gt), 2)
                for n in 1:2
                    Oceananigans.Utils.launch!(arch, gt, :xyz, _test_single_div!, Gt_ref[n], gt, st_ref[n], Ut, ct[n])
                end
                batched_tracer_flux_divergence!(Gt_got, gt, st_got, Ut, ct; sign=Val(1))
                for n in 1:2
                    ref = Array(interior(Gt_ref[n])); got = Array(interior(Gt_got[n]))
                    @test isapprox(got, ref; rtol=32 * eps(FT), atol=32 * eps(FT) * max(maximum(abs, ref), one(FT)))
                end
            end
        end
    end
end

# The value in the upwind cell `c₀`, chosen by its index, and its limiter `θ₀`
function limited_by_index(ĉ, velocity, upwind, downwind, c, θ)
    c₀, θ₀ = velocity > 0 ? (c[upwind...], θ[upwind...]) : (c[downwind...], θ[downwind...])
    return θ₀ * (ĉ - c₀) + c₀
end

# (the compiler may round a reconstruction differently in another function)
function limiter_is_upwind(grid, scheme, velocity, c, i, j, k)
    θ, side = scheme.bounds.limiter, bias(velocity)
    same(a, b) = isapprox(a, b; atol = 16 * eps(eltype(grid)), nans = true)
    return same(upwind_reconstructed_tracer_x(i, j, k, grid, scheme, velocity, c),
                limited_by_index(biased_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme, side, c), velocity, (i-1, j, k), (i, j, k), c, θ)) &&
           same(upwind_reconstructed_tracer_y(i, j, k, grid, scheme, velocity, c),
                limited_by_index(biased_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme, side, c), velocity, (i, j-1, k), (i, j, k), c, θ)) &&
           same(upwind_reconstructed_tracer_z(i, j, k, grid, scheme, velocity, c),
                limited_by_index(biased_interpolate_zᶜᶜᶠ(i, j, k, grid, scheme, side, c), velocity, (i, j, k-1), (i, j, k), c, θ))
end

# Arguments of a kernel go through `Adapt.adapt`, so each number and array has to be in the same field after it
@testset "An adapted bounds-preserving scheme is the same scheme [$FT]" for FT in (Float32, Float64)
    grid = RectilinearGrid(CPU(), FT; size=(12, 12, 12), halo=(6, 6, 6), extent=(1, 1, 1), topology=(Periodic, Periodic, Periodic))
    scheme = materialize_advection(WENO(FT; order=5, bounds=(0, 1000), maximum_courant_number=0.4), grid)
    c, U = CenterField(grid), (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
    set!(c, (x, y, z) -> x < 0.4 ? 0 : exp(3x) * (1 + sinpi(6y) * cospi(4z) / 2))
    foreach((field, value) -> set!(field, value), U, (1, 0.7, -0.3))
    foreach(fill_halo_regions!, (c, U...))
    update_bounds_preserving_limiter!(scheme, grid, c)
    fill_halo_regions!(scheme.bounds.limiter)
    @test any(<(1), interior(scheme.bounds.limiter))

    adapted = Adapt.adapt(Array, scheme)
    for name in (:minimum_value, :maximum_value, :maximum_courant_number, :harmless_distance)
        @test getfield(adapted.bounds, name) === getfield(scheme.bounds, name)
    end
    @test adapted.bounds.limiter isa AbstractArray && parent(adapted.bounds.limiter) == parent(scheme.bounds.limiter)
    @test isnothing(adapted.bounds.lines)
    for i in 1:12, j in 1:12, k in (1, 6, 12)
        @test bounds_preserving_limiter(i, j, k, grid, adapted, c) === bounds_preserving_limiter(i, j, k, grid, scheme, c)
        @test div_Uc(i, j, k, grid, adapted, U, c) === div_Uc(i, j, k, grid, scheme, U, c)
    end
end

# Three stencils through the cell (8, 8, 8), as an array
struct StencilsOfACell{FT} <: AbstractArray{FT, 3}
    center :: Base.RefValue{FT}
    arms :: Matrix{FT} # the value `m - 8` cells from the center along dimension `d` is `arms[d, m]`
end
Base.size(::StencilsOfACell) = (15, 15, 15)
Base.getindex(c::StencilsOfACell, i::Int, j::Int, k::Int) =
    i != 8 ? c.arms[1, i] : j != 8 ? c.arms[2, j] : k != 8 ? c.arms[3, k] : c.center[]

# Values around a cell in the corners of the window that `harmless_slope` allows, stretched by `scale`, and some outside of it.
# Returns how many limiters differ in any bit from those that only leave out constant stencils, and the part of all stencils that is left out.
function limiters_beside_harmless_stencils(rng, grid, scheme::WENO{N, FT}; scale=1, cells=20_000, special_values=()) where {N, FT}
    cᵐⁱⁿ, cᵐᵃˣ = scheme.bounds.minimum_value, scheme.bounds.maximum_value
    c = StencilsOfACell(Ref(zero(FT)), zeros(FT, 3, 15))
    any_size(from, to) = rand(rng, (-1, 1)) * FT(2)^(from + (to - from) * rand(rng, FT))
    different, left_out = 0, 0

    for n in 1:cells
        c.center[] = cᵢ = (any_size(-56, 4),                                                   # about what tracers are
                           any_size(-110, -66),                                                # below ε₂
                           rand(rng, (cᵐⁱⁿ, zero(FT), -zero(FT), isfinite(cᵐᵃˣ) ? cᵐᵃˣ : zero(FT))), # at a bound
                           (isfinite(cᵐᵃˣ) ? cᵐᵃˣ : zero(FT)) + any_size(-24, 0),              # close to a bound, on either side
                           any_size(10, 90))[mod1(n, 5)]
        slope = scale * Oceananigans.Advection.harmless_slope(scheme, cᵢ)
        for d in 1:3, m in 1:15
            corner = cᵢ + rand(rng, (-1, -1, 0, 1, 1, 2rand(rng, FT) - 1)) * abs(m - 8) * slope
            far = rand(rng) < 0.02
            c.arms[d, m] = far ? cᵢ * (1 + 3rand(rng, FT)) : corner
            isempty(special_values) || rand(rng) < 0.05 && (c.arms[d, m] = rand(rng, special_values))
        end

        reference = bounds_preserving_limiter(8, 8, 8, grid, scheme, c, Val(false), nothing)
        limiter = bounds_preserving_limiter(8, 8, 8, grid, scheme, c, Val(false), FT(slope))
        different += !isequal(reference, limiter)
        left_out += count(1:3) do d
            ψₛ = Oceananigans.Advection.centered_stencil_values(8, 8, 8, grid, scheme, Val(d), c, cᵢ)
            Oceananigans.Advection.is_harmless(ψₛ, cᵢ, FT(slope))
        end
    end

    return different, left_out / 3cells
end

# For order 3 and Courant numbers up to 1/4, nothing is given away but the 1 % that is left for rounding: with neighbors at equal distances
# on both sides of the cell, both faces are half that distance away from it. So this test sees a slope that is 2 % too large.
@testset "The harmless slope of order 3 is as large as it can be [$FT, Courant number $maximum_courant_number]" for FT in (Float32, Float64), maximum_courant_number in (0.1, 1//4)
    grid = RectilinearGrid(CPU(), FT; size=(15, 15, 15), halo=(6, 6, 6), extent=(1, 1, 1), topology=(Periodic, Periodic, Bounded))
    scheme = WENO(FT; order=3, bounds=(0.0, Inf), maximum_courant_number, weight_computation=Oceananigans.Utils.NormalDivision)
    for cᵢ in FT.((1, 0.3, 7e-5, 2e-12, 3e4)), (scale, changes) in ((0.999, false), (1, false), (1.005, false), (1.02, true))
        slope = FT(scale) * Oceananigans.Advection.harmless_slope(scheme, cᵢ)
        c = StencilsOfACell(Ref(cᵢ), fill(cᵢ, 3, 15))
        c.arms[1, 7], c.arms[1, 9] = cᵢ + prevfloat(slope), cᵢ - prevfloat(slope)
        θ = bounds_preserving_limiter(8, 8, 8, grid, scheme, c, Val(false), nothing)
        @test bounds_preserving_limiter(8, 8, 8, grid, scheme, c, Val(false), slope) == 1
        @test (θ == 1) != changes
    end
end

# The worst case that a search over 10⁹ stencils found: neighbors at the end of the window take the inner value to 0.99 of the distance from
# the bound. 1 % farther away they still change nothing, and at 1.05 % they do.
@testset "The worst stencil of order 3 [Courant number $maximum_courant_number]" for maximum_courant_number in (0.1, 0.2, 1//4)
    grid = RectilinearGrid(CPU(), Float32; size=(15, 15, 15), halo=(6, 6, 6), extent=(1, 1, 1), topology=(Periodic, Periodic, Bounded))
    scheme = WENO(Float32; order=3, bounds=(-1.0, 1.0), maximum_courant_number, weight_computation=Oceananigans.Utils.NormalDivision)
    cᵢ, c⁻, c⁺ = 7.514309f-5, 1.9799263f0, -1.9797761f0
    slope = Oceananigans.Advection.harmless_slope(scheme, cᵢ)
    @test abs(c⁻ - cᵢ) ≤ slope && abs(c⁺ - cᵢ) ≤ slope && slope < 1.0001f0 * abs(c⁺ - cᵢ)
    for (scale, changes) in ((1, false), (1.01, false), (1.0105, true))
        c = StencilsOfACell(Ref(cᵢ), fill(cᵢ, 3, 15))
        c.arms[1, 7], c.arms[1, 9] = cᵢ + Float32(scale) * (c⁻ - cᵢ), cᵢ + Float32(scale) * (c⁺ - cᵢ)
        θ = bounds_preserving_limiter(8, 8, 8, grid, scheme, c, Val(false), nothing)
        @test (θ == 1) != changes
        @test bounds_preserving_limiter(8, 8, 8, grid, scheme, c, Val(false), 1.1f0 * slope) == 1
    end
end

# Zero at a bound, one far from it, and in between in cells that are closer to it than a few ε₂. NaN and infinite values have to give NaN.
@testset "The factor of a cell whose directions are all left out [$FT, order $order, $bounds]" for FT in (Float32, Float64), order in (3, 5, 9), bounds in ((0.0, Inf), (0.0, 1.0), (-1.0, 1.0), (-Inf, 0.5))
    grid = RectilinearGrid(CPU(), FT; size=(15, 15, 15), halo=(6, 6, 6), extent=(1, 1, 1), topology=(Periodic, Periodic, Bounded))
    scheme = WENO(FT; order, bounds, weight_computation=Oceananigans.Utils.NormalDivision)
    limiter(c, slope) = bounds_preserving_limiter(8, 8, 8, grid, scheme, c, Val(false), slope)
    at_bounds = FT.(filter(isfinite, bounds))
    near_bounds = [bound + sign * FT(distance) for bound in at_bounds, sign in (-1, 1), distance in (1e-45, 1e-30, 1e-22, 5e-21, 2e-20, 3e-20, 5e-20, 1e-18, 1e-17, 1e-3)]
    cells = FT[at_bounds..., -zero(FT), nextfloat.(at_bounds)..., prevfloat.(at_bounds)..., near_bounds..., 0.3, 7e-5, -0.2, 1e18, -1e30, NaN, Inf, -Inf]
    for cᵢ in cells, neighbor in FT[cᵢ, NaN, Inf, -Inf, 1e19, 1e-45, -0.0]
        slope = Oceananigans.Advection.harmless_slope(scheme, cᵢ)
        c = StencilsOfACell(Ref(cᵢ), fill(cᵢ, 3, 15))
        c.arms[3, 9] = neighbor
        θ = limiter(c, nothing)
        @test isequal(limiter(c, slope), θ) # `isequal`, because NaN has to stay NaN and -0.0 isn't 0.0

        isequal(neighbor, cᵢ) && isfinite(cᵢ) || continue
        distance = minimum(abs, cᵢ .- at_bounds)
        @test distance == 0 ? isequal(θ, zero(FT)) : distance < 4e-20 || θ == 1
    end
end

@testset "The farthest reconstruction of each order" begin
    @test Float64.(Oceananigans.Advection.farthest_reconstruction.(2:6)) ≈ [1//2, 11//6, 29//6, 337//30, 737//30]
end

@testset "Stencils close to their cell are left out, and no limiter changes [$FT, order $order, $bounds]" for FT in (Float32, Float64), order in (3, 5, 7, 9, 11),
                                                                                    (bounds, maximum_courant_number) in (((0.0, Inf), 5//18), ((0.0, 1.0), 5//18), ((0.0, 1.0), 0.1), ((-1.0, 1.0), 0.1), ((0.2, 0.7), 0.45), ((-Inf, 0.5), 5//18))
    grid = RectilinearGrid(CPU(), FT; size=(15, 15, 15), halo=(6, 6, 6), extent=(1, 1, 1), topology=(Periodic, Periodic, Bounded))
    scheme = WENO(FT; order, bounds, maximum_courant_number, weight_computation=Oceananigans.Utils.NormalDivision)
    rng = MersenneTwister(order)

    different, left_out = limiters_beside_harmless_stencils(rng, grid, scheme)
    @test different == 0
    @test left_out > (order == 11 ? 0.25 : 0.3) # each of the order - 1 neighbors may be one of the values far away

    # infinities, NaN, zeros of both signs, denormals, and values whose squares overflow
    special_values = FT.((NaN, Inf, -Inf, 0, -0.0, 1e-45, 1e19, 1e30))
    different, _ = limiters_beside_harmless_stencils(rng, grid, scheme; special_values)
    @test different == 0

    # These tests see a slope that is too large. It has to be some times too large, because the proof takes the farthest of all
    # stencils, and the weights of WENO prefer others: that stencil is the roughest one.
    if order ≤ 5 && maximum_courant_number == 5//18
        different, _ = limiters_beside_harmless_stencils(rng, grid, scheme; scale=order - 1, cells=100_000)
        @test different > 0
    end

    # nothing is left out where the stencil doesn't fit into the domain
    c = CenterField(grid)
    set!(c, 0.3)
    @test bounds_preserving_limiter(8, 8, 1, grid, scheme, c) == bounds_preserving_limiter(8, 8, 1, grid, scheme, c, Val(false), nothing)
end

@testset "The limiter is that of the upwind cell, also without wind and beside cells without a value" begin
    for FT in float_types, topology in ((Periodic, Periodic, Periodic), (Bounded, Bounded, Bounded))
        grid = RectilinearGrid(CPU(), FT; size=(4, 5, 6), halo=(4, 4, 3), extent=(1, 1, 1), topology)
        scheme = materialize_advection(WENO(FT; order=5, bounds=(0, 1)), grid)
        c = CenterField(grid)
        set!(c, (x, y, z) -> rand())
        fill_halo_regions!(c)
        set!(scheme.bounds.limiter, (x, y, z) -> rand(Bool) ? NaN : rand())

        for velocity in FT[1, -1, 0, -0.0, NaN]
            @test all(limiter_is_upwind(grid, scheme, velocity, c, i, j, k) for i in 1:5, j in 1:6, k in 1:7)
        end
    end
end

@testset "Limiters are smooth storage" begin
    grid = RectilinearGrid(CPU(); size = (8, 8, 8), extent = (1, 1, 1), halo = (4, 4, 4))
    limited = Oceananigans.Advection.materialize_advection(WENO(order = 5, bounds = (0, 1)), grid)
    storage = Oceananigans.Utils.smooth_storage
    @test storage(limited) === (limited.bounds.limiter,)
    @test storage(WENO(order = 5)) === storage(Centered()) === storage(nothing) === storage(1) === ()
    @test storage((; a = limited, b = (Centered(), limited))) === ((limited.bounds.limiter,), ((), (limited.bounds.limiter,)))
end
