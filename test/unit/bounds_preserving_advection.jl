include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: div_Uc, materialize_advection, update_advection!, bounds_preserving_limiter,
                              update_bounds_preserving_limiter!, biased_interpolate_xᶠᶜᶜ, biased_interpolate_yᶜᶠᶜ,
                              biased_interpolate_zᶜᶜᶠ, LeftBias, RightBias, paired_tracer_flux_divergence,
                              advection_workgroup
using Oceananigans.ImmersedBoundaries: GridFittedVerticalBoundaries
using Oceananigans.TimeSteppers: AdaptiveVerticallyImplicitDiscretization, ExplicitTimeDiscretization
using Oceananigans.Operators: Vᶜᶜᶜ
using KernelAbstractions: @kernel, @index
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
                end
            end
        end
    end
end
