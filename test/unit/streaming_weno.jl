include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: WENO, materialize_advection, update_bounds_preserving_limiter!,
                              streaming_vertical_weno_flux_divergence!,
                              horizontal_weno_flux_divergence!,
                              tracer_weno_flux_divergence!,
                              div_Uc, _advective_tracer_flux_x, _advective_tracer_flux_y, _advective_tracer_flux_z,
                              bounded_tracer_flux_divergence_x, bounded_tracer_flux_divergence_y, bounded_tracer_flux_divergence_z
using Oceananigans.Grids: inactive_cell
using Oceananigans.TimeSteppers: AdaptiveVerticallyImplicitDiscretization

@kernel function _reference_vertical_unbounded!(output, grid, scheme, w, c)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶜᶜᶜ(i, j, k, grid) * δzᵃᵃᶜ(i, j, k, grid, _advective_tracer_flux_z, scheme, w, c)
end

@kernel function _reference_vertical_bounded!(output, grid, scheme, w, c)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶜᶜᶜ(i, j, k, grid) * bounded_tracer_flux_divergence_z(i, j, k, grid, scheme, 1, w, c)
end

@kernel function _reference_horizontal_unbounded!(output, grid, scheme, u, v, c)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, _advective_tracer_flux_x, scheme, u, c) +
                                                         δyᵃᶜᵃ(i, j, k, grid, _advective_tracer_flux_y, scheme, v, c))
end

@kernel function _reference_horizontal_bounded!(output, grid, scheme, u, v, c)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶜᶜᶜ(i, j, k, grid) * (bounded_tracer_flux_divergence_x(i, j, k, grid, scheme, 1, u, c) +
                                                         bounded_tracer_flux_divergence_y(i, j, k, grid, scheme, 1, v, c))
end

@kernel function _reference_tracer_divergence!(output, grid, scheme, velocities, c)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = div_Uc(i, j, k, grid, scheme, velocities, c)
end

function build_test_grid(arch, FT, grid_size, grid_topology, stretched::Bool; halo=(4, 4, 4))
    Nx, Ny, Nz = grid_size
    if stretched
        x_faces = FT[(i / Nx)^1.2 for i in 0:Nx]
        z_faces = FT[-1 + 2 * (k / Nz)^1.5 for k in 0:Nz]
        return RectilinearGrid(arch, FT; size=grid_size, x=x_faces, y=(0, 1), z=z_faces, topology=grid_topology, halo)
    else
        return RectilinearGrid(arch, FT; size=grid_size, extent=(1, 1, 1), topology=grid_topology, halo)
    end
end

function initialize_test_fields!(u, v, w, c, FT)
    set!(c, (x, y, z) -> FT(0.5 + 0.3 * sin(2π * x) * cos(2π * y) + 0.15 * sin(3π * z) + (x > 0.45 && z > 0.2 ? 0.25 : -0.1)))
    set!(u, (x, y, z) -> FT(0.4 * cos(2π * y) - 0.2 * sin(2π * z)))
    set!(v, (x, y, z) -> FT(-0.3 * sin(2π * x) + 0.25 * cos(2π * z)))
    set!(w, (x, y, z) -> FT(0.5 * sin(2π * x) * cos(2π * z) - 0.15))
    foreach(fill_halo_regions!, (u, v, w, c))
    return nothing
end

@testset "Opt-in z-streaming and async horizontal WENO5" begin
    grid_cases = (
        ((13, 17, 19), (Periodic, Periodic, Bounded),  false),
        ((13, 17, 19), (Periodic, Periodic, Bounded),  true),
        ((37, 29, 17), (Bounded,  Bounded,  Periodic), false),
        ((37, 29, 17), (Periodic, Bounded,  Bounded),  true),
    )

    for arch in archs, FT in float_types
        @testset "Vertical streaming & horizontal async parity [$(typeof(arch)), $FT]" begin
            tolerance = 16 * eps(FT)

            for (grid_size, grid_topology, stretched) in grid_cases
                grid = build_test_grid(arch, FT, grid_size, grid_topology, stretched)
                u, v, w, c = XFaceField(grid), YFaceField(grid), ZFaceField(grid), CenterField(grid)
                initialize_test_fields!(u, v, w, c, FT)
                velocities = (; u, v, w)

                for bounded in (false, true)
                    raw_scheme = bounded ? WENO(FT; order=5, bounds=(0, 1)) : WENO(FT; order=5)
                    scheme = materialize_advection(raw_scheme, grid)
                    bounded && update_bounds_preserving_limiter!(scheme, grid, c)

                    vertical_streaming_output = CenterField(grid)
                    vertical_reference_output = CenterField(grid)
                    streaming_vertical_weno_flux_divergence!(vertical_streaming_output, grid, scheme, w, c)
                    launch!(arch, grid, :xyz, bounded ? _reference_vertical_bounded! : _reference_vertical_unbounded!,
                            vertical_reference_output, grid, scheme, w, c)

                    stream_array = Array(interior(vertical_streaming_output))
                    reference_array = Array(interior(vertical_reference_output))
                    @test isapprox(stream_array, reference_array; rtol=tolerance, atol=tolerance)

                    accumulated_output = CenterField(grid)
                    set!(accumulated_output, (x, y, z) -> FT(1.25))
                    streaming_vertical_weno_flux_divergence!(accumulated_output, grid, scheme, w, c; accumulate=true)
                    @test isapprox(Array(interior(accumulated_output)), FT(1.25) .+ reference_array; rtol=tolerance, atol=tolerance)

                    horizontal_async_output = CenterField(grid)
                    horizontal_reference_output = CenterField(grid)
                    horizontal_weno_flux_divergence!(horizontal_async_output, grid, scheme, u, v, c; use_async=true)
                    launch!(arch, grid, :xyz, bounded ? _reference_horizontal_bounded! : _reference_horizontal_unbounded!,
                            horizontal_reference_output, grid, scheme, u, v, c)
                    @test isapprox(Array(interior(horizontal_async_output)), Array(interior(horizontal_reference_output)); rtol=tolerance, atol=tolerance)

                    three_dimensional_reference = CenterField(grid)
                    launch!(arch, grid, :xyz, _reference_tracer_divergence!, three_dimensional_reference, grid, scheme, velocities, c)
                    three_dimensional_reference_array = Array(interior(three_dimensional_reference))

                    for (vertical_streaming, async_horizontal) in ((false, false), (true, false), (false, true), (true, true))
                        combined_output = CenterField(grid)
                        tracer_weno_flux_divergence!(combined_output, grid, scheme, velocities, c;
                                                     vertical_streaming, async_horizontal)
                        @test isapprox(Array(interior(combined_output)), three_dimensional_reference_array; rtol=tolerance, atol=tolerance)
                    end
                end
            end

            @testset "Environment toggles drive tracer_weno_flux_divergence! [$(typeof(arch)), $FT]" begin
                grid = build_test_grid(arch, FT, (13, 17, 19), (Periodic, Periodic, Bounded), false)
                u, v, w, c = XFaceField(grid), YFaceField(grid), ZFaceField(grid), CenterField(grid)
                initialize_test_fields!(u, v, w, c, FT)
                velocities = (; u, v, w)
                scheme = materialize_advection(WENO(FT; order=5), grid)

                reference_output = CenterField(grid)
                launch!(arch, grid, :xyz, _reference_tracer_divergence!, reference_output, grid, scheme, velocities, c)
                reference_array = Array(interior(reference_output))

                for (streaming_env, async_env) in ((nothing, nothing), ("1", "0"), ("0", "1"), ("1", "1"))
                    withenv("OCEANANIGANS_WENO5_Z_STREAMING" => streaming_env,
                            "OCEANANIGANS_WENO5_CP_ASYNC"    => async_env) do
                        output = CenterField(grid)
                        tracer_weno_flux_divergence!(output, grid, scheme, velocities, c)
                        @test isapprox(Array(interior(output)), reference_array; rtol=tolerance, atol=tolerance)
                    end
                end
            end

            @testset "Shallow columns Nz in (1, 2, 3) [$(typeof(arch)), $FT]" begin
                for Nz in (1, 2, 3), vertical_topology in (Bounded, Periodic)
                    grid = build_test_grid(arch, FT, (9, 11, Nz), (Periodic, Periodic, vertical_topology), false)
                    w, c = ZFaceField(grid), CenterField(grid)
                    set!(c, (x, y, z) -> FT(0.5 + 0.25 * sin(2π * x) + 0.2 * cos(2π * z)))
                    set!(w, (x, y, z) -> FT(0.3 * sin(2π * y) - 0.1))
                    foreach(fill_halo_regions!, (w, c))

                    for bounded in (false, true)
                        scheme = materialize_advection(bounded ? WENO(FT; order=5, bounds=(0, 1)) : WENO(FT; order=5), grid)
                        bounded && update_bounds_preserving_limiter!(scheme, grid, c)

                        streaming_output = CenterField(grid)
                        reference_output = CenterField(grid)
                        streaming_vertical_weno_flux_divergence!(streaming_output, grid, scheme, w, c)
                        launch!(arch, grid, :xyz, bounded ? _reference_vertical_bounded! : _reference_vertical_unbounded!,
                                reference_output, grid, scheme, w, c)
                        @test isapprox(Array(interior(streaming_output)), Array(interior(reference_output)); rtol=tolerance, atol=tolerance)
                    end
                end
            end

            @testset "Open boundary topologies [$(typeof(arch)), $FT]" begin
                for grid_topology in ((Periodic, (Closed, Open), (Open, Closed)), (Open, Open, Open))
                    grid = build_test_grid(arch, FT, (13, 17, 19), grid_topology, false)
                    u, v, w, c = XFaceField(grid), YFaceField(grid), ZFaceField(grid), CenterField(grid)
                    initialize_test_fields!(u, v, w, c, FT)
                    velocities = (; u, v, w)
                    scheme = materialize_advection(WENO(FT; order=5), grid)

                    reference_output = CenterField(grid)
                    launch!(arch, grid, :xyz, _reference_tracer_divergence!, reference_output, grid, scheme, velocities, c)
                    reference_array = Array(interior(reference_output))

                    output = CenterField(grid)
                    tracer_weno_flux_divergence!(output, grid, scheme, velocities, c; vertical_streaming=true, async_horizontal=true)
                    @test isapprox(Array(interior(output)), reference_array; rtol=tolerance, atol=tolerance)
                end
            end

            @testset "ImmersedBoundaryGrid active_cells_map leaves solid cells untouched [$(typeof(arch)), $FT]" begin
                underlying_grid = RectilinearGrid(arch, FT; size=(13, 17, 19), x=(0, 1), y=(0, 1), z=(-1, 0),
                                                  topology=(Periodic, Periodic, Bounded), halo=(4, 4, 4))
                bottom(x, y) = FT(-0.5 + 0.25 * sin(2π * x) * cos(2π * y))
                immersed_grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom); active_cells_map=true)

                u, v, w, c = XFaceField(immersed_grid), YFaceField(immersed_grid), ZFaceField(immersed_grid), CenterField(immersed_grid)
                initialize_test_fields!(u, v, w, c, FT)
                velocities = (; u, v, w)

                cpu_underlying = RectilinearGrid(CPU(), FT; size=(13, 17, 19), x=(0, 1), y=(0, 1), z=(-1, 0),
                                                 topology=(Periodic, Periodic, Bounded), halo=(4, 4, 4))
                cpu_immersed = ImmersedBoundaryGrid(cpu_underlying, GridFittedBottom(bottom))
                solid_mask = [inactive_cell(i, j, k, cpu_immersed) for i in 1:13, j in 1:17, k in 1:19]
                @test any(solid_mask) && any(.!solid_mask)

                sentinel = FT(99)
                for bounded in (false, true)
                    scheme = materialize_advection(bounded ? WENO(FT; order=5, bounds=(0, 1)) : WENO(FT; order=5), immersed_grid)
                    bounded && update_bounds_preserving_limiter!(scheme, immersed_grid, c)

                    streaming_output = CenterField(immersed_grid)
                    reference_output = CenterField(immersed_grid)
                    fill!(streaming_output, sentinel)
                    fill!(reference_output, sentinel)

                    streaming_vertical_weno_flux_divergence!(streaming_output, immersed_grid, scheme, w, c)
                    launch!(arch, immersed_grid, :xyz, bounded ? _reference_vertical_bounded! : _reference_vertical_unbounded!,
                            reference_output, immersed_grid, scheme, w, c)

                    stream_array = Array(interior(streaming_output))
                    reference_array = Array(interior(reference_output))
                    @test all(==(sentinel), stream_array[solid_mask])
                    @test isapprox(stream_array[.!solid_mask], reference_array[.!solid_mask]; rtol=tolerance, atol=tolerance)

                    combined_output = CenterField(immersed_grid)
                    combined_reference = CenterField(immersed_grid)
                    fill!(combined_output, sentinel)
                    fill!(combined_reference, sentinel)

                    tracer_weno_flux_divergence!(combined_output, immersed_grid, scheme, velocities, c;
                                                 vertical_streaming=true, async_horizontal=true)
                    launch!(arch, immersed_grid, :xyz, _reference_tracer_divergence!,
                            combined_reference, immersed_grid, scheme, velocities, c)

                    combined_array = Array(interior(combined_output))
                    combined_reference_array = Array(interior(combined_reference))
                    @test all(==(sentinel), combined_array[solid_mask])
                    @test isapprox(combined_array[.!solid_mask], combined_reference_array[.!solid_mask]; rtol=tolerance, atol=tolerance)
                end
            end

            @testset "ZeroField and BoundsPreservingWENO5 across all 4 modes [$(typeof(arch)), $FT]" begin
                grid = build_test_grid(arch, FT, (13, 17, 19), (Periodic, Periodic, Bounded), false)
                u, v, c = XFaceField(grid), YFaceField(grid), CenterField(grid)
                initialize_test_fields!(u, v, ZFaceField(grid), c, FT)

                # Unmaterialized BoundsPreservingWENO5 with ZeroField tracer must not crash
                unmaterialized_bounded = WENO(FT; order=5, bounds=(0, 1))
                for (vertical_streaming, async_horizontal) in ((false, false), (true, false), (false, true), (true, true))
                    output = CenterField(grid)
                    fill!(output, FT(7))
                    tracer_weno_flux_divergence!(output, grid, unmaterialized_bounded, (; u, v, w=ZeroField()), ZeroField();
                                                 vertical_streaming, async_horizontal)
                    @test all(iszero, Array(interior(output)))
                end

                # Materialized BoundsPreservingWENO5 with zero vertical velocity
                bounded_scheme = materialize_advection(WENO(FT; order=5, bounds=(0, 1)), grid)
                update_bounds_preserving_limiter!(bounded_scheme, grid, c)
                zero_vertical_velocities = (; u, v, w=ZeroField())
                reference_output = CenterField(grid)
                launch!(arch, grid, :xyz, _reference_tracer_divergence!, reference_output, grid, bounded_scheme, zero_vertical_velocities, c)
                reference_array = Array(interior(reference_output))

                for (vertical_streaming, async_horizontal) in ((false, false), (true, false), (false, true), (true, true))
                    output = CenterField(grid)
                    tracer_weno_flux_divergence!(output, grid, bounded_scheme, zero_vertical_velocities, c;
                                                 vertical_streaming, async_horizontal)
                    @test isapprox(Array(interior(output)), reference_array; rtol=tolerance, atol=tolerance)
                end
            end

            @testset "Non-WENO5 order fallbacks [$(typeof(arch)), $FT]" begin
                grid = build_test_grid(arch, FT, (13, 17, 19), (Periodic, Periodic, Bounded), false; halo=(5, 5, 5))
                u, v, w, c = XFaceField(grid), YFaceField(grid), ZFaceField(grid), CenterField(grid)
                initialize_test_fields!(u, v, w, c, FT)
                velocities = (; u, v, w)

                for order in (3, 7)
                    scheme = materialize_advection(WENO(FT; order), grid)
                    reference_output = CenterField(grid)
                    launch!(arch, grid, :xyz, _reference_tracer_divergence!, reference_output, grid, scheme, velocities, c)
                    reference_array = Array(interior(reference_output))

                    output = CenterField(grid)
                    tracer_weno_flux_divergence!(output, grid, scheme, velocities, c; vertical_streaming=true, async_horizontal=true)
                    @test isapprox(Array(interior(output)), reference_array; rtol=tolerance, atol=tolerance)
                end
            end

            @testset "Adaptive-implicit vertical discretization [$(typeof(arch)), $FT]" begin
                grid = build_test_grid(arch, FT, (13, 17, 19), (Periodic, Periodic, Bounded), true)
                w, c = ZFaceField(grid), CenterField(grid)
                set!(c, (x, y, z) -> FT(0.5 + 0.3 * sin(2π * x) + 0.2 * cos(3π * z)))
                set!(w, (x, y, z) -> FT(-1.5 * sin(π * z)))
                foreach(fill_halo_regions!, (w, c))

                time_discretization = AdaptiveVerticallyImplicitDiscretization(cfl=FT(0.5))
                time_discretization.Δt[] = FT(0.05)

                for bounded in (false, true)
                    raw_scheme = bounded ? WENO(FT; order=5, bounds=(0, 2), time_discretization) : WENO(FT; order=5, time_discretization)
                    scheme = materialize_advection(raw_scheme, grid)
                    bounded && update_bounds_preserving_limiter!(scheme, grid, c)

                    streaming_output = CenterField(grid)
                    reference_output = CenterField(grid)
                    streaming_vertical_weno_flux_divergence!(streaming_output, grid, scheme, w, c)
                    launch!(arch, grid, :xyz, bounded ? _reference_vertical_bounded! : _reference_vertical_unbounded!,
                            reference_output, grid, scheme, w, c)
                    @test isapprox(Array(interior(streaming_output)), Array(interior(reference_output)); rtol=tolerance, atol=tolerance)
                end
            end

            @testset "Flat vertical topology and zero horizontal velocity [$(typeof(arch)), $FT]" begin
                flat_grid = RectilinearGrid(arch, FT; size=(13, 17), extent=(1, 1), topology=(Periodic, Periodic, Flat), halo=(4, 4))
                flat_tracer = CenterField(flat_grid)
                set!(flat_tracer, (x, y) -> FT(sin(2π * x)))
                fill_halo_regions!(flat_tracer)
                flat_scheme = materialize_advection(WENO(FT; order=5), flat_grid)
                flat_output = CenterField(flat_grid)
                set!(flat_output, (x, y) -> FT(3))
                streaming_vertical_weno_flux_divergence!(flat_output, flat_grid, flat_scheme, ZeroField(), flat_tracer)
                @test all(iszero, Array(interior(flat_output)))

                periodic_grid = build_test_grid(arch, FT, (13, 17, 19), (Periodic, Periodic, Periodic), false)
                periodic_scheme = materialize_advection(WENO(FT; order=5), periodic_grid)
                zero_output = CenterField(periodic_grid)
                set!(zero_output, (x, y, z) -> FT(2))
                horizontal_weno_flux_divergence!(zero_output, periodic_grid, periodic_scheme, ZeroField(), ZeroField(), CenterField(periodic_grid); use_async=true)
                @test all(iszero, Array(interior(zero_output)))
            end

            if arch isa GPU && !isnothing(Base.get_extension(Oceananigans, :OceananigansCUDAExt))
                @testset "CUDA async tile eligibility guards [$FT]" begin
                    cuda_extension = Base.get_extension(Oceananigans, :OceananigansCUDAExt)
                    grid_halo1 = RectilinearGrid(arch, FT; size=(13, 17, 19), extent=(1, 1, 1), halo=(1, 1, 1))
                    grid_halo3 = RectilinearGrid(arch, FT; size=(13, 17, 19), extent=(1, 1, 1), halo=(3, 3, 3))
                    grid_halo4 = RectilinearGrid(arch, FT; size=(13, 17, 19), extent=(1, 1, 1), halo=(4, 4, 4))
                    other_grid = RectilinearGrid(arch, FT; size=(13, 17, 19), extent=(2, 2, 2), halo=(4, 4, 4))

                    weno5_unbounded = materialize_advection(WENO(FT; order=5), grid_halo3)
                    weno5_bounded   = materialize_advection(WENO(FT; order=5, bounds=(0, 1)), grid_halo4)

                    @test cuda_extension.async_horizontal_tile_supported(grid_halo3, weno5_unbounded, CenterField(grid_halo3))
                    @test cuda_extension.async_horizontal_tile_supported(grid_halo4, weno5_bounded,   CenterField(grid_halo4))

                    # Reject H=3 for BoundsPreservingWENO5 (requires H >= 4)
                    @test !cuda_extension.async_horizontal_tile_supported(grid_halo3, weno5_bounded, CenterField(grid_halo3))
                    # Reject ReducedFields, face fields, windowed fields, and mismatched grids
                    @test !cuda_extension.async_horizontal_tile_supported(grid_halo4, weno5_unbounded, Field{Center, Center, Nothing}(grid_halo4))
                    @test !cuda_extension.async_horizontal_tile_supported(grid_halo4, weno5_unbounded, Field{Nothing, Center, Center}(grid_halo4))
                    @test !cuda_extension.async_horizontal_tile_supported(grid_halo4, weno5_unbounded, XFaceField(grid_halo4))
                    @test !cuda_extension.async_horizontal_tile_supported(grid_halo4, weno5_unbounded, YFaceField(grid_halo4))
                    @test !cuda_extension.async_horizontal_tile_supported(grid_halo4, weno5_unbounded, ZFaceField(grid_halo4))
                    @test !cuda_extension.async_horizontal_tile_supported(grid_halo4, weno5_unbounded, Field{Center, Center, Center}(grid_halo4; indices=(2:5, :, :)))
                    @test !cuda_extension.async_horizontal_tile_supported(grid_halo4, weno5_unbounded, CenterField(other_grid))
                    @test !cuda_extension.async_horizontal_tile_supported(grid_halo4, weno5_unbounded, CenterField(grid_halo1))
                end
            end
        end
    end
end
