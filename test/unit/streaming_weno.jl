include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: WENO, materialize_advection, update_bounds_preserving_limiter!,
                              streaming_vertical_weno_flux_divergence!,
                              horizontal_weno_flux_divergence!,
                              tracer_weno_flux_divergence!,
                              streaming_vertical_momentum_weno_flux_divergence!,
                              horizontal_momentum_weno_flux_divergence!,
                              momentum_weno_flux_divergence!,
                              div_Uc, div_𝐯u, div_𝐯v, div_𝐯w,
                              _advective_tracer_flux_x, _advective_tracer_flux_y, _advective_tracer_flux_z,
                              _advective_momentum_flux_Uu, _advective_momentum_flux_Vu, _advective_momentum_flux_Wu,
                              _advective_momentum_flux_Uv, _advective_momentum_flux_Vv, _advective_momentum_flux_Wv,
                              _advective_momentum_flux_Uw, _advective_momentum_flux_Vw, _advective_momentum_flux_Ww,
                              advective_momentum_flux_Wu, advective_momentum_flux_Wv, advective_momentum_flux_Ww,
                              explicit_velocity_scaleᶠᶜᶠ, explicit_velocity_scaleᶜᶠᶠ, explicit_velocity_scaleᶜᶜᶜ,
                              bounded_tracer_flux_divergence_x, bounded_tracer_flux_divergence_y, bounded_tracer_flux_divergence_z
using Oceananigans.Grids: inactive_cell, FaceFolded
using Oceananigans.OrthogonalSphericalShellGrids: TripolarGrid
using Oceananigans.TimeSteppers: AdaptiveVerticallyImplicitDiscretization, ExplicitTimeDiscretization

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

@kernel function _reference_momentum_vertical!(output, grid, scheme, ::Val{1}, W, u)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶠᶜᶜ(i, j, k, grid) * δzᵃᵃᶜ(i, j, k, grid, _advective_momentum_flux_Wu, scheme, W, u)
end

@kernel function _reference_momentum_vertical!(output, grid, scheme, ::Val{2}, W, v)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶜᶠᶜ(i, j, k, grid) * δzᵃᵃᶜ(i, j, k, grid, _advective_momentum_flux_Wv, scheme, W, v)
end

@kernel function _reference_momentum_vertical!(output, grid, scheme, ::Val{3}, W, w)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶜᶜᶠ(i, j, k, grid) * δzᵃᵃᶠ(i, j, k, grid, _advective_momentum_flux_Ww, scheme, W, w)
end

@kernel function _reference_momentum_horizontal!(output, grid, scheme, ::Val{1}, U, V, u)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶠᶜᶜ(i, j, k, grid) * (δxᶠᵃᵃ(i, j, k, grid, _advective_momentum_flux_Uu, scheme, U, u) +
                                                         δyᵃᶜᵃ(i, j, k, grid, _advective_momentum_flux_Vu, scheme, V, u))
end

@kernel function _reference_momentum_horizontal!(output, grid, scheme, ::Val{2}, U, V, v)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶜᶠᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, _advective_momentum_flux_Uv, scheme, U, v) +
                                                         δyᵃᶠᵃ(i, j, k, grid, _advective_momentum_flux_Vv, scheme, V, v))
end

@kernel function _reference_momentum_horizontal!(output, grid, scheme, ::Val{3}, U, V, w)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶜᶜᶠ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, _advective_momentum_flux_Uw, scheme, U, w) +
                                                         δyᵃᶜᵃ(i, j, k, grid, _advective_momentum_flux_Vw, scheme, V, w))
end

@kernel function _reference_momentum_divergence!(output, grid, scheme, ::Val{1}, velocities, u)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = div_𝐯u(i, j, k, grid, scheme, velocities, u)
end

@kernel function _reference_momentum_divergence!(output, grid, scheme, ::Val{2}, velocities, v)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = div_𝐯v(i, j, k, grid, scheme, velocities, v)
end

@kernel function _reference_momentum_divergence!(output, grid, scheme, ::Val{3}, velocities, w)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = div_𝐯w(i, j, k, grid, scheme, velocities, w)
end

@inline mass_flux_aiva_Wu(i, j, k, grid, scheme, W, u, vertical_velocity) = explicit_velocity_scaleᶠᶜᶠ(i, j, k, grid, scheme, scheme.time_discretization, vertical_velocity) * advective_momentum_flux_Wu(i, j, k, grid, scheme, ExplicitTimeDiscretization(), W, u)
@inline mass_flux_aiva_Wv(i, j, k, grid, scheme, W, v, vertical_velocity) = explicit_velocity_scaleᶜᶠᶠ(i, j, k, grid, scheme, scheme.time_discretization, vertical_velocity) * advective_momentum_flux_Wv(i, j, k, grid, scheme, ExplicitTimeDiscretization(), W, v)
@inline mass_flux_aiva_Ww(i, j, k, grid, scheme, W, w, vertical_velocity) = explicit_velocity_scaleᶜᶜᶜ(i, j, k, grid, scheme, scheme.time_discretization, vertical_velocity) * advective_momentum_flux_Ww(i, j, k, grid, scheme, ExplicitTimeDiscretization(), W, w)

@kernel function _reference_mass_flux_aiva!(output, grid, scheme, ::Val{1}, velocities, vertical_velocity, u)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶠᶜᶜ(i, j, k, grid) * (δxᶠᵃᵃ(i, j, k, grid, _advective_momentum_flux_Uu, scheme, velocities[1], u) +
                                                         δyᵃᶜᵃ(i, j, k, grid, _advective_momentum_flux_Vu, scheme, velocities[2], u) +
                                                         δzᵃᵃᶜ(i, j, k, grid, mass_flux_aiva_Wu, scheme, velocities[3], u, vertical_velocity))
end

@kernel function _reference_mass_flux_aiva!(output, grid, scheme, ::Val{2}, velocities, vertical_velocity, v)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶜᶠᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, _advective_momentum_flux_Uv, scheme, velocities[1], v) +
                                                         δyᵃᶠᵃ(i, j, k, grid, _advective_momentum_flux_Vv, scheme, velocities[2], v) +
                                                         δzᵃᵃᶜ(i, j, k, grid, mass_flux_aiva_Wv, scheme, velocities[3], v, vertical_velocity))
end

@kernel function _reference_mass_flux_aiva!(output, grid, scheme, ::Val{3}, velocities, vertical_velocity, w)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = V⁻¹ᶜᶜᶠ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, _advective_momentum_flux_Uw, scheme, velocities[1], w) +
                                                         δyᵃᶜᵃ(i, j, k, grid, _advective_momentum_flux_Vw, scheme, velocities[2], w) +
                                                         δzᵃᵃᶠ(i, j, k, grid, mass_flux_aiva_Ww, scheme, velocities[3], w, vertical_velocity))
end

momentum_field_constructor(::Val{1}) = XFaceField
momentum_field_constructor(::Val{2}) = YFaceField
momentum_field_constructor(::Val{3}) = ZFaceField

function poison_bounded_ghost_halos!(field, ::Val{dimension}) where dimension
    FT = eltype(field)
    host = Array(parent(field))
    halo = halo_size(field.grid)[dimension]
    interior_count = size(field.grid)[dimension] + 1
    selectdim(host, dimension, 1:halo) .= FT(NaN)
    selectdim(host, dimension, (halo + interior_count + 1):size(host, dimension)) .= FT(NaN)
    copyto!(parent(field), host)
    return field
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

            @testset "Momentum vertical streaming & horizontal async parity [$(typeof(arch)), $FT]" begin
                for (case_index, (grid_size, grid_topology, stretched)) in enumerate(grid_cases)
                    grid = build_test_grid(arch, FT, grid_size, grid_topology, stretched)
                    Nx, Ny, Nz = size(grid)
                    u, v, w, c = XFaceField(grid), YFaceField(grid), ZFaceField(grid), CenterField(grid)
                    initialize_test_fields!(u, v, w, c, FT)

                    scheme = materialize_advection(WENO(FT; order=5), grid)

                    transports = if case_index in (2, 3)
                        # Distinct mass-flux advecting transport fields (U[d] !== ϕ) on stretched and odd grids
                        ρu, ρv, ρw = XFaceField(grid), YFaceField(grid), ZFaceField(grid)
                        set!(ρu, (x, y, z) -> FT((1.2 - 0.3 * z) * (0.4 * cos(2π * y) - 0.2 * sin(2π * z))))
                        set!(ρv, (x, y, z) -> FT((1.2 - 0.3 * z) * (-0.3 * sin(2π * x) + 0.25 * cos(2π * z))))
                        set!(ρw, (x, y, z) -> FT((1.2 - 0.3 * z) * (0.5 * sin(2π * x) * cos(2π * z) - 0.15)))
                        foreach(fill_halo_regions!, (ρu, ρv, ρw))
                        ((; u, v, w), (; ρu, ρv, ρw))
                    else
                        ((; u, v, w),)
                    end

                    for transport in transports
                        for (d, ϕ) in enumerate((u, v, w))
                            direction = Val(d)
                            FieldType = momentum_field_constructor(direction)
                            sentinel = FT(1.25)

                            vertical_stream = FieldType(grid)
                            vertical_reference = FieldType(grid)
                            fill!(vertical_stream, sentinel)
                            fill!(vertical_reference, sentinel)
                            streaming_vertical_momentum_weno_flux_divergence!(vertical_stream, grid, scheme, direction, transport[3], ϕ)
                            launch!(arch, grid, :xyz, _reference_momentum_vertical!, vertical_reference, grid, scheme, direction, transport[3], ϕ)

                            vertical_stream_array = Array(interior(vertical_stream))
                            vertical_reference_array = Array(interior(vertical_reference))
                            @test isapprox(vertical_stream_array[1:Nx, 1:Ny, 1:Nz], vertical_reference_array[1:Nx, 1:Ny, 1:Nz]; rtol=tolerance, atol=tolerance)
                            # Boundary face N+1 on Bounded topologies must remain untouched
                            size(vertical_stream_array, 1) > Nx && @test all(==(sentinel), vertical_stream_array[Nx + 1, :, :])
                            size(vertical_stream_array, 2) > Ny && @test all(==(sentinel), vertical_stream_array[:, Ny + 1, :])
                            size(vertical_stream_array, 3) > Nz && @test all(==(sentinel), vertical_stream_array[:, :, Nz + 1])

                            vertical_accumulated = FieldType(grid)
                            fill!(vertical_accumulated, sentinel)
                            streaming_vertical_momentum_weno_flux_divergence!(vertical_accumulated, grid, scheme, direction, transport[3], ϕ; accumulate=true)
                            @test isapprox(Array(interior(vertical_accumulated))[1:Nx, 1:Ny, 1:Nz],
                                           sentinel .+ vertical_reference_array[1:Nx, 1:Ny, 1:Nz]; rtol=tolerance, atol=tolerance)

                            horizontal_output = FieldType(grid)
                            horizontal_reference = FieldType(grid)
                            horizontal_momentum_weno_flux_divergence!(horizontal_output, grid, scheme, direction, transport[1], transport[2], ϕ; use_async=true)
                            launch!(arch, grid, :xyz, _reference_momentum_horizontal!, horizontal_reference, grid, scheme, direction, transport[1], transport[2], ϕ)
                            @test isapprox(Array(interior(horizontal_output))[1:Nx, 1:Ny, 1:Nz],
                                           Array(interior(horizontal_reference))[1:Nx, 1:Ny, 1:Nz]; rtol=tolerance, atol=tolerance)

                            three_dimensional_reference = FieldType(grid)
                            launch!(arch, grid, :xyz, _reference_momentum_divergence!, three_dimensional_reference, grid, scheme, direction, transport, ϕ)
                            three_dimensional_reference_array = Array(interior(three_dimensional_reference))[1:Nx, 1:Ny, 1:Nz]

                            for (vertical_streaming, async_horizontal) in ((false, false), (true, false), (false, true), (true, true))
                                three_dimensional_output = FieldType(grid)
                                momentum_weno_flux_divergence!(three_dimensional_output, grid, scheme, direction, transport, ϕ;
                                                               vertical_streaming, async_horizontal)
                                @test isapprox(Array(interior(three_dimensional_output))[1:Nx, 1:Ny, 1:Nz],
                                               three_dimensional_reference_array; rtol=tolerance, atol=tolerance)
                            end

                            accumulated_output = FieldType(grid)
                            fill!(accumulated_output, sentinel)
                            momentum_weno_flux_divergence!(accumulated_output, grid, scheme, direction, transport, ϕ;
                                                           accumulate=true, vertical_streaming=true, async_horizontal=true)
                            @test isapprox(Array(interior(accumulated_output))[1:Nx, 1:Ny, 1:Nz],
                                           sentinel .+ three_dimensional_reference_array; rtol=tolerance, atol=tolerance)
                        end
                    end
                end
            end

            @testset "Momentum exclude_periphery with NaN-poisoned bounded ghost halos [$(typeof(arch)), $FT]" begin
                grid = build_test_grid(arch, FT, (13, 15, 17), (Bounded, Bounded, Bounded), true)
                Nx, Ny, Nz = size(grid)
                u, v, w, c = XFaceField(grid), YFaceField(grid), ZFaceField(grid), CenterField(grid)
                initialize_test_fields!(u, v, w, c, FT)
                poison_bounded_ghost_halos!(u, Val(1))
                poison_bounded_ghost_halos!(v, Val(2))
                poison_bounded_ghost_halos!(w, Val(3))

                scheme = materialize_advection(WENO(FT; order=5), grid)
                sentinel = FT(7.5)
                velocities = (; u, v, w)

                for (d, ϕ) in enumerate((u, v, w))
                    direction = Val(d)
                    FieldType = momentum_field_constructor(direction)
                    reference = FieldType(grid)
                    fill!(reference, sentinel)
                    launch!(arch, grid, :xyz, _reference_momentum_divergence!, reference, grid, scheme, direction, velocities, ϕ; exclude_periphery=true)
                    reference_array = Array(interior(reference))

                    active_ranges = (d == 1 ? (2:Nx) : (1:Nx), d == 2 ? (2:Ny) : (1:Ny), d == 3 ? (2:Nz) : (1:Nz))
                    @test all(isfinite, reference_array[active_ranges...])

                    for (vertical_streaming, async_horizontal) in ((false, false), (true, false), (false, true), (true, true))
                        output = FieldType(grid)
                        fill!(output, sentinel)
                        momentum_weno_flux_divergence!(output, grid, scheme, direction, velocities, ϕ;
                                                       vertical_streaming, async_horizontal, exclude_periphery=true)
                        output_array = Array(interior(output))
                        @test all(==(sentinel), selectdim(output_array, d, 1))
                        @test all(==(sentinel), selectdim(output_array, d, size(output_array, d)))
                        @test all(isfinite, output_array[active_ranges...])
                        @test isapprox(output_array[active_ranges...], reference_array[active_ranges...]; rtol=tolerance, atol=tolerance)
                    end

                    # ZeroField early-return must also respect exclude_periphery
                    zero_output = FieldType(grid)
                    fill!(zero_output, sentinel)
                    momentum_weno_flux_divergence!(zero_output, grid, scheme, direction, velocities, ZeroField();
                                                   vertical_streaming=true, async_horizontal=true, exclude_periphery=true)
                    zero_output_array = Array(interior(zero_output))
                    @test all(==(sentinel), selectdim(zero_output_array, d, 1))
                    @test all(==(sentinel), selectdim(zero_output_array, d, size(zero_output_array, d)))
                    @test all(iszero, zero_output_array[active_ranges...])
                end

                # Shallow Nz == 2 Bounded column with exclude_periphery=true has single interior w-face k == 2
                shallow_grid = build_test_grid(arch, FT, (9, 11, 2), (Periodic, Periodic, Bounded), false)
                shallow_u, shallow_v, shallow_w, shallow_c = XFaceField(shallow_grid), YFaceField(shallow_grid), ZFaceField(shallow_grid), CenterField(shallow_grid)
                initialize_test_fields!(shallow_u, shallow_v, shallow_w, shallow_c, FT)
                poison_bounded_ghost_halos!(shallow_w, Val(3))
                shallow_scheme = materialize_advection(WENO(FT; order=5), shallow_grid)
                shallow_velocities = (; u=shallow_u, v=shallow_v, w=shallow_w)
                shallow_reference = ZFaceField(shallow_grid)
                fill!(shallow_reference, sentinel)
                launch!(arch, shallow_grid, :xyz, _reference_momentum_divergence!, shallow_reference, shallow_grid, shallow_scheme, Val(3), shallow_velocities, shallow_w; exclude_periphery=true)
                shallow_reference_array = Array(interior(shallow_reference))
                shallow_output = ZFaceField(shallow_grid)
                fill!(shallow_output, sentinel)
                momentum_weno_flux_divergence!(shallow_output, shallow_grid, shallow_scheme, Val(3), shallow_velocities, shallow_w;
                                               vertical_streaming=true, async_horizontal=true, exclude_periphery=true)
                shallow_output_array = Array(interior(shallow_output))
                @test all(==(sentinel), selectdim(shallow_output_array, 3, 1))
                @test all(==(sentinel), selectdim(shallow_output_array, 3, 3))
                @test all(isfinite, shallow_output_array[:, :, 2])
                @test isapprox(shallow_output_array[:, :, 2], shallow_reference_array[:, :, 2]; rtol=tolerance, atol=tolerance)
            end

            @testset "Momentum environment toggles and AIVA [$(typeof(arch)), $FT]" begin
                grid = build_test_grid(arch, FT, (13, 17, 19), (Periodic, Periodic, Bounded), true)
                Nx, Ny, Nz = size(grid)
                u, v, w, c = XFaceField(grid), YFaceField(grid), ZFaceField(grid), CenterField(grid)
                initialize_test_fields!(u, v, w, c, FT)
                # Boost w so vertical CFL exceeds 0.5 and AIVA clipping activates across interior faces
                set!(w, (x, y, z) -> FT(-1.8 * sin(π * z) + 0.4 * cos(2π * x)))
                fill_halo_regions!(w)

                ρu, ρv, ρw = XFaceField(grid), YFaceField(grid), ZFaceField(grid)
                set!(ρu, (x, y, z) -> FT((1.6 - 0.3 * z) * (0.4 * cos(2π * y) - 0.2 * sin(2π * z))))
                set!(ρv, (x, y, z) -> FT((1.6 - 0.3 * z) * (-0.3 * sin(2π * x) + 0.25 * cos(2π * z))))
                set!(ρw, (x, y, z) -> FT((1.6 - 0.3 * z) * (-1.8 * sin(π * z) + 0.4 * cos(2π * x))))
                foreach(fill_halo_regions!, (ρu, ρv, ρw))

                time_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl=FT(0.5))
                time_discretization.Δt[] = FT(0.08)
                scheme_aiva = materialize_advection(WENO(FT; order=5, time_discretization), grid)
                scheme_explicit = materialize_advection(WENO(FT; order=5), grid)

                for (d, ϕ) in enumerate((u, v, w))
                    direction = Val(d)
                    FieldType = momentum_field_constructor(direction)

                    explicit_reference = FieldType(grid)
                    launch!(arch, grid, :xyz, _reference_momentum_divergence!, explicit_reference, grid, scheme_explicit, direction, (; u, v, w), ϕ)
                    explicit_reference_array = Array(interior(explicit_reference))[1:Nx, 1:Ny, 1:Nz]

                    # Boussinesq AIVA (vertical_velocity === velocities[3])
                    boussinesq_reference = FieldType(grid)
                    launch!(arch, grid, :xyz, _reference_momentum_divergence!, boussinesq_reference, grid, scheme_aiva, direction, (; u, v, w), ϕ)
                    boussinesq_reference_array = Array(interior(boussinesq_reference))[1:Nx, 1:Ny, 1:Nz]
                    @test !isapprox(boussinesq_reference_array, explicit_reference_array; rtol=FT(1e-3), atol=FT(1e-3))

                    for (streaming_env, async_env) in ((nothing, nothing), ("1", "0"), ("0", "1"), ("1", "1"))
                        withenv("OCEANANIGANS_WENO5_Z_STREAMING" => streaming_env,
                                "OCEANANIGANS_WENO5_CP_ASYNC"    => async_env) do
                            output = FieldType(grid)
                            momentum_weno_flux_divergence!(output, grid, scheme_aiva, direction, (; u, v, w), ϕ)
                            @test isapprox(Array(interior(output))[1:Nx, 1:Ny, 1:Nz], boussinesq_reference_array; rtol=tolerance, atol=tolerance)
                        end
                    end

                    # Mass-flux AIVA (velocities = (ρu, ρv, ρw), vertical_velocity = w)
                    mass_flux_reference = FieldType(grid)
                    launch!(arch, grid, :xyz, _reference_mass_flux_aiva!, mass_flux_reference, grid, scheme_aiva, direction, (; ρu, ρv, ρw), w, ϕ)
                    mass_flux_reference_array = Array(interior(mass_flux_reference))[1:Nx, 1:Ny, 1:Nz]

                    unscaled_mass_flux_reference = FieldType(grid)
                    launch!(arch, grid, :xyz, _reference_momentum_divergence!, unscaled_mass_flux_reference, grid, scheme_aiva, direction, (; ρu, ρv, ρw), ϕ)
                    @test !isapprox(mass_flux_reference_array, Array(interior(unscaled_mass_flux_reference))[1:Nx, 1:Ny, 1:Nz]; rtol=FT(1e-3), atol=FT(1e-3))

                    for (vertical_streaming, async_horizontal) in ((false, false), (true, false), (false, true), (true, true))
                        output = FieldType(grid)
                        momentum_weno_flux_divergence!(output, grid, scheme_aiva, direction, (; ρu, ρv, ρw), ϕ;
                                                       vertical_streaming, async_horizontal, vertical_velocity=w)
                        @test isapprox(Array(interior(output))[1:Nx, 1:Ny, 1:Nz], mass_flux_reference_array; rtol=tolerance, atol=tolerance)
                    end
                end
            end

            @testset "Momentum shallow, open, immersed, flat, zero, bounded-WENO, and order fallbacks [$(typeof(arch)), $FT]" begin
                # Shallow columns Nz in (1, 2, 3)
                for Nz in (1, 2, 3), vertical_topology in (Bounded, Periodic)
                    grid = build_test_grid(arch, FT, (9, 11, Nz), (Periodic, Periodic, vertical_topology), false)
                    Nx, Ny, _ = size(grid)
                    u, v, w, c = XFaceField(grid), YFaceField(grid), ZFaceField(grid), CenterField(grid)
                    initialize_test_fields!(u, v, w, c, FT)
                    scheme = materialize_advection(WENO(FT; order=5), grid)

                    for (d, ϕ) in enumerate((u, v, w))
                        direction = Val(d)
                        FieldType = momentum_field_constructor(direction)
                        output, reference = FieldType(grid), FieldType(grid)
                        momentum_weno_flux_divergence!(output, grid, scheme, direction, (; u, v, w), ϕ; vertical_streaming=true, async_horizontal=true)
                        launch!(arch, grid, :xyz, _reference_momentum_divergence!, reference, grid, scheme, direction, (; u, v, w), ϕ)
                        @test isapprox(Array(interior(output))[1:Nx, 1:Ny, 1:Nz], Array(interior(reference))[1:Nx, 1:Ny, 1:Nz]; rtol=tolerance, atol=tolerance)
                    end
                end

                # Open boundaries + non-WENO5 order fallbacks + BoundsPreservingWENO5 momentum dispatch
                for (topology_index, grid_topology) in enumerate(((Periodic, (Closed, Open), (Open, Closed)), (Open, Open, Open)))
                    grid = build_test_grid(arch, FT, (13, 17, 19), grid_topology, false; halo=(5, 5, 5))
                    Nx, Ny, Nz = size(grid)
                    u, v, w, c = XFaceField(grid), YFaceField(grid), ZFaceField(grid), CenterField(grid)
                    initialize_test_fields!(u, v, w, c, FT)

                    schemes = topology_index == 1 ?
                        (materialize_advection(WENO(FT; order=3), grid),
                         materialize_advection(WENO(FT; order=5), grid),
                         materialize_advection(WENO(FT; order=5, bounds=(0, 1)), grid),
                         materialize_advection(WENO(FT; order=7), grid)) :
                        (materialize_advection(WENO(FT; order=5), grid),)
                    for scheme in schemes
                        for (d, ϕ) in enumerate((u, v, w))
                            direction = Val(d)
                            FieldType = momentum_field_constructor(direction)
                            output, reference = FieldType(grid), FieldType(grid)
                            momentum_weno_flux_divergence!(output, grid, scheme, direction, (; u, v, w), ϕ; vertical_streaming=true, async_horizontal=true)
                            launch!(arch, grid, :xyz, _reference_momentum_divergence!, reference, grid, scheme, direction, (; u, v, w), ϕ)
                            @test isapprox(Array(interior(output))[1:Nx, 1:Ny, 1:Nz], Array(interior(reference))[1:Nx, 1:Ny, 1:Nz]; rtol=tolerance, atol=tolerance)
                        end
                    end
                end

                # ImmersedBoundaryGrid consistency for both active_cells_map=true and active_cells_map=false
                underlying_grid = RectilinearGrid(arch, FT; size=(13, 17, 19), x=(0, 1), y=(0, 1), z=(-1, 0),
                                                  topology=(Periodic, Periodic, Bounded), halo=(4, 4, 4))
                bottom(x, y) = FT(-0.5 + 0.25 * sin(2π * x) * cos(2π * y))
                cpu_immersed = ImmersedBoundaryGrid(RectilinearGrid(CPU(), FT; size=(13, 17, 19), x=(0, 1), y=(0, 1), z=(-1, 0),
                                                                    topology=(Periodic, Periodic, Bounded), halo=(4, 4, 4)),
                                                    GridFittedBottom(bottom))
                solid_mask = [inactive_cell(i, j, k, cpu_immersed) for i in 1:13, j in 1:17, k in 1:19]
                sentinel = FT(99)

                for active_cells_map in (true, false)
                    immersed_grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom); active_cells_map)
                    u, v, w, c = XFaceField(immersed_grid), YFaceField(immersed_grid), ZFaceField(immersed_grid), CenterField(immersed_grid)
                    initialize_test_fields!(u, v, w, c, FT)
                    scheme = materialize_advection(WENO(FT; order=5), immersed_grid)

                    for (d, ϕ) in enumerate((u, v, w))
                        direction = Val(d)
                        FieldType = momentum_field_constructor(direction)
                        reference = FieldType(immersed_grid)
                        fill!(reference, sentinel)
                        launch!(arch, immersed_grid, :xyz, _reference_momentum_divergence!, reference, immersed_grid, scheme, direction, (; u, v, w), ϕ)
                        reference_array = Array(interior(reference))[1:13, 1:17, 1:19]

                        for vertical_streaming in (false, true)
                            output = FieldType(immersed_grid)
                            fill!(output, sentinel)
                            momentum_weno_flux_divergence!(output, immersed_grid, scheme, direction, (; u, v, w), ϕ;
                                                           vertical_streaming, async_horizontal=true)
                            output_array = Array(interior(output))[1:13, 1:17, 1:19]
                            if active_cells_map
                                @test all(==(sentinel), output_array[solid_mask])
                                @test isapprox(output_array[.!solid_mask], reference_array[.!solid_mask]; rtol=tolerance, atol=tolerance)
                            else
                                @test isapprox(output_array, reference_array; rtol=tolerance, atol=tolerance)
                            end
                        end

                        # ZeroField early-return must match active_cells_map write domain too
                        zero_output = FieldType(immersed_grid)
                        fill!(zero_output, sentinel)
                        momentum_weno_flux_divergence!(zero_output, immersed_grid, scheme, direction, (; u, v, w), ZeroField();
                                                       vertical_streaming=true, async_horizontal=true)
                        zero_array = Array(interior(zero_output))[1:13, 1:17, 1:19]
                        if active_cells_map
                            @test all(==(sentinel), zero_array[solid_mask])
                            @test all(iszero, zero_array[.!solid_mask])
                        else
                            @test all(iszero, zero_array)
                        end
                    end
                end

                # Flat topologies (ZFlat, XFlat, YFlat)
                flat_z_grid = RectilinearGrid(arch, FT; size=(13, 17), extent=(1, 1), topology=(Periodic, Periodic, Flat), halo=(4, 4))
                flat_u, flat_v = XFaceField(flat_z_grid), YFaceField(flat_z_grid)
                set!(flat_u, (x, y) -> FT(sin(2π * x) * cos(2π * y)))
                set!(flat_v, (x, y) -> FT(cos(2π * x) * sin(2π * y)))
                foreach(fill_halo_regions!, (flat_u, flat_v))
                flat_z_scheme = materialize_advection(WENO(FT; order=5), flat_z_grid)
                flat_output, flat_reference = XFaceField(flat_z_grid), XFaceField(flat_z_grid)
                momentum_weno_flux_divergence!(flat_output, flat_z_grid, flat_z_scheme, Val(1), (; u=flat_u, v=flat_v, w=ZeroField()), flat_u;
                                               vertical_streaming=true, async_horizontal=true)
                launch!(arch, flat_z_grid, :xyz, _reference_momentum_divergence!, flat_reference, flat_z_grid, flat_z_scheme, Val(1), (; u=flat_u, v=flat_v, w=ZeroField()), flat_u)
                @test isapprox(Array(interior(flat_output)), Array(interior(flat_reference)); rtol=tolerance, atol=tolerance)

                flat_x_grid = RectilinearGrid(arch, FT; size=(13, 17), extent=(1, 1), topology=(Flat, Periodic, Bounded), halo=(4, 4))
                fx_v, fx_w = YFaceField(flat_x_grid), ZFaceField(flat_x_grid)
                set!(fx_v, (y, z) -> FT(sin(2π * y) * cos(2π * z)))
                set!(fx_w, (y, z) -> FT(0.4 * cos(2π * y) * sin(π * z)))
                foreach(fill_halo_regions!, (fx_v, fx_w))
                fx_scheme = materialize_advection(WENO(FT; order=5), flat_x_grid)
                for (d, ϕ) in ((2, fx_v), (3, fx_w))
                    FieldType = momentum_field_constructor(Val(d))
                    output, reference = FieldType(flat_x_grid), FieldType(flat_x_grid)
                    momentum_weno_flux_divergence!(output, flat_x_grid, fx_scheme, Val(d), (; u=ZeroField(), v=fx_v, w=fx_w), ϕ;
                                                   vertical_streaming=true, async_horizontal=true)
                    launch!(arch, flat_x_grid, :xyz, _reference_momentum_divergence!, reference, flat_x_grid, fx_scheme, Val(d), (; u=ZeroField(), v=fx_v, w=fx_w), ϕ)
                    @test isapprox(Array(interior(output))[1:1, 1:13, 1:17], Array(interior(reference))[1:1, 1:13, 1:17]; rtol=tolerance, atol=tolerance)
                end

                flat_y_grid = RectilinearGrid(arch, FT; size=(13, 17), extent=(1, 1), topology=(Periodic, Flat, Bounded), halo=(4, 4))
                fy_u, fy_w = XFaceField(flat_y_grid), ZFaceField(flat_y_grid)
                set!(fy_u, (x, z) -> FT(sin(2π * x) * cos(2π * z)))
                set!(fy_w, (x, z) -> FT(0.4 * cos(2π * x) * sin(π * z)))
                foreach(fill_halo_regions!, (fy_u, fy_w))
                fy_scheme = materialize_advection(WENO(FT; order=5), flat_y_grid)
                for (d, ϕ) in ((1, fy_u), (3, fy_w))
                    FieldType = momentum_field_constructor(Val(d))
                    output, reference = FieldType(flat_y_grid), FieldType(flat_y_grid)
                    momentum_weno_flux_divergence!(output, flat_y_grid, fy_scheme, Val(d), (; u=fy_u, v=ZeroField(), w=fy_w), ϕ;
                                                   vertical_streaming=true, async_horizontal=true)
                    launch!(arch, flat_y_grid, :xyz, _reference_momentum_divergence!, reference, flat_y_grid, fy_scheme, Val(d), (; u=fy_u, v=ZeroField(), w=fy_w), ϕ)
                    @test isapprox(Array(interior(output))[1:13, 1:1, 1:17], Array(interior(reference))[1:13, 1:1, 1:17]; rtol=tolerance, atol=tolerance)
                end

                # ZeroField combinations
                grid = build_test_grid(arch, FT, (13, 17, 19), (Periodic, Periodic, Periodic), false)
                u3, v3, w3, c3 = XFaceField(grid), YFaceField(grid), ZFaceField(grid), CenterField(grid)
                initialize_test_fields!(u3, v3, w3, c3, FT)
                scheme3 = materialize_advection(WENO(FT; order=5), grid)
                for (velocities_case, ϕ_case) in (
                    ((; u=ZeroField(), v=ZeroField(), w=ZeroField()), u3),
                    ((; u=u3, v=v3, w=w3), ZeroField()),
                    ((; u=u3, v=v3, w=ZeroField()), u3),
                    ((; u=ZeroField(), v=ZeroField(), w=w3), u3),
                )
                    output, reference = XFaceField(grid), XFaceField(grid)
                    fill!(output, FT(5))
                    momentum_weno_flux_divergence!(output, grid, scheme3, Val(1), velocities_case, ϕ_case; vertical_streaming=true, async_horizontal=true)
                    launch!(arch, grid, :xyz, _reference_momentum_divergence!, reference, grid, scheme3, Val(1), velocities_case, ϕ_case)
                    @test isapprox(Array(interior(output)), Array(interior(reference)); rtol=tolerance, atol=tolerance)
                end
            end

            if arch isa GPU && !isnothing(Base.get_extension(Oceananigans, :OceananigansCUDAExt))
                @testset "CUDA async momentum tile eligibility guards [$FT]" begin
                    cuda_extension = Base.get_extension(Oceananigans, :OceananigansCUDAExt)
                    grid_halo2 = RectilinearGrid(arch, FT; size=(13, 17, 19), extent=(1, 1, 1), halo=(2, 2, 2))
                    grid_halo3 = RectilinearGrid(arch, FT; size=(13, 17, 19), extent=(1, 1, 1), halo=(3, 3, 3))
                    other_grid = RectilinearGrid(arch, FT; size=(13, 17, 19), extent=(2, 2, 2), halo=(3, 3, 3))
                    flat_grid  = RectilinearGrid(arch, FT; size=(13, 17), extent=(1, 1), topology=(Periodic, Periodic, Flat), halo=(3, 3))
                    tripolar_grid = TripolarGrid(arch, FT; size=(10, 10, 4), z=(0, 1), halo=(3, 3, 3), fold_topology=FaceFolded)
                    weno5 = materialize_advection(WENO(FT; order=5), grid_halo3)

                    u, v, w = XFaceField(grid_halo3), YFaceField(grid_halo3), ZFaceField(grid_halo3)
                    @test cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(1), u, v, w, w, u; include_vertical=true)
                    @test cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(2), u, v, w, w, v; include_vertical=true)
                    @test cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(3), u, v, w, w, w; include_vertical=true)
                    @test cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(1), u, ZeroField(), ZeroField(), ZeroField(), u; include_vertical=false)

                    # Reject mismatched staggered locations, ReducedField secondary transport, insufficient halo,
                    # Flat grids, RightFaceFolded TripolarGrid, windowed fields, mismatched grids, and mixed precision
                    @test !cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(1), u, v, w, w, CenterField(grid_halo3))
                    @test !cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(1), u, v, w, w, v)
                    @test !cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(2), u, v, w, w, u)
                    @test !cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(3), u, v, w, w, u)
                    @test !cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(1), u, Field{Center, Face, Nothing}(grid_halo3), w, w, u)
                    @test !cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(1), u, Field{Nothing, Face, Center}(grid_halo3), w, w, u)
                    @test !cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(2), Field{Face, Center, Nothing}(grid_halo3), v, w, w, v)
                    @test !cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(3), u, Field{Center, Face, Nothing}(grid_halo3), w, w, w)
                    @test !cuda_extension.async_momentum_tile_supported(grid_halo2, weno5, Val(1), XFaceField(grid_halo2), YFaceField(grid_halo2), ZFaceField(grid_halo2), ZFaceField(grid_halo2), XFaceField(grid_halo2))
                    @test !cuda_extension.async_momentum_tile_supported(flat_grid, weno5, Val(1), XFaceField(flat_grid), YFaceField(flat_grid), ZeroField(), ZeroField(), XFaceField(flat_grid))
                    @test !cuda_extension.async_momentum_tile_supported(tripolar_grid, materialize_advection(WENO(FT; order=5), tripolar_grid), Val(1), XFaceField(tripolar_grid), YFaceField(tripolar_grid), ZFaceField(tripolar_grid), ZFaceField(tripolar_grid), XFaceField(tripolar_grid); include_vertical=true)
                    @test !cuda_extension.async_horizontal_tile_supported(tripolar_grid, materialize_advection(WENO(FT; order=5), tripolar_grid), CenterField(tripolar_grid))
                    @test !cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(1), u, v, w, w, Field{Face, Center, Center}(grid_halo3; indices=(2:5, :, :)))
                    @test !cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(1), u, YFaceField(other_grid), w, w, u)

                    if FT === Float32
                        default_aiva_scheme = materialize_advection(WENO(Float32; order=5, time_discretization=AdaptiveVerticallyImplicitDiscretization(cfl=0.5)), grid_halo3)
                        @test !cuda_extension.async_momentum_tile_supported(grid_halo3, default_aiva_scheme, Val(1), u, v, w, w, u; include_vertical=true)
                        grid_f64 = RectilinearGrid(arch, Float64; size=(13, 17, 19), extent=(1, 1, 1), halo=(3, 3, 3))
                        @test !cuda_extension.async_momentum_tile_supported(grid_halo3, weno5, Val(1), XFaceField(grid_f64), v, w, w, u; include_vertical=true)
                    end
                end
            end
        end
    end
end
