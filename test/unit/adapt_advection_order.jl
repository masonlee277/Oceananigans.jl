include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: adapt_advection_order, materialize_advection, default_weno_weight_computation, div_Uc

@testset "Reduced-order advection schemes have the float type of the grid" begin
    # Before, the reduced-order schemes were Float64 on every grid, which fails to compile on GPUs without Float64
    grid = RectilinearGrid(CPU(), Float32; size=(8, 8, 2), extent=(1, 1, 1))
    for scheme in (WENO(Float32; order=7), UpwindBiased(Float32; order=5), Centered(Float32; order=6))
        adapted = @test_logs (:info, r"in the z-direction because size\(grid, 3\) = 2$") adapt_advection_order(scheme, grid)
        @test adapted isa FluxFormAdvection
        @test adapted.x === scheme
        @test eltype(adapted.z) == Float32
    end
end

@testset "WENO schemes keep their weight computation when their order is reduced" begin
    grid = RectilinearGrid(CPU(), Float32; size=(8, 8, 2), extent=(1, 1, 1))
    adapted = adapt_advection_order(materialize_advection(WENO(Float32; order=5), grid), grid)
    @test adapted.z isa WENO{2, Float32, default_weno_weight_computation(CPU())}
end

@testset "WENO schemes of reduced order divide as requested" begin
    for arch in archs, weight_computation in (NormalDivision, ConvertingDivision{Float32}), N in 1:2
        grid = RectilinearGrid(arch, Float64; size=(8, 8, N), halo=(3, 3, N), extent=(1, 1, 1), topology=(Periodic, Periodic, Periodic))
        w, c = ZFaceField(grid), CenterField(grid)
        parent(w) .= on_architecture(arch, rand(size(parent(w))...) .- 1//2)
        parent(c) .= on_architecture(arch, rand(size(parent(c))...))

        scheme = WENO(Float64; order=5, weight_computation)
        adapted = materialize_advection(adapt_advection_order(scheme, grid), grid)
        expected = FluxFormAdvection(scheme, scheme, WENO(Float64; order=2N-1, weight_computation))

        U = (u=ZeroField(), v=ZeroField(), w=w)
        tracer_flux_divergence(advection) = Array(interior(Field(KernelFunctionOperation{Center, Center, Center}(div_Uc, grid, advection, U, c))))
        @test tracer_flux_divergence(adapted) == tracer_flux_divergence(expected)
    end
end
