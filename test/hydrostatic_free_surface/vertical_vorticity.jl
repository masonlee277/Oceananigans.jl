include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Models.HydrostaticFreeSurfaceModels: vertical_vorticity, VectorInvariant
using Oceananigans.Operators: ζ₃ᶠᶠᶜ

@testset "VerticalVorticityField with HydrostaticFreeSurfaceModel" begin

    @testset "VerticalVorticityField with HydrostaticFreeSurfaceModel [$arch]" for arch in archs
        grid = LatitudeLongitudeGrid(arch, size = (3, 3, 3),
                                     longitude = (0, 60),
                                     latitude = (15, 75),
                                     z = (-1, 0))

        model = HydrostaticFreeSurfaceModel(grid; momentum_advection = VectorInvariant())

        ψᵢ(λ, φ, z) = rand()
        set!(model, u=ψᵢ, v=ψᵢ)

        ζ = vertical_vorticity(model)
        @test ζ isa KernelFunctionOperation
        ζ = Field(ζ)
        compute!(ζ)
        @test all(isfinite.(ζ.data))
    end

    @testset "Vorticity of a solid body rotation at the poles [$FT, $latitude]" for FT in float_types, latitude in ((-90, 90), (-80, 90))
        grid = LatitudeLongitudeGrid(CPU(), FT; size = (24, 20, 3), longitude = (0, 360), latitude, z = (-1, 0))
        u, v = XFaceField(grid), YFaceField(grid)
        set!(u, (λ, φ, z) -> cosd(φ))
        fill_halo_regions!((u, v))

        for (j, φ) in ((1, latitude[1]), (grid.Ny + 1, latitude[2]))
            abs(φ) == 90 || continue
            @test ζ₃ᶠᶠᶜ(1, j, 1, grid, u, v) ≈ 2sind(φ) / grid.radius rtol = 1e-2
        end
    end

    @testset "WENOVectorInvariant on a grid with poles [$FT, $latitude]" for FT in float_types, latitude in ((-90, 90), (-80, 90))
        grid = LatitudeLongitudeGrid(CPU(), FT; size = (24, 20, 6), halo = (5, 5, 5), longitude = (0, 360), latitude, z = (-4000, 0))
        model = HydrostaticFreeSurfaceModel(grid; momentum_advection = WENOVectorInvariant(FT; order = 5),
                                            free_surface = SplitExplicitFreeSurface(grid; substeps = 20))
        set!(model, u = (λ, φ, z) -> cosd(φ) * sind(2φ)^2 / 4, v = (λ, φ, z) -> cosd(2λ) * cosd(φ)^2 / 10)

        for _ in 1:15
            time_step!(model, 600)
        end

        @test maximum(abs, model.velocities.u) < 1
        @test maximum(abs, model.velocities.v) < 1
    end
end
