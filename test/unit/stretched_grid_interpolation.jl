include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Fields: interpolate!
using Oceananigans.Architectures: on_architecture

# Kernels find the nodes around a point by searching the coordinates of a stretched grid. Interpolation is exact for linear
# functions, so the results are known without a reference.

const WIDE_FACES   = [-3, -1, 0, 2, 5, 9, 14, 20, 27]
const NARROW_FACES = [0, 1, 3, 6, 10, 15]

wide_grid(::Type{RectilinearGrid}, arch, FT, stretched) =
    RectilinearGrid(arch, FT; size = (8, 8, 8), halo = (3, 3, 3), topology = (Bounded, Bounded, Bounded),
                    NamedTuple(ξ => ξ in stretched ? WIDE_FACES : (-3, 27) for ξ in (:x, :y, :z))...)

narrow_grid(::Type{RectilinearGrid}, arch, FT, stretched) =
    RectilinearGrid(arch, FT; size = (5, 5, 5), halo = (4, 2, 3), topology = (Bounded, Bounded, Bounded),
                    NamedTuple(ξ => ξ in stretched ? NARROW_FACES : (0, 15) for ξ in (:x, :y, :z))...)

wide_grid(::Type{LatitudeLongitudeGrid}, arch, FT, stretched) =
    LatitudeLongitudeGrid(arch, FT; size = (8, 8, 8), halo = (3, 3, 3), longitude = :x in stretched ? WIDE_FACES : (-3, 27),
                          latitude = :y in stretched ? WIDE_FACES : (-3, 27), z = :z in stretched ? WIDE_FACES : (-3, 27))

narrow_grid(::Type{LatitudeLongitudeGrid}, arch, FT, stretched) =
    LatitudeLongitudeGrid(arch, FT; size = (5, 5, 5), halo = (4, 2, 3), longitude = :x in stretched ? NARROW_FACES : (0, 15),
                          latitude = :y in stretched ? NARROW_FACES : (0, 15), z = :z in stretched ? NARROW_FACES : (0, 15))

linear(x, y, z) = 1 + 2x - 3y + 5z

@testset "Interpolation between grids stretched in $stretched [$(typeof(arch)), $FT, $Grid]" for arch in archs, FT in float_types,
        Grid in (RectilinearGrid, LatitudeLongitudeGrid), stretched in ((:x,), (:y,), (:z,), (:x, :y, :z))

    from_grid, to_grid = wide_grid(Grid, arch, FT, stretched), narrow_grid(Grid, arch, FT, stretched)
    for location in ((Center, Center, Center), (Face, Center, Center), (Center, Face, Center), (Center, Center, Face))
        from, to, expected = Field{location...}(from_grid), Field{location...}(to_grid), Field{location...}(to_grid)
        set!(from, linear)
        set!(expected, linear)
        interpolate!(to, from)
        @test Array(interior(to)) ≈ Array(interior(expected))
    end
end

@testset "Relaxation to a time series on another stretched grid [$(typeof(arch))]" for arch in archs
    from_grid = wide_grid(RectilinearGrid, arch, Float64, (:x, :y, :z))
    to_grid = narrow_grid(RectilinearGrid, arch, Float64, (:x, :y, :z))

    target = FieldTimeSeries{Center, Center, Center}(from_grid, [0, 10])
    set!(target[1], linear)
    set!(target[2], linear)
    snapshot = CenterField(from_grid)
    set!(snapshot, linear)

    velocities = PrescribedVelocityFields()
    for relaxation in (Relaxation(rate = 1/10, target = target), Relaxation(rate = 1/10, target = snapshot))
        model = HydrostaticFreeSurfaceModel(to_grid; velocities, tracers = :c, buoyancy = nothing, tracer_advection = nothing,
                                            timestepper = :QuasiAdamsBashforth2, forcing = (; c = relaxation))
        time_step!(model, 1; euler = true)
        expected = CenterField(to_grid)
        set!(expected, (x, y, z) -> linear(x, y, z) / 10)
        @test Array(interior(model.tracers.c)) ≈ Array(interior(expected))
    end
end

@testset "Lagrangian particles on a stretched grid [$(typeof(arch))]" for arch in archs
    grid = wide_grid(RectilinearGrid, arch, Float64, (:x, :y, :z))
    start = (x = [2.0, 7.0], y = [4.0, 1.5], z = [3.0, 11.0])
    particles = LagrangianParticles(; map(a -> on_architecture(arch, copy(a)), start)...)
    velocities = PrescribedVelocityFields(u = (x, y, z, t) -> z / 10, v = (x, y, z, t) -> z / 20)
    model = HydrostaticFreeSurfaceModel(grid; particles, velocities, buoyancy = nothing, tracers = :c)
    for _ in 1:4
        time_step!(model, 1/2)
    end
    positions = map(Array, (; model.particles.properties.x, model.particles.properties.y, model.particles.properties.z))
    @test positions.x ≈ start.x .+ start.z ./ 5
    @test positions.y ≈ start.y .+ start.z ./ 10
    @test positions.z ≈ start.z
end
