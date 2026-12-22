include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using AMDGPU
using KernelAbstractions: @kernel, @index
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState

using Oceananigans.Grids: with_field_layout
using Oceananigans.Utils: BackendOptimizedDivision, GraphCache, atomic_increment!, execute_captured!, newton_div, supports_graphs, warp_ballot

function build_and_timestep_simulation(model)
    FT = eltype(model)

    for field in merge(model.velocities, model.tracers)
        @test parent(field) isa ROCArray
    end

    simulation = Simulation(model, Δt=1minute, stop_iteration=3, verbose=false)
    run!(simulation)

    @test iteration(simulation) == 3
    @test time(simulation) ≈ FT(3minutes)

    return nothing
end

@testset "AMDGPU device selection" begin
    arch = GPU(AMDGPU.ROCBackend())
    original_device_id = AMDGPU.device_id()

    try
        Oceananigans.Architectures.device!(arch, 0)
        @test AMDGPU.device_id() == 1
    finally
        AMDGPU.device_id!(original_device_id)
    end
end

@testset "AMDGPU on RectilinearGrids" begin
    roc = AMDGPU.ROCBackend()
    arch = GPU(roc)

    for FT in float_types
        @info "Testing grids on $arch with $FT..."

        regular_grid = RectilinearGrid(arch, FT, size=(4, 8, 16), x=(0, 4), y=(0, 1), z=(0, 16))
        horizontally_stretched_grid = RectilinearGrid(arch, FT, size=(4, 8, 16), x=[0, 1, 2, 3, 4], y=(0, 1), z=(0, 16))
        vertically_stretched_grid = RectilinearGrid(arch, FT, size=(16, 8, 4), x=(0, 16), y=(0, 1), z=[0, 1, 2, 3, 4])

        @test parent(horizontally_stretched_grid.xᶠᵃᵃ) isa ROCArray
        @test parent(horizontally_stretched_grid.xᶜᵃᵃ) isa ROCArray

        @test parent(vertically_stretched_grid.z.cᵃᵃᶠ) isa ROCArray
        @test parent(vertically_stretched_grid.z.cᵃᵃᶜ) isa ROCArray
        @test parent(vertically_stretched_grid.z.Δᵃᵃᶠ) isa ROCArray
        @test parent(vertically_stretched_grid.z.Δᵃᵃᶜ) isa ROCArray

        for grid in (regular_grid, horizontally_stretched_grid, vertically_stretched_grid)
            @test eltype(grid) == FT
            @test architecture(grid) isa GPU
        end

        @info "Testing HydrostaticFreeSurfaceModel on $arch with $FT..."

        coriolis = FPlane(latitude=45)
        buoyancy = BuoyancyTracer()
        tracers = :b
        advection = WENO(order=5)

        for grid in (regular_grid, horizontally_stretched_grid, vertically_stretched_grid)
            momentum_advection = tracer_advection = advection

            free_surface = SplitExplicitFreeSurface(grid; substeps=60)

            model = HydrostaticFreeSurfaceModel(grid; free_surface,
                                                coriolis, buoyancy, tracers,
                                                momentum_advection, tracer_advection)

            build_and_timestep_simulation(model)
        end

        @info "Testing NonhydrostaticModel on $arch with $FT..."

        for grid in (regular_grid, vertically_stretched_grid)
            model_kw = (; coriolis, buoyancy, tracers, advection)
            cg_solver = Oceananigans.Solvers.ConjugateGradientPoissonSolver(grid;
                maxiter=10, reltol=1e-7, abstol=1e-7, preconditioner=nothing)

            # With default pressure solver
            model = NonhydrostaticModel(grid; model_kw...)
            build_and_timestep_simulation(model)

            # With CG pressure solver
            model = NonhydrostaticModel(grid; pressure_solver=cg_solver, model_kw...)
            build_and_timestep_simulation(model)
        end
    end
end

@testset "AMDGPU on LatitudeLongitudeGrid with HydrostaticFreeSurfaceModel" begin
    roc = AMDGPU.ROCBackend()
    arch = GPU(roc)

    for FT in float_types
        @info "    Testing on $arch with $FT"

        grid = LatitudeLongitudeGrid(arch, FT, size=(4, 8, 16), longitude=(-60, 60), latitude=(0, 60), z=(0, 1))

        @test parent(grid.Δxᶜᶜᵃ) isa ROCArray
        @test parent(grid.Δxᶠᶜᵃ) isa ROCArray
        @test parent(grid.Δxᶜᶠᵃ) isa ROCArray
        @test parent(grid.Δxᶠᶠᵃ) isa ROCArray
        @test parent(grid.Azᶜᶜᵃ) isa ROCArray
        @test parent(grid.Azᶠᶜᵃ) isa ROCArray
        @test parent(grid.Azᶜᶠᵃ) isa ROCArray
        @test parent(grid.Azᶠᶠᵃ) isa ROCArray
        @test eltype(grid) == FT
        @test architecture(grid) isa GPU

        equation_of_state = TEOS10EquationOfState()
        buoyancy = SeawaterBuoyancy(; equation_of_state)

        model = HydrostaticFreeSurfaceModel(grid; buoyancy,
                                            coriolis = FPlane(latitude=45),
                                            tracers = (:T, :S),
                                            momentum_advection = WENO(order=5),
                                            tracer_advection = WENO(order=5),
                                            free_surface = SplitExplicitFreeSurface(grid; substeps=60))

        build_and_timestep_simulation(model)
    end
end

# Rows of at least 64 cells are launched in workgroups of 64 cells along x
@testset "AMDGPU field layouts with rows of 64 cells and more" begin
    function smoothed_field(arch)
        grid = RectilinearGrid(arch, size=(70, 9, 5), halo=(3, 3, 3), extent=(1, 1, 1), topology=(Periodic, Periodic, Bounded))
        c = CenterField(grid)
        set!(c, (x, y, z) -> sin(2π * x) * cos(2π * y) + z)
        fill_halo_regions!(c)
        return Array(interior(compute!(Field(∂x(∂x(c)) + ∂y(∂y(c))))))
    end

    arch = GPU(AMDGPU.ROCBackend())
    for layout in (:legacy, :aligned_pitched, :column_blocked)
        @test with_field_layout(() -> smoothed_field(arch), layout) ≈ smoothed_field(CPU())
    end
end

@kernel function _divide!(c, a, b)
    i = @index(Global)
    @inbounds c[i] = newton_div(BackendOptimizedDivision, a[i], b[i])
end

@testset "AMDGPU optimized division" begin
    for FT in (Float32, Float64)
        a, b = ROCArray(rand(FT, 10_000)), ROCArray(exp2.(FT(40) .* rand(FT, 10_000) .- FT(20)))
        c = similar(a)
        _divide!(AMDGPU.ROCBackend())(c, a, b; ndrange = length(c))
        @test all(isapprox.(Array(c), Array(a) ./ Array(b); rtol = 4eps(FT)))
    end
end

@kernel function _append_row_masks!(rows, count, active)
    i, j = @index(Global, NTuple)
    lane = @index(Local, NTuple)[1]
    mask = warp_ballot(@inbounds active[i, j])
    if lane == 1 && mask != 0
        slot = atomic_increment!(count)
        @inbounds rows[slot] = (UInt32(j), mask)
    end
end

@testset "AMDGPU ballots of rows with 32 cells" begin
    active = zeros(Bool, 32, 4)
    active[1:2:32, 1] .= true
    active[17:32, 2] .= true
    active[8, 4] = true

    rows, count = ROCArray{Tuple{UInt32, UInt32}}(undef, 4), AMDGPU.zeros(Int32, 1)
    _append_row_masks!(AMDGPU.ROCBackend(), (32, 4))(rows, count, ROCArray(active); ndrange = size(active))
    @test Array(count) == [3]
    @test sort(Array(rows)[1:3]) == [(0x00000001, 0x55555555), (0x00000002, 0xffff0000), (0x00000004, 0x00000080)]
end

@kernel function _increment!(c)
    i = @index(Global)
    @inbounds c[i] += 1
end

@testset "AMDGPU graphs" begin
    arch = GPU(AMDGPU.ROCBackend())
    c = AMDGPU.zeros(Float32, 100)
    cache = GraphCache()
    for _ in 1:5
        execute_captured!(cache, arch, :increment) do
            _increment!(AMDGPU.ROCBackend())(c; ndrange = length(c))
        end
    end
    @test all(==(5), Array(c))
    @test length(cache) == (supports_graphs(arch) ? 1 : 0)
end
