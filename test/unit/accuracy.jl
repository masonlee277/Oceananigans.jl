include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Utils: Utils, @accuracy, Accuracy, approximate_math!, launch!, launch_together!, with_accuracy
using KernelAbstractions: @index, @kernel

@inline all_kinds(x, y) = x / y + sqrt(x) / y + exp(-y)

@kernel function _exactly!(c, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = all_kinds(a[i, j, k], b[i, j, k])
end

@accuracy approximate @kernel function _approximately!(c, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = all_kinds(a[i, j, k], b[i, j, k])
end

@accuracy corrected_divisions @kernel function _corrected!(c, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = all_kinds(a[i, j, k], b[i, j, k])
end

# Merged by hand: each calculation keeps its accuracy, and what has none is exact
@kernel function _all_three!(c₁, c₂, c₃, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds c₁[i, j, k] = all_kinds(a[i, j, k], b[i, j, k])
    @inbounds c₂[i, j, k] = with_accuracy(all_kinds, Accuracy{:approximate}(), a[i, j, k], b[i, j, k])
    value = @accuracy corrected_divisions begin
        @inbounds all_kinds(a[i, j, k], b[i, j, k])
    end
    @inbounds c₃[i, j, k] = value
end

@testset "Calculations that say how accurate they are" begin
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@accuracy nearly begin x / y end))
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@accuracy exact f(x) = 1 / x))
    @test (@accuracy approximate begin 1 / 3 end) === 1 / 3

    approximate_math!()
    for arch in archs
        grid = RectilinearGrid(arch, Float32; size = (32, 8, 8), extent = (1, 1, 1))
        a, b = CenterField(grid), CenterField(grid)
        set!(a, (x, y, z) -> 1 + 7x + 3y^2 - z)
        set!(b, (x, y, z) -> 1 + abs(sin(100x + 10y + z)))
        bits(c) = reinterpret(UInt32, Array(interior(c)))
        new() = CenterField(grid)

        alone = map((_exactly!, _approximately!, _corrected!)) do kernel!
            c = new()
            launch!(arch, grid, :xyz, kernel!, c, a, b)
            bits(c)
        end
        arch isa CPU ? (@test allequal(alone)) : (@test alone[1] != alone[2])

        merged = (new(), new(), new())
        launch!(arch, grid, :xyz, _all_three!, merged..., a, b)
        @test map(bits, merged) == alone

        together = (new(), new(), new())
        launch_together!(arch, grid, ((:xyz, kernel!, c, a, b) for (kernel!, c) in zip((_exactly!, _approximately!, _corrected!), together))...)
        @test map(bits, together) == alone
    end
end
