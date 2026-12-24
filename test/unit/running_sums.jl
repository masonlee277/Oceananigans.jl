include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Adapt: adapt
using KernelAbstractions: @index, @kernel
using Oceananigans.Utils: DifferenceOfArrays, RunningSum, StoredBeside, SummedWhenReplaced, SumOfArrays, latest, replacing, total

# A kernel as it is written for one array that it replaces, with a neighbor in another one
@kernel function _replace!(a, b, factor)
    i, j, k = @index(Global, NTuple)
    @inbounds a[i, j, k] = factor * a[i, j, k] + b[i + 1, j, k]
end

@kernel function _add!(sum, a)
    i, j, k = @index(Global, NTuple)
    @inbounds sum[i, j, k] = sum[i, j, k] + a[i, j, k]
end

@kernel function _copy!(c, a)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = a[i, j, k]
end

@testset "Running sums in two memories" begin
    @info "Testing running sums in two memories..."

    # Each part of the type is adapted, and in its place
    a, b = [1.0f0, 2.0f0], [3.0f0, 4.0f0]
    for (x, names) in ((StoredBeside(a, b), (:old, :new)), (SummedWhenReplaced(a, b), (:values, :sum)))
        adapted = adapt(Array{Float64}, x)
        @test map(name -> getfield(adapted, name), names) == (a, b)
        @test eltype(adapted) == Float64
    end
    @test eltype(StoredBeside(a, b)) == eltype(SummedWhenReplaced(a, b)) == Float32
    @test eltype(SumOfArrays{2}(a, Float64.(b))) == Float64

    for arch in archs, FT in (Float32, Float64), rounds in (1, 2, 3, 4, 7)
        @testset "$rounds rounds [$(summary(arch)), $FT]" begin
            grid = RectilinearGrid(arch, FT; size = (40, 12, 6), extent = (1, 1, 1))
            start(field) = set!(field, (x, y, z) -> sinpi(7x) + y * z / 3)
            b, value, sum, first, second, found = (CenterField(grid) for _ in 1:6)
            foreach(start, (b, value, first))
            fill!(parent(second), NaN)      # nobody reads it before it is stored
            fill_halo_regions!(b)
            running = RunningSum(first, second)
            for n in 1:rounds
                factor = FT(3) / (n + 1)
                launch!(arch, grid, :xyz, _replace!, value, b, factor)
                n == 1 ? launch!(arch, grid, :xyz, _copy!, sum, value) : launch!(arch, grid, :xyz, _add!, sum, value)
                launch!(arch, grid, :xyz, _replace!, replacing(running, n), b, factor)
            end
            launch!(arch, grid, :xyz, _copy!, found, total(running, rounds))
            @test Array(interior(found)) == Array(interior(sum))
            @test Array(interior(latest(running, rounds))) == Array(interior(value))
        end
    end
end

@testset "A loop starts from a difference that nobody stores" begin
    @test eltype(DifferenceOfArrays(zeros(Float32, 2), zeros(2))) == Float64
    for arch in archs, FT in (Float32, Float64)
        grid = RectilinearGrid(arch, FT; size = (40, 12, 6), extent = (1, 1, 1))
        a, b, neighbor, stored, first, sum = (CenterField(grid) for _ in 1:6)
        set!(a, (x, y, z) -> sinpi(7x) + y * z / 3); set!(b, (x, y, z) -> cospi(3x) * z); set!(neighbor, (x, y, z) -> x - y)
        fill_halo_regions!(neighbor)
        launch!(arch, grid, :xyz, _copy!, stored, DifferenceOfArrays(a, b))
        @test Array(interior(stored)) == Array(interior(a)) .- Array(interior(b))
        fill!(parent(first), NaN)
        launch!(arch, grid, :xyz, _replace!, StoredBeside(DifferenceOfArrays(a, b), first), neighbor, FT(2) / 3)
        launch!(arch, grid, :xyz, _replace!, stored, neighbor, FT(2) / 3)
        @test Array(interior(first)) == Array(interior(stored))
    end
end
