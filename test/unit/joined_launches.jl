include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using KernelAbstractions: KernelAbstractions as KA, @index, @kernel
using Oceananigans.Architectures: device
using Oceananigans.Utils: Utils, launch_together!, joins_launches, JoinedKernels, UnstoredArray, gather!, is_exchangeable
using Random: MersenneTwister, shuffle

@kernel function _double!(b, a)
    i, j, k = @index(Global, NTuple)
    @inbounds b[i, j, k] = 2 * a[i, j, k]
end

# `b` in the cell itself or beside it, into `c` and into `b` itself
@kernel function _add_neighbor!(fields, b, offset)
    i, j, k = @index(Global, NTuple)
    @inbounds fields.c[i, j, k] = fields.c[i, j, k] + b[i + offset, j, k]
end

@kernel function _sum_below!(b, a)
    i, j, k = @index(Global, NTuple)
    @inbounds b[i, j, k] = a[i, j, k] + a[i, j, max(k - 1, 1)]
end

@kernel function _set_top!(d, b, Nz)
    i, j, k = @index(Global, NTuple)
    @inbounds d[i, j, k] = k > Nz ? zero(eltype(d)) : b[i, j, k]
end

# An array as a kernel on a GPU gets it: a pointer
struct PointerArray{T, N} <: AbstractArray{T, N}
    pointer :: Ptr{T}
    size :: NTuple{N, Int}
end
PointerArray(a::Array) = PointerArray(pointer(a), size(a))
Base.size(a::PointerArray) = a.size
Base.getindex(a::PointerArray{T, N}, i::Vararg{Integer, N}) where {T, N} = unsafe_load(a.pointer, LinearIndices(a.size)[i...])
Base.setindex!(a::PointerArray{T, N}, x, i::Vararg{Integer, N}) where {T, N} = (unsafe_store!(a.pointer, x, LinearIndices(a.size)[i...]); a)

struct WithNumber{A}
    array :: A
    number :: Int
end

# One thread of a launch
struct OneCell{N} <: KA.AbstractKernelContext
    index :: NTuple{N, Int}
end
KA.__index_Global_NTuple(cell::OneCell) = cell.index
KA.__validindex(::OneCell) = true

# What the device's compiler would find in the code: a cell of another thread, or a store that only some threads make
const OTHER_CELLS = Ref(0)
const STORED = Set{Bool}()
@eval Utils note_other_cell() = ($OTHER_CELLS[] += 1; nothing)

function join_kernels(launches, sizes; unstored = ())
    values, known = Any[], IdDict{Any, Any}()
    layouts = map(((_, args),) -> map(arg -> gather!(values, known, CPU(), arg), args), launches)
    functions = Tuple{map(((kernel!, _),) -> typeof(kernel!(CPU() |> device).f), launches)...}
    return JoinedKernels{functions, layouts, sizes, map(a -> known[a], unstored)}(), Tuple(values), layouts
end

function run_threads(kernel, values, size; seed)
    OTHER_CELLS[] = 0
    foreach(I -> Base.invokelatest(kernel, OneCell(Tuple(I)), values), shuffle(MersenneTwister(seed), vec(CartesianIndices(size))))
end

@testset "Joined launches" begin
    @info "Testing several kernels in one launch..."
    N = (6, 5, 4)

    @testset "The arguments as one tuple" begin
        a, b = PointerArray.((rand(N...), rand(N...)))
        known, values = IdDict{Any, Any}(), Any[]
        layouts = map(arg -> gather!(values, known, CPU(), arg), (a, (; a, b), b, 3, 3, nothing, Center, (1.0, a)))
        # an array once, but numbers that are equal by chance twice
        @test values == Any[a, b, 3, 3, 1.0]
        put_together = map(l -> eval(:(let values = $(Tuple(values)); $(Utils.place_of(l, :values)); end)), layouts)
        @test put_together == (a, (; a, b), b, 3, 3, nothing, Center, (1.0, a))
        # an array can be exchanged in tuples, but not in a struct whose type says what it holds
        @test is_exchangeable(layouts[2], known[a])
        in_a_struct = gather!(values, known, CPU(), WithNumber(a, 1))
        @test !is_exchangeable(in_a_struct, known[a])
        @test is_exchangeable(in_a_struct, known[b])
    end

    @testset "Threads in any order" for seed in 1:3
        a, b, c = rand(N...), zeros(N...), rand(N...)
        expected_b = 2a
        expected_c = c + expected_b
        kernel, values, _ = join_kernels(((_double!, PointerArray.((b, a))), (_add_neighbor!, ((; c = PointerArray(c)), PointerArray(b), 0))), (N, N))
        GC.@preserve a b c run_threads(kernel, values, N; seed)
        @test b == expected_b
        @test c == expected_c
    end

    @testset "Launches of different sizes" begin
        a, b, d = rand(N...), zeros(N...), fill(7.0, 6, 5, 5)
        kernel, values, _ = join_kernels(((_double!, PointerArray.((b, a))), (_set_top!, (PointerArray(d), PointerArray(b), 4))), (N, (6, 5, 5)))
        GC.@preserve a b d run_threads(kernel, values, (6, 5, 5); seed = 1)
        @test b == 2a
        @test d[:, :, 1:4] == 2a
        @test all(iszero, d[:, :, 5])
    end

    @testset "Arrays that aren't stored" begin
        a, b, c = rand(N...), rand(N...), rand(N...)
        before, expected = copy(b), c + 2a
        arguments = ((_double!, PointerArray.((b, a))), (_add_neighbor!, ((; c = PointerArray(c)), PointerArray(b), 0)))
        kernel, values, _ = join_kernels(arguments, (N, N); unstored = (PointerArray(b),))
        GC.@preserve a b c run_threads(kernel, values, N; seed = 1)
        @test b == before
        @test c == expected
        @test OTHER_CELLS[] == 0

        # a neighbor's new value isn't there
        arguments = (first(arguments), (_add_neighbor!, ((; c = PointerArray(c)), PointerArray(b), 1)))
        kernel, values, _ = join_kernels(arguments, (N, N); unstored = (PointerArray(b),))
        GC.@preserve a b c run_threads(kernel, values, N .- (1, 0, 0); seed = 1)
        @test OTHER_CELLS[] > 0

        # but its old one is, before the launch that stores it
        c .= 0
        kernel, values, _ = join_kernels((last(arguments), first(arguments)), (N, N); unstored = (PointerArray(b),))
        GC.@preserve a b c run_threads(kernel, values, N .- (1, 0, 0); seed = 1)
        @test OTHER_CELLS[] == 0
        @test c[1:5, :, :] == before[2:6, :, :]

        # a thread that leaves the first launch out can't know what it has stored
        lonely = UnstoredArray(b, (2, 2, 2), true)
        OTHER_CELLS[] = 0
        @test lonely[2, 2, 2] == b[2, 2, 2] && OTHER_CELLS[] == 0
        lonely[1, 2, 2]
        @test OTHER_CELLS[] == 1
    end

    for arch in archs
        grid = RectilinearGrid(arch, Float32; size = (40, 12, 6), extent = (1, 1, 1))
        a, b, c = CenterField(grid), CenterField(grid), CenterField(grid)

        function one_after_the_other(launches...)
            foreach(field -> set!(field, (x, y, z) -> sinpi(3x) + y * z), (a, b, c))
            foreach(launch -> launch!(arch, grid, launch...), launches)
            return map(field -> Array(parent(field)), (a, b, c))
        end

        function together(launches...; unread = ())
            foreach(field -> set!(field, (x, y, z) -> sinpi(3x) + y * z), (a, b, c))
            launch_together!(arch, grid, launches...; unread)
            return map(field -> Array(parent(field)), (a, b, c))
        end

        @testset "Same results as one after the other [$(summary(arch))]" begin
            independent = ((:xyz, _double!, b, a), (:xyz, _add_neighbor!, (; c), b, 0))
            @test together(independent...) == one_after_the_other(independent...)
            in_two_sizes = ((:xyz, _double!, b, a), ((40, 12, 5), _add_neighbor!, (; c), b, 0))
            @test together(in_two_sizes...) == one_after_the_other(in_two_sizes...)
            # each cell needs what its neighbor has just stored
            dependent = ((:xyz, _double!, b, a), (:xyz, _add_neighbor!, (; c), b, 1))
            @test together(dependent...) == one_after_the_other(dependent...)
            # and here what its neighbor overwrites
            overwritten = ((:xyz, _sum_below!, b, a), (:xyz, _double!, a, b))
            @test together(overwritten...) == one_after_the_other(overwritten...)
            # launches that can't be one: other dimensions
            @test together((:xyz, _double!, b, a), ((40, 12, 6), _double!, c, b), (:xy, _double!, b, c)) isa Tuple

            _, expected_b, expected_c = one_after_the_other(independent...)
            _, _, c_without_b = together(independent...; unread = (b,))
            @test c_without_b == expected_c

            if joins_launches(arch)
                refused = length(Utils.REFUSED_JOINS)
                together(independent...; unread = (b,))
                @test length(Utils.REFUSED_JOINS) == refused
                @test Array(parent(b)) != expected_b                   # joined, so it isn't stored
                together(dependent...; unread = (b,))
                @test length(Utils.REFUSED_JOINS) == refused + 1
            end
        end
    end
end
