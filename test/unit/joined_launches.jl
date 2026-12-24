include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using InteractiveUtils: code_llvm
using KernelAbstractions: KernelAbstractions as KA, @index, @kernel
using Oceananigans.Architectures: device
using Oceananigans.Utils: Utils, launch_together!, joins_launches, JoinedKernel, JoinedKernels, gather!, is_exchangeable,
                          StoredBeside, SumOfArrays
using Random: MersenneTwister, shuffle

@kernel function _double!(b, a)
    i, j, k = @index(Global, NTuple)
    @inbounds b[i, j, k] = 2 * a[i, j, k]
end

@kernel function _store_group!(b)
    i, j, k = @index(Global, NTuple)
    @inbounds b[i, j, k] = @index(Group, Linear)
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

@kernel function _sum_column!(c, b, Nz)
    i, j = @index(Global, NTuple)
    @inbounds for k in 2:Nz
        c[i, j, k] = c[i, j, k-1] + b[i, j, k]
    end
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

# What an operation computes from two arrays
sum_of_two(i, j, k, grid, a, b) = a[i, j, k] + b[i, j, k]

struct WithNumber{A}
    array :: A
    number :: Int
end

# An element of an array that isn't a number, but holds some
struct TwoNumbers
    a :: Float32
    b :: Tuple{Float32}
end
TwoNumbers(x::Real) = TwoNumbers(x, (x,))
Base.zero(::Type{TwoNumbers}) = TwoNumbers(0)
Base.:*(x::TwoNumbers, y::Float32) = TwoNumbers(x.a * y, (x.b[1] * y,))

# One thread of a launch
struct OneCell{N} <: KA.AbstractKernelContext
    index :: NTuple{N, Int}
end
KA.__index_Global_NTuple(cell::OneCell) = cell.index
KA.__validindex(::OneCell) = true

# What the device's compiler would find in the code: a cell of another thread
const OTHER_CELLS = Ref(0)
@eval Utils note_other_cell() = ($OTHER_CELLS[] += 1; nothing)

function join_kernels(launches, size; unstored = ())
    values, known = Any[], IdDict{Any, Any}()
    layouts = map(((_, args),) -> map(arg -> gather!(values, known, CPU(), arg), args), launches)
    kernels = Tuple{map(((kernel!, _), layout) -> JoinedKernel{typeof(kernel!(device(CPU())).f), layout}, launches, layouts)...}
    accuracies = map(_ -> Val(nothing), launches)
    return JoinedKernels{kernels, accuracies, size, map(a -> known[a], unstored)}(), Tuple(values), layouts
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

    @testset "The arrays that an operation reads" begin
        a, b = (rand(2, 2, 2) for _ in 1:2)
        pa, pb = PointerArray(a), PointerArray(b)
        operation = KernelFunctionOperation{Center, Center, Center}(sum_of_two, nothing, (pa, pb), Float64)
        values, known = Any[], IdDict()
        places = map(arg -> gather!(values, known, CPU(), arg), (pb, operation, pa))
        @test length(values) == 2      # (each array once, and the operation isn't a third one)
        rebuilt = Core.eval(@__MODULE__, :(let arguments = $(Tuple(values)); $(Utils.place_of(places[2], :arguments)) end))
        @test rebuilt === operation
        @test GC.@preserve a b rebuilt[1, 2, 1] == a[1, 2, 1] + b[1, 2, 1]
    end

    @testset "Threads in any order" for seed in 1:3
        a, b, c = rand(N...), zeros(N...), rand(N...)
        expected_b = 2a
        expected_c = c + expected_b
        kernel, values, _ = join_kernels(((_double!, PointerArray.((b, a))), (_add_neighbor!, ((; c = PointerArray(c)), PointerArray(b), 0))), N)
        GC.@preserve a b c run_threads(kernel, values, N; seed)
        @test b == expected_b
        @test c == expected_c
    end

    @testset "Arrays that aren't stored" begin
        a, b, c = rand(N...), rand(N...), rand(N...)
        before, expected = copy(b), c + 2a
        arguments = ((_double!, PointerArray.((b, a))), (_add_neighbor!, ((; c = PointerArray(c)), PointerArray(b), 0)))
        kernel, values, _ = join_kernels(arguments, N; unstored = (PointerArray(b),))
        GC.@preserve a b c run_threads(kernel, values, N; seed = 1)
        @test b == before
        @test c == expected
        @test OTHER_CELLS[] == 0

        # a neighbor's new value isn't there
        arguments = (first(arguments), (_add_neighbor!, ((; c = PointerArray(c)), PointerArray(b), 1)))
        kernel, values, _ = join_kernels(arguments, N; unstored = (PointerArray(b),))
        GC.@preserve a b c run_threads(kernel, values, N .- (1, 0, 0); seed = 1)
        @test OTHER_CELLS[] > 0

        # but its old one is, before the launch that stores it
        c .= 0
        kernel, values, _ = join_kernels((last(arguments), first(arguments)), N; unstored = (PointerArray(b),))
        GC.@preserve a b c run_threads(kernel, values, N .- (1, 0, 0); seed = 1)
        @test OTHER_CELLS[] == 0
        @test c[1:5, :, :] == before[2:6, :, :]
    end

    # A product that is stored has been rounded, and so has to be one that stays in a register. The compiler for a GPU
    # fuses a sum with a product that it can see in the code that Julia gives it.
    @testset "A product in an array that isn't stored is rounded [$T]" for T in (Float32, ComplexF32, TwoNumbers)
        first_number(x) = x isa Real ? x : getfield(x, 1)
        in_a_register(a, i, x, y, z) = (u = Utils.UnstoredArray(a, i); u[i...] = x * y; first_number(u[i...]) + z)
        directly(a, i, x, y, z) = first_number(x * y) + z

        # how many sums see a product, before LLVM changes anything
        function fused_sums(f)
            code = sprint(io -> code_llvm(io, f, Tuple{Array{T, 3}, NTuple{3, Int}, T, Float32, Float32}; optimize = false, debuginfo = :none))
            products = Set(m[1] for m in eachmatch(r"(%\S+) = fmul", code))
            return count(m -> m[1] in products || m[2] in products, eachmatch(r"= f(?:add|sub) (?:contract )?\w+ (\S+), (\S+)", code))
        end
        @test fused_sums(directly) > 0
        @test fused_sums(in_a_register) == 0
        x = T(1.1f0)
        @test in_a_register(Array{T}(undef, 1, 1, 1), (1, 1, 1), x, 0.7f0, 0.1f0) == directly(nothing, nothing, x, 0.7f0, 0.1f0)
    end

    # One kernel replaces `a` beside it, and the next one still needs what a neighbor has in `a`
    @testset "An array that isn't stored, within another one" begin
        a, b, c = rand(N...), rand(N...), rand(N...)
        before, added = copy(b), a[2:6, :, :]
        expected = c[1:5, :, :] + 2a[1:5, :, :] + a[2:6, :, :]
        beside = StoredBeside(PointerArray(a), PointerArray(b))
        arguments = ((_double!, (beside, beside)), (_add_neighbor!, ((; c = PointerArray(c)), PointerArray(b), 0)),
                     (_add_neighbor!, ((; c = PointerArray(c)), PointerArray(a), 1)))
        kernel, values, layouts = join_kernels(arguments, N; unstored = (PointerArray(b),))
        @test all(layout -> all(l -> is_exchangeable(l, only(findall(==(PointerArray(b)), values))), layout), layouts)
        GC.@preserve a b c run_threads(kernel, values, N .- (1, 0, 0); seed = 1)
        @test b == before
        @test c[1:5, :, :] ≈ expected
        @test OTHER_CELLS[] == 0
        # a sum holds arrays of the types that it was made for
        known, values = IdDict{Any, Any}(), Any[]
        @test !is_exchangeable(gather!(values, known, CPU(), SumOfArrays{2}(PointerArray(a), PointerArray(b))), known[PointerArray(b)])
    end

    for arch in archs
        grid = RectilinearGrid(arch, Float32; size = (40, 12, 6), extent = (1, 1, 1))
        a, b, c = CenterField(grid), CenterField(grid), CenterField(grid)

        function one_after_the_other(launches...; workgroup = nothing)
            foreach(field -> set!(field, (x, y, z) -> sinpi(3x) + y * z), (a, b, c))
            foreach(launch -> launch!(arch, grid, launch...; workgroup), launches)
            return map(field -> Array(parent(field)), (a, b, c))
        end

        function together(launches...; unread = (), maxregs = nothing, workgroup = nothing)
            foreach(field -> set!(field, (x, y, z) -> sinpi(3x) + y * z), (a, b, c))
            launch_together!(arch, grid, launches...; unread, maxregs, workgroup)
            return map(field -> Array(parent(field)), (a, b, c))
        end

        @testset "Same results as one after the other [$(summary(arch))]" begin
            independent = ((:xyz, _double!, b, a), (:xyz, _add_neighbor!, (; c), b, 0))
            @test together(independent...) == one_after_the_other(independent...)
            @test together(independent...; maxregs = 64) == one_after_the_other(independent...)
            # a kernel may depend on the shape of its groups
            groups = ((:xyz, _store_group!, b), (:xyz, _double!, a, b))
            workgroup = Val((32, 4))
            @test together(groups...; workgroup) == one_after_the_other(groups...; workgroup) != one_after_the_other(groups...)
            # launches that can't be one: other sizes, and other dimensions
            in_two_sizes = ((:xyz, _double!, b, a), ((40, 12, 5), _add_neighbor!, (; c), b, 0))
            @test together(in_two_sizes...) == one_after_the_other(in_two_sizes...)
            # only a report shows which launches stayed apart
            @test Utils.join_launches(arch, grid, in_two_sizes, ()) == "they are for other cells"
            @test Utils.note_join(independent, "") && !Utils.note_join(in_two_sizes, "they are for other cells")
            report = sprint(Utils.report_joins)
            @test occursin(r"^\d+ of \d+ kinds of launches that asked for it are joined", report)
            @test occursin("NOT joined: _double! + _add_neighbor!: they are for other cells\n", report)
            # each cell needs what its neighbor has just stored
            dependent = ((:xyz, _double!, b, a), (:xyz, _add_neighbor!, (; c), b, 1))
            @test together(dependent...) == one_after_the_other(dependent...)
            # and here what its neighbor overwrites
            overwritten = ((:xyz, _sum_below!, b, a), (:xyz, _double!, a, b))
            @test together(overwritten...) == one_after_the_other(overwritten...)
            in_two_shapes = ((:xyz, _double!, b, a), (:xy, _sum_column!, c, b, 6))
            @test together(in_two_shapes...) == one_after_the_other(in_two_shapes...)

            _, expected_b, expected_c = one_after_the_other(independent...)
            _, _, c_without_b = together(independent...; unread = (b,))
            @test c_without_b == expected_c

            # `a` is replaced beside it, in `b`, and its neighbors still read it as a term of a sum
            beside = StoredBeside(a, b)
            replaced = ((:xyz, _double!, beside, beside), (:xyz, _add_neighbor!, (; c), SumOfArrays{2}(a, a), 1), (:xyz, _add_neighbor!, (; c), b, 0))
            expected_a, _, expected_sum = one_after_the_other(replaced...)
            for unread in ((), (b,))
                refused = length(Utils.REFUSED_JOINS)
                same_a, _, same_sum = together(replaced...; unread)
                @test (same_a, same_sum) == (expected_a, expected_sum)
                @test length(Utils.REFUSED_JOINS) == refused
            end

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
