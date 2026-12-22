include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Adapt: Adapt
using CanonicalDeviceArrays: CanonicalDeviceArrays, CanonicalDenseField, CanonicalEncodedField, CanonicalLazyField,
    CanonicalSparseField, SumOp, canonical_arrays_enabled, element_offset, layout, reduce_dims, row_alignment,
    rows_end_at_sectors
using CUDA: CUDA
using CUDA.CUDACore: CUDACore, GPUCompiler
using KernelAbstractions: @atomic, @Const, @index, @kernel
using Test: @test, @test_throws, @testset

using Oceananigans: Oceananigans, CenterField, Field, Center, Face, Bounded, Periodic, RectilinearGrid, set!
using Oceananigans.BoundaryConditions: getbc
using Oceananigans.Grids: with_field_layout
using Oceananigans.Utils: PreparedInterpolation, StaticStridesOffsetArray, _interpolate, launch!

const CUDAExt = Base.get_extension(Oceananigans, :OceananigansCUDAExt)

device_array(a::Array{T, N}, address) where {T, N} =
    CUDA.CuDeviceArray{T, N, CUDA.AS.Global}(Core.LLVMPtr{T, CUDA.AS.Global}(address), size(a))

# Lowers arrays in host memory as if they were at `BASE_ADDRESS` in device memory. Nothing is loaded from there.
struct AddressAdaptor end
const BASE_ADDRESS = UInt(0x0000_7f00_0040_0000)
Adapt.adapt_storage(::AddressAdaptor, a::Array) = device_array(a, BASE_ADDRESS)

# Lowers arrays in host memory to device arrays that the host can load from
struct HostMemoryAdaptor end
Adapt.adapt_storage(::HostMemoryAdaptor, a::Array) = device_array(a, UInt(pointer(a)))

# The element of the storage that `leaf[i, j, k]` refers to
storage_index(leaf, I) = (Int(UInt(pointer(leaf))) - Int(BASE_ADDRESS)) ÷ Base.elsize(typeof(leaf)) + element_offset(leaf, Tuple(I)) + 1

# `a` stores the linear index of every element of its storage
same_elements(leaf, a) = all(storage_index(leaf, I) == first(a[I]) for I in CartesianIndices(axes(a)))

lower(a) = CUDAExt.canonical_leaf(AddressAdaptor(), a)
lower(a::StaticStridesOffsetArray) = CUDAExt.canonical_leaf(AddressAdaptor(), a, adapted_parent(parent(a)))
adapted_parent(a) = a
adapted_parent(a::Array) = Adapt.adapt(AddressAdaptor(), a)

numbered(::Type{T}, n) where T = collect(T, 1:n)

const CASES = (((26, 14, 10), (-5, -5, -5)), ((32, 8, 6), (0, 0, 0)), ((16, 8, 6), (3, 3, 3)),
               ((37, 9, 7), (-3, -2, 0)), ((138, 5, 3), (-5, -1, -1)), ((1, 1, 12), (0, 0, -4)))

@testset "Canonical device arrays refer to the same elements, $T, size $dims, offsets $offsets" for T in (Float32, Float64), (dims, offsets) in CASES
    strided = StaticStridesOffsetArray(reshape(numbered(T, prod(dims)), dims), offsets...)
    @test same_elements(lower(strided), strided)

    pitched = CUDAExt.aligned_pitch_params(T, dims, offsets)
    pitched = CUDAExt.AlignedPitchedOffsetArray(numbered(T, pitched.total_len), dims, offsets)
    @test same_elements(lower(pitched), pitched)
    @test same_elements(lower(parent(pitched)), parent(pitched))
    alignment = row_alignment(T, typeof(layout(lower(pitched))))
    @test alignment >= (rows_end_at_sectors() ? 64 : 128)
    @test all(j -> sizeof(T) * (storage_index(lower(pitched), (1, j, 1)) - 1) % alignment == 0, axes(pitched, 2))

    for W in (32, 64)
        blocked = CUDAExt.column_blocked_params(dims, offsets; W)
        blocked = CUDAExt.ColumnBlockedOffsetArray(numbered(T, blocked.total_len), dims, offsets; W)
        @test same_elements(lower(blocked), blocked)
        @test same_elements(lower(parent(blocked)), parent(blocked))

        for new_offsets in (offsets, (0, 1, -2))
            shifted = StaticStridesOffsetArray(parent(blocked), new_offsets...)
            @test same_elements(lower(shifted), shifted)
        end

        interleaved = CUDAExt.aosoa32z_params(dims, offsets, 4; W)
        interleaved = CUDAExt.AoSoA32zTupleArray{T, 4}(numbered(T, interleaved.total_len), dims, offsets; W)
        for slot in 1:4
            slice = CUDAExt.field_view(interleaved, Val(slot))
            @test same_elements(lower(slice), slice)
            @test same_elements(CUDAExt.field_view(lower(interleaved), Val(slot)), slice)
        end

        pairs = CUDAExt.AoS2ColumnBlockedOffsetArray(Vector, T, dims, offsets; W)
        parent(pairs) .= tuple.(eachindex(parent(pairs)), 0)
        @test same_elements(lower(pairs).storage, pairs)
    end

    for new_offsets in (offsets, (0, 1, -2))
        shifted = StaticStridesOffsetArray(parent(pitched), new_offsets...)
        @test same_elements(lower(shifted), shifted)
    end
end

@testset "The type of a canonical device array does not depend on where the array starts" begin
    lowered(dims, offsets) = typeof(lower(StaticStridesOffsetArray(zeros(Float32, dims), offsets...)))
    @test lowered((26, 14, 10), (-5, -5, -5)) == lowered((26, 14, 11), (-5, -5, -4))
    @test lowered((26, 14, 10), (-5, -5, -5)) != lowered((26, 15, 10), (-5, -5, -5))
end

@testset "Boundary conditions on reduced arrays" begin
    grid = RectilinearGrid(size = (4, 5, 6), extent = (1, 1, 1), halo = (3, 3, 3), topology = (Periodic, Periodic, Bounded))

    for location in ((Nothing, Center, Center), (Center, Nothing, Center), (Center, Center, Nothing), (Nothing, Center, Nothing))
        field = Field{location...}(grid)
        set!(field, reshape(numbered(Float64, prod(size(field))), size(field)))
        data = field.data
        reduced = Val(map(==(Nothing), location))
        GC.@preserve data begin
            leaf = CUDAExt.canonical_leaf(HostMemoryAdaptor(), data, Adapt.adapt(HostMemoryAdaptor(), parent(data)))
            leaf = reduce_dims(leaf, reduced)
            @test all(getbc(leaf, i, j, grid) == getbc(field, i, j, grid) for i in 1:4, j in 1:4)
        end
    end
end

@kernel function _load_arguments!(args, grid)
    i, j, k = @index(Global, NTuple)
end

struct LowerHalf <: CanonicalDeviceArrays.BackgroundMask end
CanonicalDeviceArrays.is_stored(::LowerHalf, i, j, k) = k < 3
CanonicalDeviceArrays.background(::LowerHalf, ::Type{T}, i, j, k) where T = zero(T)

# The type that `args` have in the kernels that `launch!` compiles for them, with and without a bounds check
function launched_type(grid, args)
    signatures = Type[]
    GPUCompiler.with_compile_hook(job -> (push!(signatures, job.source.specTypes); nothing)) do
        launch!(GPU(), grid, :xyz, _load_arguments!, args, grid)
    end
    return only(unique(signature.parameters[3] for signature in signatures))
end

parts(T) = T isa DataType ? mapreduce(parts, vcat, T.parameters; init = Any[T]) : Any[]

is_host_or_rebuilt(T) = T <: Union{CUDACore.HostAliasedArg, CUDA.CuArray, Field} ||
                        contains(string(nameof(T)), r"(Parent3D|Array)Dev$") ||
                        (T <: OffsetArrays.OffsetArray && !(T <: OffsetArrays.OffsetArray{<:Any, <:Any, <:AbstractRange}))

if CUDA.functional() && canonical_arrays_enabled()
    @testset "Kernels are launched with canonical device arrays, $layout" for layout in (:legacy, :aligned_pitched, :column_blocked)
        with_field_layout(layout) do
            grid = RectilinearGrid(GPU(), Float32; size = (8, 8, 8), halo = (3, 3, 3), x = (0, 1), y = (0, 1), z = collect(0:8),
                                   topology = (Periodic, Periodic, Bounded))
            field, plane = CenterField(grid), Field{Center, Center, Nothing}(grid)
            data = field.data
            pairs = CUDAExt.AoS2ColumnBlockedOffsetArray(CUDA.CuVector, Float32, (14, 14, 14), (-3, -3, -3))

            arrays = (; dense = (data, CanonicalDenseField),
                        reduced = (plane, CanonicalDenseField),
                        encoded = (pairs, CanonicalEncodedField),
                        sparse = (CanonicalSparseField(Float32, 3, data, LowerHalf()), CanonicalSparseField),
                        lazy = (CanonicalLazyField(Float32, 3, SumOp(), (data, data)), CanonicalLazyField))

            for (array, Family) in arrays
                converted = CUDA.cudaconvert(array)
                @test CUDA.cudaconvert(converted) === converted
                @test CUDACore.device_type(typeof(converted)) <: Family

                for args in (array, (array, 1), (a = array, b = (c = array,)), (array, grid))
                    launched = launched_type(grid, args)
                    @test launched == CUDACore.device_type(typeof(CUDA.cudaconvert(args)))
                    @test any(T -> T <: Family, parts(launched))
                    @test !any(is_host_or_rebuilt, parts(launched))
                end
            end
        end
    end
end

@kernel function _read_parent!(out, a)
    I = @index(Global, NTuple)
    @inbounds out[I...] = parent(a)[I...]
end

@kernel function _read_const_parent!(out, @Const(a))
    I = @index(Global, NTuple)
    @inbounds out[I...] = parent(a)[I...]
end

# Everything a kernel can learn about an array of which it doesn't know the axes
@kernel function _read_with_axes!(out, a)
    I = @index(Global, NTuple)
    J = I .+ map(first, axes(a)) .- 1
    @inbounds out[I...] = a[J...] + size(a, 1) + 100 * firstindex(a, 1) + 10000 * lastindex(a, 1) + length(a)
end

@kernel function _add_atomically!(a)
    I = @index(Global, NTuple)
    J = I .+ map(first, axes(a)) .- 1
    @inbounds @atomic a[J...] += evalpoly(10, I)
end

@kernel function _add_atomically_with_logical_indices!(a)
    i, j, k = @index(Global, NTuple)
    @inbounds @atomic a[i, j, k] += 1
end

@kernel function _add_atomically_with_linear_index!(a)
    n = @index(Global, Linear)
    @inbounds @atomic a[n] += n
end

@kernel function _interpolate_table!(out, table, base, fractions)
    n = @index(Global)
    @inbounds out[n] = _interpolate(table, PreparedInterpolation{length(fractions), Int, eltype(fractions)}(base + n - 1, fractions))
end

@kernel function _interpolate_const_table!(out, @Const(table), base, fractions)
    n = @index(Global)
    @inbounds out[n] = _interpolate(table, PreparedInterpolation{length(fractions), Int, eltype(fractions)}(base + n - 1, fractions))
end

function run_kernel(kernel!, arch, worksize, args...)
    out = zeros(arch, Float64, worksize...)
    backend = Oceananigans.Architectures.device(arch)
    kernel!(backend, 16)(out, args...; ndrange = worksize)
    return Array(out)
end

if CUDA.functional() && canonical_arrays_enabled()
    host, gpu = Oceananigans.CPU(), Oceananigans.GPU()
    on_gpu(a) = StaticStridesOffsetArray(CUDA.CuArray(parent(a)), map(r -> first(r) - 1, axes(a))...)

    @testset "Kernels see the shape and the parent of arrays with axes $ranges" for ranges in ((-2:9,), (4:9,), (1:7,), (-2:9, -1:5), (0:6, 1:3), (1:4, 1:5, 1:3))
        a = StaticStridesOffsetArray(reshape(numbered(Float64, prod(length.(ranges))), length.(ranges)), (first.(ranges) .- 1)...)
        for kernel! in (_read_parent!, _read_const_parent!, _read_with_axes!)
            @test run_kernel(kernel!, gpu, size(a), on_gpu(a)) == run_kernel(kernel!, host, size(a), a)
        end

        device_a = on_gpu(a)
        _add_atomically!(CUDA.CUDABackend(), 16)(device_a; ndrange = size(a))
        added = [evalpoly(10, Tuple(I)) for I in CartesianIndices(size(a))]
        @test Array(parent(device_a)) == parent(a) .+ added

        fractions = ntuple(d -> d / 8, ndims(a))
        for kernel! in (_interpolate_table!, _interpolate_const_table!)
            @test run_kernel(kernel!, gpu, (2,), on_gpu(a), 1, fractions) == run_kernel(kernel!, host, (2,), a, 1, fractions)
        end
    end

    @testset "Kernels that ask a field for a shape that it lost don't compile, $layout" for layout in (:legacy, :aligned_pitched, :column_blocked)
        with_field_layout(layout) do
            grid = RectilinearGrid(gpu, Float32; size = (8, 8, 8), halo = (3, 3, 3), extent = (1, 1, 1))
            field = CenterField(grid)
            for kernel! in (_read_parent!, _read_const_parent!, _read_with_axes!), a in (field, field.data)
                @test_throws "shape_unknown_in_kernels" run_kernel(kernel!, gpu, (8, 8, 8), a)
            end

            for kernel! in (_add_atomically!, _add_atomically_with_logical_indices!, _add_atomically_with_linear_index!)
                @test_throws "shape_unknown_in_kernels" kernel!(CUDA.CUDABackend(), 16)(field; ndrange = (8, 8, 8))
            end

            # the array below the offsets has its shape
            set!(field, reshape(numbered(Float32, 512), 8, 8, 8))
            @test run_kernel(_read_with_axes!, gpu, size(parent(field)), parent(field)) ==
                  run_kernel(_read_with_axes!, host, size(parent(field)), Array(parent(field)))

            for kernel! in (_add_atomically!, _add_atomically_with_linear_index!)
                fill!(parent(field), 0)
                expected = zeros(Float32, size(parent(field)))
                kernel!(CUDA.CUDABackend(), 16)(parent(field); ndrange = size(expected))
                kernel!(Oceananigans.Architectures.device(host), 16)(expected; ndrange = size(expected))
                @test Array(parent(field)) == expected
            end
        end
    end
end
