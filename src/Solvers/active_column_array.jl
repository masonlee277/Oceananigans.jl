using Adapt: Adapt, adapt
using KernelAbstractions: KernelAbstractions as KA, @atomic, @atomicreplace
using KernelInterface: KernelInterface

"""
    ColumnChunks{W, H}

Partition of the columns of a grid into chunks of `W × H`, with the position `slots[I, J]` of every
active chunk in a pool, and 0 for the other chunks. `slots[1, end]` counts the active chunks.
"""
struct ColumnChunks{W, H, S}
    slots :: S
    ColumnChunks{W, H}(slots) where {W, H} = new{W, H, typeof(slots)}(slots)
end

Adapt.adapt_structure(to, chunks::ColumnChunks{W, H}) where {W, H} = ColumnChunks{W, H}(adapt(to, chunks.slots))

# Chunk of column `(i, j)`, and the position of the column in it
@inline function chunk_position(::ColumnChunks{W, H}, i, j) where {W, H}
    I, m = divrem(unsigned(i - 1), W)
    J, n = divrem(unsigned(j - 1), H)
    return I % Int + 1, J % Int + 1, (m + W * n) % Int + 1
end

@inline function chunk_slot(chunks::ColumnChunks, i, j)
    I, J, _ = chunk_position(chunks, i, j)
    return @inbounds chunks.slots[I, J]
end

@inline function activate_chunk!(chunks::ColumnChunks, i, j)
    slots = chunks.slots
    I, J, _ = chunk_position(chunks, i, j)
    empty, claimed = zero(eltype(slots)), typemax(eltype(slots))
    @inbounds if (@atomicreplace slots[I, J] empty => claimed).success
        slots[I, J] = @atomic slots[1, end] += one(eltype(slots))
    end
    return nothing
end

"""
    ActiveColumnArray(background, chunks, pool, size)

Three-dimensional array that equals `background` in every column except those of the active `chunks`,
whose values are in `pool`.
"""
struct ActiveColumnArray{T, B, C, P} <: AbstractArray{T, 3}
    background :: B
    chunks :: C
    pool :: P
    size :: NTuple{3, Int}
end

ActiveColumnArray(background, chunks, pool, size) =
    ActiveColumnArray{eltype(pool), typeof(background), typeof(chunks), typeof(pool)}(background, chunks, pool, size)

Adapt.adapt_structure(to, a::ActiveColumnArray) =
    ActiveColumnArray(a.background, adapt(to, a.chunks), adapt(to, a.pool), a.size)

Base.size(a::ActiveColumnArray) = a.size

@inline function Base.getindex(a::ActiveColumnArray, i::Int, j::Int, k::Int)
    I, J, lane = chunk_position(a.chunks, i, j)
    slot = @inbounds a.chunks.slots[I, J]
    return slot == 0 ? a.background[i, j, k] : @inbounds a.pool[lane, k, slot]
end

# Only columns of active chunks can be written
@inline function Base.setindex!(a::ActiveColumnArray, value, i::Int, j::Int, k::Int)
    I, J, lane = chunk_position(a.chunks, i, j)
    @inbounds a.pool[lane, k, a.chunks.slots[I, J]] = value
    return a
end

Base.Array(a::ActiveColumnArray) = collect(adapt(Array, a))

# One chunk holds the columns of one sub-group of the default workgroup
function column_chunks(arch, Nx, Ny)
    dev = device(arch)
    lanes = KernelInterface.supports_linear_subgroups(dev) ? KernelInterface.sub_group_size(dev) : 32
    W = min(first(heuristic_workgroup(Nx, Ny)), lanes)
    H = cld(lanes, W)
    return ColumnChunks{W, H}(zeros(arch, UInt32, cld(Nx, W), cld(Ny, H) + 1))
end

# The pool has room for every chunk. In unified memory, the slots that are never used take no device memory.
function ActiveColumnArray(arch, background, chunks::ColumnChunks{W, H}, size) where {W, H}
    dev = device(arch)
    pool_size = (W * H, size[3], length(chunks.slots) - Base.size(chunks.slots, 1))
    pool = KernelInterface.supports_unified(dev) ?
        KernelInterface.allocate(dev, eltype(background), pool_size; unified = true) :
        KernelInterface.allocate(dev, eltype(background), pool_size)
    return ActiveColumnArray(background, chunks, pool, size)
end

#####
##### Kernel versions
#####

"""
    ColumnVersions(f)

The kernel function `f`, compiled a second time with its `ActiveColumnArray`s replaced by their
backgrounds. Sub-groups without an active column run that version.
"""
struct ColumnVersions{F} <: Function
    f :: F
end

@inline (versions::ColumnVersions)(ctx::Union{KA.AbstractKernelContext, KA.ConstArgs}, args...) = versions.f(ctx, args...)

@inline function (versions::ColumnVersions)(ctx::KA.CompilerMetadata, args...)
    i, j = KA.__index_Global_NTuple(ctx)
    active = KA.__validindex(ctx) && in_active_chunk(i, j, active_chunks(args))
    if KernelInterface.sub_group_any(active)
        versions.f(ctx, args...)
    else
        versions.f(ctx, column_background(args)...)
    end
    return nothing
end

# Not on the CPU: after a vote, PoCL runs the first work item of a workgroup that is one wide in x twice
@inline votes_on_version(backend) = !(backend isa KA.CPU) && KernelInterface.supports_linear_subgroups(backend)

@inline function Utils.kernel_versions(kernel::KA.Kernel, args::Tuple)
    specialize = !isempty(active_chunks(args)) && votes_on_version(KA.backend(kernel))
    return specialize ? similar(kernel, ColumnVersions(kernel.f)) : kernel
end

@inline in_active_chunk(i, j, ::Tuple{}) = false
@inline in_active_chunk(i, j, chunks::Tuple) = (chunk_slot(first(chunks), i, j) != 0) | in_active_chunk(i, j, Base.tail(chunks))

# The chunks of every `ActiveColumnArray` in a kernel's arguments
@inline active_chunks(arg) = ()
@inline active_chunks(::Tuple{}) = ()
@inline active_chunks(a::ActiveColumnArray) = (a.chunks,)
@inline active_chunks(args::Tuple) = (active_chunks(first(args))..., active_chunks(Base.tail(args))...)

@inline column_background(arg) = arg
@inline column_background(::Tuple{}) = ()
@inline column_background(a::ActiveColumnArray) = a.background
@inline column_background(args::Tuple) = (column_background(first(args)), column_background(Base.tail(args))...)
