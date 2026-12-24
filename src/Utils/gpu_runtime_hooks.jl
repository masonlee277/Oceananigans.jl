#####
##### Device runtime hooks: Green contexts, sparse warp masks, CoW pointer swap, and paired views
#####

using Base.Broadcast: Broadcasted
using GPUArraysCore: AbstractGPUArray
using KernelInterface: KernelInterface
using SparseArrays: AbstractSparseMatrixCSC, CHOLMOD

# Whether the environment variable `variable`, a list separated by commas, contains `optimization`
lists(variable, optimization) = any(==(optimization) ∘ strip, eachsplit(get(ENV, variable, ""), ','))
switched_off(optimization) = lists("AEOLUS_INFRA_DISABLE", optimization)
switched_on(optimization) = lists("AEOLUS_INFRA_ENABLE", optimization)

"""
    compress_memory!(arch, x)

Move the large arrays of `x` into memory that the hardware compresses without loss, where `arch` has it, so that fewer bytes come from
memory. `x` is a field, an array, a solver, or a tuple of them. Their values stay as they are, and they take as much memory as before.

Choose arrays whose neighbors in x have nearly the same value, or are zero. The others gain nothing. And choose few for a kernel that goes
up the columns: it is up to four times as slow if all it touches at once is more than about 1 GB of such memory. Call this before a time
step is captured as a graph.
"""
compress_memory!(arch, x) = nothing

"""
    smooth_storage(x)

The arrays of `x` whose neighbors in x have nearly the same value, or are zero, for [`compress_memory!`](@ref). Each type that has such
arrays names them with a method beside its definition, so that nobody keeps a list of the arrays of others. Nothing for all other types.
"""
smooth_storage(x) = ()
smooth_storage(x::Union{Tuple, NamedTuple}) = map(smooth_storage, values(x))

"""
    keeps_its_numbers(::Type{T}) -> Bool

Whether the numbers in an object of type `T`, and in all that it is made of, stay the same while a model runs, as the parameters of a
scheme do. Where the compiler can use that, kernels are compiled for their values. Launched with others, they are compiled once more.
Each type with many such numbers says so with a method beside its definition. Not for one with a number that changes in each step.
"""
keeps_its_numbers(T) = false

"""
    KeptNumbers(values)

Numbers that stay the same while a model runs, integers as well, for an argument of a kernel that has no type of its own to say so, or
that changes otherwise. Nothing else goes in here, as a size would. They come back with `kept[]`.
"""
struct KeptNumbers{V}
    values :: V
end

KeptNumbers(kept::KeptNumbers) = kept
Base.getindex(kept::KeptNumbers) = kept.values

"""
    abstract type DeviceRuntimeObject

Supertype of objects through which a model controls its device, such as streams and contexts.
They never hold fields or other model data.
"""
abstract type DeviceRuntimeObject end

"""
    follows_the_fields(x)

Whether kernels write the arrays of `x` in each step, from the fields of a model. Maps of the cells that hold something are
like that. They can lie beside coefficients, but they are state: whoever compares or saves what a model computes before its
first step leaves them out.
"""
follows_the_fields(x) = false

#####
##### Green context fork-join hooks (extended by GPU extensions)
#####

green_ctx_create(arch; kwargs...) = nothing
green_ctx_active_split(arch, green_context) = nothing
green_ctx_retune!(arch, green_context, compute_time_ms::Real, memory_time_ms::Real) = false
green_ctx_calibrate!(arch, green_context, branch_a, branch_b; warmup::Int = 1, reps::Int = 3) = false
green_ctx_fork_join!(arch, green_context, branch_a::FA, branch_b::FB) where {FA, FB} = (branch_a(), branch_b())

#####
##### Sparse warp activity mask (`1 bit / 32-thread warp`)
#####

struct SparseWarpMask{A <: AbstractVector{UInt32}}
    bits :: A
    nwarps :: Int
    block_size :: Int
    ndrange :: NTuple{3, Int}
end

# With `WholeRows`, all lanes of a warp mark the same row of 32 cells, so that one of them can mark for the warp
struct SparseWarpMaskDev{P, WholeRows}
    ptr :: P
    nwarps :: Int32
    warps_per_block :: Int32
end

SparseWarpMaskDev(ptr::P, nwarps, warps_per_block) where P = SparseWarpMaskDev{P, false}(ptr, nwarps, warps_per_block)

# A launch over all three dimensions from the first cell on, in workgroups whose rows are made of whole warps
@inline whole_rows(workgroup, worksize) = false
@inline whole_rows(::Type{StaticSize{W}}, ::StaticSize{S}) where {W, S} = S isa NTuple{3, Int} && W[1] % 32 == 0

@inline specialize_for_launch(mask::SparseWarpMaskDev{P}, workgroup, worksize) where P =
    SparseWarpMaskDev{P, whole_rows(workgroup, worksize)}(mask.ptr, mask.nwarps, mask.warps_per_block)

function allocate_sparse_warp_mask(arch, ndrange::NTuple{3, Int};
                                   block_size::Int = 256,
                                   workgroup::Union{Nothing, Tuple} = nothing)
    block_size > 0 || throw(ArgumentError("`block_size` must be positive, got $block_size"))
    if workgroup === nothing
        nwarps = cld(prod(ndrange), block_size) * cld(block_size, 32)
        effective_block_size = block_size
    else
        1 <= length(workgroup) <= 3 || throw(ArgumentError("`workgroup` must have 1 to 3 dimensions, got $(repr(workgroup))"))
        bx = Int(workgroup[1])
        by = length(workgroup) >= 2 ? Int(workgroup[2]) : 1
        bz = length(workgroup) == 3 ? Int(workgroup[3]) : 1
        (bx > 0 && by > 0 && bz > 0) || throw(ArgumentError("`workgroup` entries must be positive integers, got $(repr(workgroup))"))
        effective_block_size = bx * by * bz
        nblocks = cld(ndrange[1], bx) * cld(ndrange[2], by) * cld(ndrange[3], bz)
        nwarps = nblocks * cld(effective_block_size, 32)
    end
    nwords = max(1, cld(nwarps, 32))
    bits = KernelInterface.zeros(Architectures.device(arch), UInt32, nwords)
    return SparseWarpMask(bits, nwarps, effective_block_size, ndrange)
end

mask_bytes(mask::SparseWarpMask) = sizeof(mask.bits)
zero_sparse_warp_mask!(mask::SparseWarpMask) = (fill!(mask.bits, zero(UInt32)); mask)
zero_sparse_warp_mask!(::Nothing) = nothing

Adapt.adapt_structure(to, mask::SparseWarpMask) =
    SparseWarpMask(Adapt.adapt(to, mask.bits), mask.nwarps, mask.block_size, mask.ndrange)

@inline mark_active_warp!(::Nothing, warp_index::Integer, active::Bool) = nothing

@inline function mark_active_warp!(mask::SparseWarpMask, warp_index::Integer, active::Bool)
    wid = Int(warp_index)
    if active && 0 <= wid < mask.nwarps
        word_index = (wid >> 5) + 1
        bit_mask = one(UInt32) << (wid & 31)
        @inbounds @atomic mask.bits[word_index] |= bit_mask
    end
    return nothing
end

@inline warp_is_active(::Nothing, warp_index::Integer) = true

@inline function warp_is_active(mask::SparseWarpMask, warp_index::Integer)
    wid = Int(warp_index)
    (0 <= wid < mask.nwarps) || return false
    word_index = (wid >> 5) + 1
    bit_index = wid & 31
    return ((@inbounds mask.bits[word_index] >> bit_index) & one(UInt32)) != zero(UInt32)
end

#####
##### Copy-on-Write pointer-swap container (`CoWPointerSwapArray`)
#####

mutable struct BufferSlot{T, N, A <: AbstractArray{T, N}}
    data :: A
    refcount :: Int
    id :: Int
end

const NEXT_COW_SLOT_ID = Threads.Atomic{Int}(0)

function BufferSlot(data::A, refcount::Int = 1) where {T, N, A <: AbstractArray{T, N}}
    slot_number = Threads.atomic_add!(NEXT_COW_SLOT_ID, 1) + 1
    return BufferSlot{T, N, A}(data, refcount, slot_number)
end

mutable struct BufferPool{T, N, A <: AbstractArray{T, N}}
    slots :: Vector{BufferSlot{T, N, A}}
end

function acquire_free_slot!(pool::BufferPool{T, N, A}, template::A) where {T, N, A}
    for slot in pool.slots
        slot.refcount == 0 && return slot
    end
    slot = BufferSlot(similar(template), 0)
    push!(pool.slots, slot)
    return slot
end

# An array that holds a GPU array is a GPU array itself, so that host operations on it and on views of it run as kernels
for (SwapArray, Supertype) in ((:HostPointerSwapArray, :AbstractArray), (:GPUPointerSwapArray, :AbstractGPUArray))
    @eval begin
        mutable struct $SwapArray{T, N, A <: AbstractArray{T, N}} <: $Supertype{T, N}
            active :: BufferSlot{T, N, A}
            pool :: BufferPool{T, N, A}
            halo_dirty :: Bool
            $SwapArray(active::BufferSlot{T, N, A}, pool::BufferPool{T, N, A}) where {T, N, A} = new{T, N, A}(active, pool, false)
        end

        Base.size(x::$SwapArray) = size(x.active.data)
        Base.axes(x::$SwapArray) = axes(x.active.data)
        Base.IndexStyle(::Type{<:$SwapArray{T, N, A}}) where {T, N, A} = IndexStyle(A)
        Base.parent(x::$SwapArray) = x.active.data
        Base.BroadcastStyle(::Type{$SwapArray{T, N, A}}) where {T, N, A} = Base.BroadcastStyle(A)
        Base.similar(x::$SwapArray, ::Type{E}, dims::Dims) where E = similar(x.active.data, E, dims)
        Base.copy(x::$SwapArray) = copy(x.active.data)
        Base.dataids(x::$SwapArray) = Base.dataids(x.active.data)
        Base.unaliascopy(x::$SwapArray) = CoWPointerSwapArray(copy(x.active.data); allocate_spare = false)

        Base.@propagate_inbounds Base.getindex(x::$SwapArray{T, N}, I::Vararg{Int, N}) where {T, N} = getindex(x.active.data, I...)
        # by the position in memory, as reductions read an array of this `IndexStyle`
        Base.@propagate_inbounds Base.getindex(x::$SwapArray, i::Int) = getindex(x.active.data, i)
        Base.@propagate_inbounds Base.getindex(x::$SwapArray{T, 1}, i::Int) where T = getindex(x.active.data, i)

        Base.@propagate_inbounds function Base.setindex!(x::$SwapArray{T, N}, v, I::Vararg{Int, N}) where {T, N}
            prepare_write!(x; overwrite_mode = :partial)
            setindex!(x.active.data, v, I...)
            return x
        end

        function Base.fill!(x::$SwapArray, v)
            prepare_write!(x; overwrite_mode = :full_interior)
            fill!(x.active.data, v)
            return x
        end

        Base.copyto!(dst::$SwapArray, src::$SwapArray) =
            typeof(dst) === typeof(src) ? cow_copy_parent!(dst, src) : copyto_cow_fallback!(dst, src.active.data)
    end
end

const CoWPointerSwapArray{T, N, A} = Union{HostPointerSwapArray{T, N, A}, GPUPointerSwapArray{T, N, A}}

pointer_swap_array(slot, pool) = HostPointerSwapArray(slot, pool)
pointer_swap_array(slot::BufferSlot{<:Any, <:Any, <:AbstractGPUArray}, pool) = GPUPointerSwapArray(slot, pool)

"The buffer that holds the elements of `x` now."
active_data(x) = x
active_data(x::CoWPointerSwapArray) = x.active.data
active_data(bc::Broadcasted) = Broadcasted(bc.style, bc.f, map(active_data, bc.args), bc.axes)

function CoWPointerSwapArray(data::A; pool::Union{Nothing, BufferPool{T, N, A}} = nothing,
                             allocate_spare::Bool = true) where {T, N, A <: AbstractArray{T, N}}
    slot = BufferSlot(data, 1)
    if pool === nothing
        slots = BufferSlot{T, N, A}[slot]
        allocate_spare && push!(slots, BufferSlot(similar(data), 0))
        resolved_pool = BufferPool{T, N, A}(slots)
    else
        push!(pool.slots, slot)
        resolved_pool = pool
    end
    return pointer_swap_array(slot, resolved_pool)
end

function cow_pair(primary::A, snapshot::A) where {T, N, A <: AbstractArray{T, N}}
    size(primary) == size(snapshot) ||
        throw(ArgumentError("CoW pair arrays must share the same size, got $(size(primary)) and $(size(snapshot))"))
    primary_slot = BufferSlot(primary, 1)
    snapshot_slot = BufferSlot(snapshot, 1)
    pool = BufferPool{T, N, A}(BufferSlot{T, N, A}[primary_slot, snapshot_slot])
    return pointer_swap_array(primary_slot, pool), pointer_swap_array(snapshot_slot, pool)
end

OffsetArrays.offsets(x::CoWPointerSwapArray) = OffsetArrays.offsets(x.active.data)
KernelInterface.get_backend(x::CoWPointerSwapArray) = KernelInterface.get_backend(x.active.data)
Architectures.architecture(x::CoWPointerSwapArray) = Architectures.architecture(x.active.data)

# On its own architecture the array stays what it is, so that whoever keeps it reads the buffer in use, not the one of now
function Architectures.on_architecture(arch::Architectures.AbstractSerialArchitecture, x::CoWPointerSwapArray)
    moved = Architectures.on_architecture(arch, x.active.data)
    return moved === x.active.data ? x : moved
end

slot_id(x::CoWPointerSwapArray) = x.active.id

function cow_copy_parent!(dst::CoWPointerSwapArray{T, N, A}, src::CoWPointerSwapArray{T, N, A}) where {T, N, A}
    size(dst) == size(src) ||
        throw(DimensionMismatch("CoW destination size $(size(dst)) does not match source size $(size(src))"))
    dst.active === src.active && return dst
    dst.active.refcount -= 1
    if dst.pool !== src.pool
        for slot in dst.pool.slots
            slot in src.pool.slots || push!(src.pool.slots, slot)
        end
        dst.pool = src.pool
    end
    dst.active = src.active
    src.active.refcount += 1
    dst.halo_dirty = src.halo_dirty
    return dst
end

cow_copy_parent!(dst, src) = copyto!(dst, active_data(src))

"""
    exchange_memory!(a, b)

Let the two arrays of a [`cow_pair`](@ref) take each other's memory, so that each has the values of the other one. Nothing is
moved. For somebody who has computed the next values of `a` in the memory of `b`, because `a` was still needed.
"""
function exchange_memory!(a::CoWPointerSwapArray, b::CoWPointerSwapArray)
    can_exchange_memory(a, b) || throw(ArgumentError("only the two arrays of a pair can exchange their memory"))
    a.active, b.active = b.active, a.active
    a.halo_dirty, b.halo_dirty = b.halo_dirty, a.halo_dirty
    return a
end

can_exchange_memory(a, b) = false
can_exchange_memory(a::CoWPointerSwapArray, b::CoWPointerSwapArray) = a.pool === b.pool

function copyto_cow_fallback!(dst::CoWPointerSwapArray, src::AbstractArray)
    prepare_write!(dst; overwrite_mode = :full_interior)
    copyto!(dst.active.data, src)
    return dst
end

Base.copyto!(dst::HostPointerSwapArray, src::AbstractArray) = copyto_cow_fallback!(dst, src)
Base.copyto!(dst::HostPointerSwapArray, src::CHOLMOD.Dense) = copyto_cow_fallback!(dst, src)
Base.copyto!(dst::HostPointerSwapArray{T}, src::CHOLMOD.Dense{T}) where {T <: CHOLMOD.VTypes} = copyto_cow_fallback!(dst, src)
Base.copyto!(dst::HostPointerSwapArray{T, 2}, src::CHOLMOD.Dense{T}) where {T <: CHOLMOD.VTypes} = copyto_cow_fallback!(dst, src)
Base.copyto!(dst::HostPointerSwapArray{<:Any, 2}, src::AbstractSparseMatrixCSC) = copyto_cow_fallback!(dst, src)

const GPUArrayOrView = Union{AbstractGPUArray, SubArray{<:Any, <:Any, <:AbstractGPUArray}, Base.ReshapedArray{<:Any, <:Any, <:AbstractGPUArray}}

Base.copyto!(dst::GPUPointerSwapArray, src::GPUArrayOrView) = copyto_cow_fallback!(dst, src)
Base.copyto!(dst::GPUPointerSwapArray, src::Array) = copyto_cow_fallback!(dst, src)

Base.copyto!(dst::Array{T}, first_dst::Integer, src::GPUPointerSwapArray{T}, first_src::Integer, n::Integer) where T =
    copyto!(dst, first_dst, src.active.data, first_src, n)

function Base.copyto!(dst::GPUPointerSwapArray{T}, first_dst::Integer, src::Array{T}, first_src::Integer, n::Integer) where T
    prepare_write!(dst; overwrite_mode = :partial)
    copyto!(dst.active.data, first_dst, src, first_src, n)
    return dst
end

# Views and reshapes look up the active buffer when they are used. They may be written to, which must not reach the other
# arrays that share the buffer.
function Base.view(x::GPUPointerSwapArray, I::Vararg{Any, N}) where N
    prepare_write!(x; overwrite_mode = :copy_on_write)
    return invoke(view, Tuple{AbstractArray, Vararg{Any, N}}, x, I...)
end

function Base.reshape(x::GPUPointerSwapArray, dims::Dims{N}) where N
    prepare_write!(x; overwrite_mode = :copy_on_write)
    return invoke(reshape, Tuple{AbstractArray, Dims{N}}, x, dims)
end

Base.BroadcastStyle(W::Type{<:Adapt.WrappedArray{T, N, GPUPointerSwapArray, GPUPointerSwapArray{T}}}) where {T, N} =
    typeof(Base.BroadcastStyle(Adapt.unwrap_type(W)))(Val(N))

function Base.Broadcast.materialize!(dst::CoWPointerSwapArray, bc::Broadcasted)
    bc = active_data(bc)      # so that a destination that is an argument as well is recognized
    if dst.active.refcount > 1
        old_slot = dst.active
        new_slot = acquire_free_slot!(dst.pool, old_slot.data)
        Base.Broadcast.materialize!(new_slot.data, bc)
        old_slot.refcount -= 1
        new_slot.refcount = 1
        dst.active = new_slot
        dst.halo_dirty = false
        return dst
    end
    Base.Broadcast.materialize!(dst.active.data, bc)
    return dst
end

prepare_write!(arr; overwrite_mode::Symbol = :full_interior) = arr

function prepare_write!(arr::CoWPointerSwapArray; overwrite_mode::Symbol = :full_interior)
    overwrite_mode in (:full_interior, :partial, :copy_on_write) ||
        throw(ArgumentError("`overwrite_mode` must be :full_interior, :partial, or :copy_on_write; got $(repr(overwrite_mode))"))
    arr.active.refcount <= 1 && return arr.active.data
    old_slot = arr.active
    new_slot = acquire_free_slot!(arr.pool, old_slot.data)
    old_slot.refcount -= 1
    new_slot.refcount = 1
    arr.active = new_slot
    if overwrite_mode === :full_interior
        arr.halo_dirty = true
    else
        copyto!(new_slot.data, old_slot.data)
        arr.halo_dirty = false
    end
    return arr.active.data
end

# Arrays that share a buffer still share one in the copy
Base.deepcopy_internal(x::GPUPointerSwapArray, stackdict::IdDict) = invoke(Base.deepcopy_internal, Tuple{Any, IdDict}, x, stackdict)

Adapt.adapt_structure(to, x::CoWPointerSwapArray) = Adapt.adapt(to, x.active.data)

@inline cow_parity(::Any) = false
@inline cow_parity(x::CoWPointerSwapArray) = x.active !== @inbounds x.pool.slots[1]
@inline cow_parity(x::AbstractArray) = (p = parent(x); p === x ? false : cow_parity(p))
@inline cow_parity(::Tuple{}) = false
@inline cow_parity(xs::Tuple) = cow_parity(first(xs)) || cow_parity(Base.tail(xs))
@inline cow_parity(xs::NamedTuple) = cow_parity(values(xs))

"Which of the buffers that `x` takes turns with is in use, by its number. 1 for an array that has only one."
buffer_number(x::CoWPointerSwapArray) = findfirst(slot -> slot === x.active, x.pool.slots)
buffer_number(x) = 1

struct CoWSlotSnapshot
    arrays :: Vector{Tuple{CoWPointerSwapArray, BufferSlot, Bool}}
    slots :: Vector{Tuple{BufferSlot, Int}}
end

function collect_cow_arrays!(seen_arrays::Base.IdSet{Any}, seen_slots::Base.IdSet{Any},
                             array_records::Vector{Tuple{CoWPointerSwapArray, BufferSlot, Bool}},
                             slot_records::Vector{Tuple{BufferSlot, Int}}, x)
    if x isa CoWPointerSwapArray
        x in seen_arrays && return nothing
        push!(seen_arrays, x)
        push!(array_records, (x, x.active, x.halo_dirty))
        for slot in x.pool.slots
            if !(slot in seen_slots)
                push!(seen_slots, slot)
                push!(slot_records, (slot, slot.refcount))
            end
        end
        return nothing
    elseif x isa AbstractArray
        p = parent(x)
        p === x || collect_cow_arrays!(seen_arrays, seen_slots, array_records, slot_records, p)
        return nothing
    elseif x isa NamedTuple
        for value in values(x)
            collect_cow_arrays!(seen_arrays, seen_slots, array_records, slot_records, value)
        end
        return nothing
    elseif x isa Tuple
        for value in x
            collect_cow_arrays!(seen_arrays, seen_slots, array_records, slot_records, value)
        end
        return nothing
    end
    return nothing
end

function snapshot_cow_slots(targets...)
    array_records = Tuple{CoWPointerSwapArray, BufferSlot, Bool}[]
    slot_records = Tuple{BufferSlot, Int}[]
    seen_arrays = Base.IdSet{Any}()
    seen_slots = Base.IdSet{Any}()
    for target in targets
        collect_cow_arrays!(seen_arrays, seen_slots, array_records, slot_records, target)
    end
    return CoWSlotSnapshot(array_records, slot_records)
end

function restore_cow_slots!(snapshot::CoWSlotSnapshot)
    for (slot, refcount) in snapshot.slots
        slot.refcount = refcount
    end
    for (arr, active_slot, halo_dirty) in snapshot.arrays
        arr.active = active_slot
        arr.halo_dirty = halo_dirty
    end
    return nothing
end

restore_cow_slots!(::Any, snapshot::CoWSlotSnapshot) = restore_cow_slots!(snapshot)

#####
##### Paired dual-scalar view (`Float32x2` & `PairedFieldView`)
#####

struct Float32x2 <: Number
    v :: NTuple{2, VecElement{Float32}}
    @inline Float32x2(v::NTuple{2, VecElement{Float32}}) = new(v)
end

@inline Float32x2(a::Float32, b::Float32) = Float32x2((VecElement(a), VecElement(b)))
@inline Float32x2(a::Real, b::Real) = Float32x2(Float32(a), Float32(b))
@inline Float32x2(a::Float32) = Float32x2((VecElement(a), VecElement(a)))
@inline Float32x2(a::Real) = Float32x2(Float32(a))
@inline Float32x2(x::Float32x2) = x

@inline lane1(x::Float32x2) = x.v[1].value
@inline lane2(x::Float32x2) = x.v[2].value

Base.zero(::Type{Float32x2}) = Float32x2(zero(Float32), zero(Float32))
Base.one(::Type{Float32x2}) = Float32x2(one(Float32), one(Float32))
Base.zero(::Float32x2) = zero(Float32x2)
Base.one(::Float32x2) = one(Float32x2)
Base.convert(::Type{Float32x2}, x::Real) = Float32x2(Float32(x))
Base.convert(::Type{Float32x2}, x::Float32x2) = x
Base.promote_rule(::Type{Float32x2}, ::Type{Float32}) = Float32x2
Base.promote_rule(::Type{Float32x2}, ::Type{Float64}) = Float32x2
Base.promote_rule(::Type{Float32x2}, ::Type{Int}) = Float32x2

@inline function Base.:+(a::Float32x2, b::Float32x2)
    return Float32x2(Base.llvmcall(
        "%r = fadd <2 x float> %0, %1\nret <2 x float> %r",
        NTuple{2, VecElement{Float32}},
        Tuple{NTuple{2, VecElement{Float32}}, NTuple{2, VecElement{Float32}}},
        a.v, b.v))
end

@inline function Base.:-(a::Float32x2, b::Float32x2)
    return Float32x2(Base.llvmcall(
        "%r = fsub <2 x float> %0, %1\nret <2 x float> %r",
        NTuple{2, VecElement{Float32}},
        Tuple{NTuple{2, VecElement{Float32}}, NTuple{2, VecElement{Float32}}},
        a.v, b.v))
end

@inline function Base.:-(a::Float32x2)
    return Float32x2(Base.llvmcall(
        "%r = fneg <2 x float> %0\nret <2 x float> %r",
        NTuple{2, VecElement{Float32}},
        Tuple{NTuple{2, VecElement{Float32}}},
        a.v))
end

@inline function Base.:*(a::Float32x2, b::Float32x2)
    return Float32x2(Base.llvmcall(
        "%r = fmul <2 x float> %0, %1\nret <2 x float> %r",
        NTuple{2, VecElement{Float32}},
        Tuple{NTuple{2, VecElement{Float32}}, NTuple{2, VecElement{Float32}}},
        a.v, b.v))
end

@inline function Base.fma(a::Float32x2, b::Float32x2, c::Float32x2)
    return Float32x2(Base.llvmcall(
        ("""
        declare <2 x float> @llvm.fma.v2f32(<2 x float>, <2 x float>, <2 x float>)
        define <2 x float> @entry(<2 x float> %0, <2 x float> %1, <2 x float> %2) alwaysinline {
            %r = call <2 x float> @llvm.fma.v2f32(<2 x float> %0, <2 x float> %1, <2 x float> %2)
            ret <2 x float> %r
        }
        """, "entry"),
        NTuple{2, VecElement{Float32}},
        Tuple{NTuple{2, VecElement{Float32}}, NTuple{2, VecElement{Float32}}, NTuple{2, VecElement{Float32}}},
        a.v, b.v, c.v))
end

@inline function Base.muladd(a::Float32x2, b::Float32x2, c::Float32x2)
    return Float32x2(Base.llvmcall(
        ("""
        declare <2 x float> @llvm.fmuladd.v2f32(<2 x float>, <2 x float>, <2 x float>)
        define <2 x float> @entry(<2 x float> %0, <2 x float> %1, <2 x float> %2) alwaysinline {
            %r = call <2 x float> @llvm.fmuladd.v2f32(<2 x float> %0, <2 x float> %1, <2 x float> %2)
            ret <2 x float> %r
        }
        """, "entry"),
        NTuple{2, VecElement{Float32}},
        Tuple{NTuple{2, VecElement{Float32}}, NTuple{2, VecElement{Float32}}, NTuple{2, VecElement{Float32}}},
        a.v, b.v, c.v))
end

@inline function Base.abs(a::Float32x2)
    return Float32x2(Base.llvmcall(
        ("""
        declare <2 x float> @llvm.fabs.v2f32(<2 x float>)
        define <2 x float> @entry(<2 x float> %0) alwaysinline {
            %r = call <2 x float> @llvm.fabs.v2f32(<2 x float> %0)
            ret <2 x float> %r
        }
        """, "entry"),
        NTuple{2, VecElement{Float32}},
        Tuple{NTuple{2, VecElement{Float32}}},
        a.v))
end

@inline function Base.max(a::Float32x2, b::Float32x2)
    return Float32x2(Base.llvmcall(
        "%c = fcmp ogt <2 x float> %0, %1\n%r = select <2 x i1> %c, <2 x float> %0, <2 x float> %1\nret <2 x float> %r",
        NTuple{2, VecElement{Float32}},
        Tuple{NTuple{2, VecElement{Float32}}, NTuple{2, VecElement{Float32}}},
        a.v, b.v))
end

@inline function Base.min(a::Float32x2, b::Float32x2)
    return Float32x2(Base.llvmcall(
        "%c = fcmp olt <2 x float> %0, %1\n%r = select <2 x i1> %c, <2 x float> %0, <2 x float> %1\nret <2 x float> %r",
        NTuple{2, VecElement{Float32}},
        Tuple{NTuple{2, VecElement{Float32}}, NTuple{2, VecElement{Float32}}},
        a.v, b.v))
end

@inline function Base.ifelse(cond::Bool, a::Float32x2, b::Float32x2)
    return Float32x2(Base.llvmcall(
        "%c = trunc i8 %0 to i1\n%r = select i1 %c, <2 x float> %1, <2 x float> %2\nret <2 x float> %r",
        NTuple{2, VecElement{Float32}},
        Tuple{Bool, NTuple{2, VecElement{Float32}}, NTuple{2, VecElement{Float32}}},
        cond, a.v, b.v))
end

@inline fast_rcp_f32(x::Float32) = one(Float32) / x
@inline fast_rcp_f32(x::Float32x2) = Float32x2(fast_rcp_f32(lane1(x)), fast_rcp_f32(lane2(x)))

@inline function split_mantissa_inv_exponent(x::Float32x2)
    mantissa = Base.llvmcall(
        """
        %xb = bitcast <2 x float> %0 to <2 x i32>
        %mb = and <2 x i32> %xb, <i32 -2139095041, i32 -2139095041>
        %mo = or <2 x i32> %mb, <i32 1065353216, i32 1065353216>
        %mf = bitcast <2 x i32> %mo to <2 x float>
        ret <2 x float> %mf
        """,
        NTuple{2, VecElement{Float32}},
        Tuple{NTuple{2, VecElement{Float32}}}, x.v)
    inv_exp = Base.llvmcall(
        """
        %xb = bitcast <2 x float> %0 to <2 x i32>
        %eb = and <2 x i32> %xb, <i32 2139095040, i32 2139095040>
        %ieb = sub <2 x i32> <i32 2130706432, i32 2130706432>, %eb
        %ief = bitcast <2 x i32> %ieb to <2 x float>
        ret <2 x float> %ief
        """,
        NTuple{2, VecElement{Float32}},
        Tuple{NTuple{2, VecElement{Float32}}}, x.v)
    return Float32x2(mantissa), Float32x2(inv_exp)
end

@inline function batch_rcp3_v2f32(x0::Float32x2, x1::Float32x2, x2::Float32x2)
    m0, ie0 = split_mantissa_inv_exponent(x0)
    m1, ie1 = split_mantissa_inv_exponent(x1)
    m2, ie2 = split_mantissa_inv_exponent(x2)
    m01 = m0 * m1
    m012 = m01 * m2
    inv012 = fast_rcp_f32(m012)
    r2 = (m01 * inv012) * ie2
    inv01 = inv012 * m2
    r1 = (m0 * inv01) * ie1
    r0 = (inv01 * m1) * ie0
    return r0, r1, r2
end

@inline function batch_rcp6_v2f32(x0::Float32x2, x1::Float32x2, x2::Float32x2)
    m0, ie0 = split_mantissa_inv_exponent(x0)
    m1, ie1 = split_mantissa_inv_exponent(x1)
    m2, ie2 = split_mantissa_inv_exponent(x2)
    m01 = m0 * m1
    m012 = m01 * m2
    a = lane1(m012)
    b = lane2(m012)
    inv_ab = fast_rcp_f32(a * b)
    inv012 = Float32x2(b * inv_ab, a * inv_ab)
    r2 = (m01 * inv012) * ie2
    inv01 = inv012 * m2
    r1 = (m0 * inv01) * ie1
    r0 = (inv01 * m1) * ie0
    return r0, r1, r2
end

struct PairedFieldView{N, A1, A2} <: AbstractArray{Float32x2, N}
    a1 :: A1
    a2 :: A2
end

function paired_field_view(a1::AbstractArray{Float32, N}, a2::AbstractArray{Float32, N}) where N
    axes(a1) == axes(a2) || throw(ArgumentError("Paired arrays must share identical axes, got $(axes(a1)) and $(axes(a2))"))
    return PairedFieldView{N, typeof(a1), typeof(a2)}(a1, a2)
end

PairedFieldView(a1::AbstractArray{Float32, N}, a2::AbstractArray{Float32, N}) where N = paired_field_view(a1, a2)

Base.size(v::PairedFieldView) = size(v.a1)
Base.axes(v::PairedFieldView) = axes(v.a1)
Base.IndexStyle(::Type{<:PairedFieldView}) = IndexCartesian()
OffsetArrays.offsets(v::PairedFieldView) = OffsetArrays.offsets(v.a1)

@inline function Base.getindex(v::PairedFieldView{N}, I::Vararg{Int, N}) where N
    @boundscheck checkbounds(v.a1, I...)
    return @inbounds Float32x2(v.a1[I...], v.a2[I...])
end

@inline function Base.setindex!(v::PairedFieldView{N}, x::Float32x2, I::Vararg{Int, N}) where N
    @boundscheck checkbounds(v.a1, I...)
    @inbounds begin
        v.a1[I...] = lane1(x)
        v.a2[I...] = lane2(x)
    end
    return v
end

function Adapt.adapt_structure(to, v::PairedFieldView{N}) where N
    d1 = Adapt.adapt(to, v.a1)
    d2 = Adapt.adapt(to, v.a2)
    return PairedFieldView{N, typeof(d1), typeof(d2)}(d1, d2)
end
