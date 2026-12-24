#####
##### Lowering of host arrays to the canonical device array families
#####
##### The type of a lowered array depends on its strides, not on its size along the last dimension, its offsets,
##### its padding or its slot in a shared allocation, so that kernels are compiled once for all of them.
#####

using CanonicalDeviceArrays: CHECK_BOUNDS, BlockedColumnLayout, CanonicalDenseField, CanonicalEncodedField, CanonicalLazyField,
    ConstBankOp, DirectHalo, InterleavedCodec, ShapedLayout, ShiftedLayout, StridedLayout, VectorCodec,
    canonical_arrays_enabled, column_major, dense_leaf, is_contiguous, layout, offset_leaf, reduce_dims, reduced_dims,
    row_stride, fills_whole_sectors, sector_length, vector_leaf

const DenseLeaf{T, N, L} = CanonicalDenseField{T, N, L, DirectHalo, CUDA.AS.Global}

# Kernels ask coordinates and lookup tables for their shape: arrays with one or two dimensions, or without offsets
@inline canonical_leaf(to, ::UT.StaticStridesOffsetArray{T, N, S, O}, storage; shaped = Val(N < 3 || all(iszero, O))) where {T, N, S, O} =
    strided_leaf(to, storage, Val(S), Val(O), shaped)

# (defined before the generated functions that call it, which see only what exists when they are defined)
offset_axes(S, O) = map((n, o) -> o+1:o+n, S, O)

@inline @generated function strided_leaf(to, storage::AbstractArray{T}, ::Val{S}, ::Val{O}, shaped::Val) where {T, S, O}
    layout, origin = column_major(T, Val(S), Val(O), shaped())
    return :(dense_leaf(to, storage, $layout, DirectHalo(), Val($origin), Val($(prod(S))), Val($(offset_axes(S, O)))))
end

@inline shaped_layout(layout, ::Val{Shaped}, ::Val{S}, ::Val{O}) where {Shaped, S, O} =
    Shaped || CHECK_BOUNDS ? ShapedLayout{typeof(layout), S, O}() : layout

@inline @generated function pitched_layout(::Type{T}, ::Val{S}, ::Val{SX}, ::Val{O}, ::Val{PadHead}) where {T, S, SX, O, PadHead}
    alignment = gcd(128, gcd(SX, PadHead - O[1]) * Base.aligned_sizeof(T))
    return StridedLayout{(1, SX, SX * S[2]), alignment}()
end

@inline @generated function pitched_leaf(to, storage::AbstractVector{T}, ::Val{S}, ::Val{SX}, ::Val{O}, ::Val{PadHead}, shaped::Val) where {T, S, SX, O, PadHead}
    layout = shaped_layout(pitched_layout(T, Val(S), Val(SX), Val(O), Val(PadHead)), shaped(), Val(S), Val(O))
    origin = 1 + aligned_origin_111_elem(Val(S), Val(SX), Val(O), Val(PadHead))
    count = PadHead + SX * S[2] * S[3]
    return :(dense_leaf(to, storage, $layout, DirectHalo(), Val($origin), Val($count), Val($(offset_axes(S, O)))))
end

@inline canonical_leaf(to, a::AlignedPitchedOffsetArray{T, S, SX, O, PadHead}; shaped = Val(false)) where {T, S, SX, O, PadHead} =
    pitched_leaf(to, a.storage, Val(S), Val(SX), Val(O), Val(PadHead), shaped)

@inline canonical_leaf(to, p::AlignedPitchedParent3D{T, S, SX, O, PadHead}) where {T, S, SX, O, PadHead} =
    pitched_leaf(to, p.storage, Val(S), Val(SX), Val((0, 0, 0)), Val(PadHead), Val(true))

# `Slot` is one of `K` arrays that are interleaved block by block
@inline @generated function blocked_layout(::Val{W}, ::Val{K}, ::Val{TZ}, ::Val{NBX}, ::Val{OX}) where {W, K, TZ, NBX, OX}
    layout = BlockedColumnLayout{W, (1, W * K * TZ, W * K * TZ * NBX, W * K)}()
    lane = mod(OX + 1, W) # of the elements with logical index `i = 1`
    return lane == 0 ? layout : ShiftedLayout{typeof(layout), (lane, 0, 0)}()
end

@inline @generated function blocked_leaf(to, storage, ::Val{W}, ::Val{K}, ::Val{Slot}, ::Val{TZ}, ::Val{NBX}, ::Val{OX}, ::Val{OY}, ::Val{OZ},
                                         ::Val{S}, ::Val{O}, shaped::Val) where {W, K, Slot, TZ, NBX, OX, OY, OZ, S, O}
    layout = shaped_layout(blocked_layout(Val(W), Val(K), Val(TZ), Val(NBX), Val(OX)), shaped(), Val(S), Val(O))
    origin = aosoa32z_base_index(Val(K), Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), 1 - mod(OX + 1, W), 1, 1) + (Slot - 1) * W
    count = K * W * TZ * NBX * S[2]
    return :(dense_leaf(to, storage, $layout, DirectHalo(), Val($origin), Val($count), Val($(offset_axes(S, O)))))
end

@inline canonical_leaf(to, a::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O} =
    blocked_leaf(to, a.storage, Val(W), Val(1), Val(1), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), Val(S), Val(O), Val(false))

@inline canonical_leaf(to, p::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP}) where {T, W, S, TZ, NBX, OXP, OYP, OZP} =
    blocked_leaf(to, p.storage, Val(W), Val(1), Val(1), Val(TZ), Val(NBX), Val(OXP), Val(OYP), Val(OZP), Val(S), Val((0, 0, 0)), Val(true))

@inline canonical_leaf(to, a::AoSoA32zSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O} =
    blocked_leaf(to, a.storage, Val(W), Val(K), Val(Slot), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), Val(S), Val(O), Val(false))

@inline canonical_leaf(to, a::AoSoA32zTupleArray{T, K, W}) where {T, K, W} =
    CanonicalEncodedField(NTuple{K, T}, 3, canonical_leaf(to, UT.field_view(a, Val(1))), InterleavedCodec{K, W}())

@inline function canonical_leaf(to, a::AoS2ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O}
    leaf = blocked_leaf(to, a.storage, Val(W), Val(1), Val(1), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), Val(S), Val(O), Val(false))
    return CanonicalEncodedField(NTuple{2, T}, 3, vector_leaf(leaf), VectorCodec())
end

@inline UT.field_view(a::CanonicalEncodedField{NTuple{K, T}, 3, <:Any, InterleavedCodec{K, W}}, ::Val{Slot}) where {T, K, W, Slot} =
    offset_leaf(a.storage, (Slot - 1) * W)

# Offsets on top of the parent of a pitched or blocked array
const PitchedOrBlockedParent{T, S} = Union{AlignedPitchedParent3D{T, S}, ColumnBlockedParent3D{T, <:Any, S}}

@inline canonical_leaf(to, ::UT.StaticStridesOffsetArray{T, 3, S, O}, p::AlignedPitchedParent3D{T, S, SX, <:Any, PadHead}; shaped = Val(false)) where {T, S, SX, O, PadHead} =
    pitched_leaf(to, p.storage, Val(S), Val(SX), Val(O), Val(PadHead), shaped)

@inline canonical_leaf(to, ::UT.StaticStridesOffsetArray{T, 3, S, O}, p::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP}; shaped = Val(false)) where {T, W, S, TZ, NBX, OXP, OYP, OZP, O} =
    blocked_leaf(to, p.storage, Val(W), Val(1), Val(1), Val(TZ), Val(NBX), Val(OXP - O[1]), Val(OYP - O[2]), Val(OZP - O[3]), Val(S), Val(O), shaped)

#####
##### Padding of rows
#####

# How many elements after the start of a sector a row begins, or a multiple of sectors more, and how many elements on either
# side of the row belong to no other row
@inline row_padding(parent) = (0, 0)

@inline row_padding(::AlignedPitchedParent3D{T, S, SX, O, PadHead}) where {T, S, SX, O, PadHead} = (PadHead, min(PadHead, (SX - S[1]) ÷ 2))

@inline row_padding(::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP}) where {T, W, S, TZ, NBX, OXP} =
    (OXP + 1, min(OXP + 1, W * NBX - S[1] - OXP - 1))

@inline function BC.periodic_fill_width(::CUDAGPU, data::AbstractOffsetArray{T, 3}, N, H) where T
    fills_whole_sectors() && canonical_arrays_enabled() || return H
    storage = UT.active_data(parent(data))
    before, padding = row_padding(storage)
    whole(unit) = cld(H, unit) * unit
    fits(unit) = (before + H) % unit == 0 && N % unit == 0 && whole(unit) <= min(N, H + padding)
    block = width_of_blocks(storage)
    block > 1 && fits(block) && return whole(block)
    sector = sector_length(T)
    return fits(sector) ? whole(sector) : H
end

# The halos of an array in blocks lie in blocks of their own. A fill that stores all of such a block needs no line that is in memory
# already, and in memory that the GPU compresses a line that is stored in parts is slow. Listing `F155c` in the environment
# variable `AEOLUS_INFRA_DISABLE` when Julia starts leaves it at sectors.
@inline width_of_blocks(parent) = 1
@inline width_of_blocks(::ColumnBlockedParent3D{T, W}) where {T, W} = UT.switched_off("F155c") ? 1 : W

#####
##### Constant memory
#####

canonical_leaf(::ConstZMetricTable{T, NMetrics, TZ, OZ, Sym}) where {T, NMetrics, TZ, OZ, Sym} =
    CanonicalLazyField(T, 2, ConstBankOp{Sym, NMetrics * TZ, (TZ, 1)}(OZ + 1), ())

canonical_leaf(::ConstZMetricVector{T, NMetrics, Slot, TZ, OZ, Sym}) where {T, NMetrics, Slot, TZ, OZ, Sym} =
    CanonicalLazyField(T, 1, ConstBankOp{Sym, NMetrics * TZ, (1,)}((Slot - 1) * TZ + OZ + 1), ())

@inline metric_view(t::CanonicalLazyField{T, 2, <:ConstBankOp{Sym, Length, Strides}}, ::Val{Slot}) where {T, Sym, Length, Strides, Slot} =
    CanonicalLazyField(T, 1, ConstBankOp{Sym, Length, (1,)}(t.op.slot_offset + (Slot - 1) * Strides[1]), ())

#####
##### Reduced fields
#####

# A reduced field is lowered to an array that is constant along the reduced dimensions
function Adapt.adapt_structure(to::CUDA.KernelAdaptor, field::FD.ReducedField)
    data = Adapt.adapt(to, field.data)
    LX, LY, LZ = FD.location(field)
    data isa ConvertedLeaf && return reduce_dims(data, Val((LX === Nothing, LY === Nothing, LZ === Nothing)))
    return FD.Field{LX, LY, LZ}(nothing, data, nothing, nothing, nothing, nothing, nothing)
end

# What a host array is converted to, before the launch
const ConvertedLeaf{T, N} = CUDA.CUDACore.HostAliasedArg{T, N, <:DenseLeaf{T, N}}

const ConstDenseLeaf{T, N} = CUDA.ConstDeviceArray{T, N, CUDA.AS.Global, <:DenseLeaf{T, N}}

@inline BC.getbc(condition::ConstDenseLeaf{<:Any, 3}, i::Integer, j::Integer, grid::GD.AbstractGrid, args...) =
    @inbounds condition[BC.reduced_boundary_index(reduced_dims(condition.a), i, j, grid)...]

@inline BC.xz_reduced_getbc(condition::ConstDenseLeaf{<:Any, 3}, j, grid, args...) = @inbounds condition[1, j, 1]

AC.architecture(::ConvertedLeaf) = CUDAGPU()

#####
##### Filling the halos of data that is already converted
#####

BC.fill_halo_regions!(::ConvertedLeaf, ::Nothing, args...; kwargs...) = nothing
BC.fill_bottom_and_top_halo!(::ConvertedLeaf, ::Nothing, args...; kwargs...) = nothing

function BC.fill_halo_regions!(c::ConvertedLeaf, bcs, indices, loc, grid, args...; kwargs...)
    BC.fill_halo_events!(c, values(bcs.kernels), values(bcs.ordered_bcs), loc, grid, args...; kwargs...)
    return nothing
end

function BC.fill_bottom_and_top_halo!(c::ConvertedLeaf, bcs, indices, loc, grid, args...; kwargs...)
    BC.fill_halo_event!(c, bcs.kernels.bottom_and_top, bcs.ordered_bcs.bottom_and_top, loc, grid, args...; kwargs...)
    return nothing
end

#####
##### Kernels that need the shape of an array
#####

"An array that is converted together with its shape, for kernels that check whether an index is in bounds."
struct WithShape{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    array :: A
end

Base.size(a::WithShape) = size(a.array)
Adapt.adapt_structure(to::CUDA.KernelAdaptor, a::WithShape) = shaped_leaf(to, a.array)

shaped_leaf(to, a::UT.StaticStridesOffsetArray) = canonical_leaf(to, a, UT.active_data(parent(a)); shaped = Val(true))
shaped_leaf(to, a::AlignedPitchedOffsetArray) = canonical_leaf(to, a; shaped = Val(true))

with_shape(field) = field
with_shape(field::FD.Field) = canonical_arrays_enabled() ? WithShape(field.data) : field

const ShapedLeaf{T, N} = DenseLeaf{T, N, <:ShapedLayout{<:StridedLayout}}

# Lookup tables are read with linear indices that start at one, whatever the axes of the array are
@inline UT.table_base(table::CUDA.ConstDeviceArray{T, N, CUDA.AS.Global, <:ShapedLeaf{T, N}}, base) where {T, N} = (parent(table), base)

@inline function UT.table_base(table::ShapedLeaf{T, N}, base) where {T, N}
    elements = parent(table)
    is_contiguous(layout(elements)) || return (elements, base)
    return UT.table_base(CuDeviceArray{T, N, CUDA.AS.Global}(pointer(elements), size(elements)), base)
end
