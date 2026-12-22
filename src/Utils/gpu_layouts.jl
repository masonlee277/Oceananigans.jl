#####
##### GPU-aligned 3D offset array layouts and 3D parent views
#####

using KernelAbstractions: KernelAbstractions
using KernelInterface: KernelInterface
using OffsetArrays: OffsetArrays, AbstractOffsetArray, IdOffsetRange

const HAS_KA_COARSENED_IDX = isdefined(KernelAbstractions, :CoarsenedIndex)

# Global memory is address space 1 on both NVPTX and AMDGPU
const GLOBAL_ADDRESS_SPACE = 1

@inline @generated function assume_align_global(ptr::Core.LLVMPtr{T, GLOBAL_ADDRESS_SPACE}, ::Val{Align}) where {T, Align}
    ir = @static if Base.libllvm_version >= v"16"
        """
        declare void @llvm.assume(i1)
        define ptr addrspace(1) @entry(ptr addrspace(1) %p) #0 {
            call void @llvm.assume(i1 true) [ "align"(ptr addrspace(1) %p, i64 $Align) ]
            ret ptr addrspace(1) %p
        }
        attributes #0 = { alwaysinline }
        """
    else
        """
        declare void @llvm.assume(i1)
        define i8 addrspace(1)* @entry(i8 addrspace(1)* %p) #0 {
            call void @llvm.assume(i1 true) [ "align"(i8 addrspace(1)* %p, i64 $Align) ]
            ret i8 addrspace(1)* %p
        }
        attributes #0 = { alwaysinline }
        """
    end
    return quote
        Base.@_inline_meta
        Base.llvmcall(($ir, "entry"), Core.LLVMPtr{$T, GLOBAL_ADDRESS_SPACE}, Tuple{Core.LLVMPtr{$T, GLOBAL_ADDRESS_SPACE}}, ptr)
    end
end

@generated function coarsened_byte_alignment(::Type{T}, ::Val{SX}, ::Val{Ox}, ::Val{PadHead}, ::Val{C}) where {T, SX, Ox, PadHead, C}
    es = Base.aligned_sizeof(T)
    pitch_align = gcd(128, gcd(SX * es, abs(PadHead - Ox) * es))
    return :(Val($(gcd(pitch_align, C * es))))
end

#####
##### 1. AlignedPitchedOffsetArray (128B X-pitch + (0,0,0) pre-offset device view + 3D parent)
#####

struct AlignedPitchedOffsetArray{T, S, SX, O, PadHead, A <: AbstractVector{T}} <: AbstractOffsetArray{T, 3}
    storage :: A
end

struct AlignedPitchedParent3D{T, S, SX, O, PadHead, A <: AbstractVector{T}} <: AbstractArray{T, 3}
    storage :: A
end

struct AlignedPitchedDeviceArray{T, S, SX, O, PadHead, AS} <: AbstractOffsetArray{T, 3}
    ptr :: Core.LLVMPtr{T, AS}
end

struct AlignedPitchedParent3DDev{T, S, SX, O, PadHead, AS} <: AbstractArray{T, 3}
    ptr :: Core.LLVMPtr{T, AS}
end

function aligned_pitch_params(::Type{T}, dims::NTuple{3, Int}, offs::NTuple{3, Int};
                              align_bytes::Int = 128) where T
    es = Base.aligned_sizeof(T)
    align_elems = max(1, align_bytes ÷ es)
    Tx, Ty, Tz = dims
    SX = cld(Tx, align_elems) * align_elems
    # Guarantee (PadHead - O[1]) % align_elems == 0 so logical (1, 1, 1) lands on align_bytes
    PadHead = mod(offs[1], align_elems)
    total_len = PadHead + SX * Ty * Tz
    return (; S = dims, SX, O = offs, PadHead, total_len, align_elems)
end

@inline aligned_origin_000_elem(::Val{S}, ::Val{SX}, ::Val{O}, ::Val{PadHead}) where {S, SX, O, PadHead} =
    (PadHead - O[1] - 1) + SX * ((-O[2] - 1) + S[2] * (-O[3] - 1))

@inline aligned_origin_111_elem(::Val{S}, ::Val{SX}, ::Val{O}, ::Val{PadHead}) where {S, SX, O, PadHead} =
    (PadHead - O[1]) + SX * (-O[2] + S[2] * (-O[3]))

@inline aligned_parent_index(::Val{S}, ::Val{SX}, ::Val{PadHead}, ip::Integer, jp::Integer, kp::Integer) where {S, SX, PadHead} =
    PadHead + Int(ip) + SX * ((Int(jp) - 1) + S[2] * (Int(kp) - 1))

@inline aligned_storage_index(::AlignedPitchedOffsetArray{T, S, SX, O, PadHead}, i::Integer, j::Integer, k::Integer) where {T, S, SX, O, PadHead} =
    PadHead + (Int(i) - O[1]) + SX * ((Int(j) - O[2] - 1) + S[2] * (Int(k) - O[3] - 1))

function AlignedPitchedOffsetArray(storage::A, dims::NTuple{3, Int}, offs::NTuple{3, Int};
                                   align_bytes::Int = 128) where {T, A <: AbstractVector{T}}
    p = aligned_pitch_params(T, dims, offs; align_bytes)
    length(storage) >= p.total_len ||
        throw(ArgumentError("Storage length $(length(storage)) is smaller than required $(p.total_len)"))
    return AlignedPitchedOffsetArray{T, p.S, p.SX, p.O, p.PadHead, A}(storage)
end

function AlignedPitchedOffsetArray(::Type{A}, ::Type{T}, dims::NTuple{3, Int}, offs::NTuple{3, Int};
                                   align_bytes::Int = 128, fillval = zero(T)) where {A, T}
    p = aligned_pitch_params(T, dims, offs; align_bytes)
    buf = A(undef, p.total_len)
    fill!(buf, convert(T, fillval))
    return AlignedPitchedOffsetArray{T, p.S, p.SX, p.O, p.PadHead, typeof(buf)}(buf)
end

Base.parent(a::AlignedPitchedOffsetArray{T, S, SX, O, PadHead, A}) where {T, S, SX, O, PadHead, A} =
    AlignedPitchedParent3D{T, S, SX, O, PadHead, A}(a.storage)
Base.parent(p::AlignedPitchedParent3D) = p.storage
OffsetArrays.offsets(::AlignedPitchedOffsetArray{T, S, SX, O}) where {T, S, SX, O} = O
OffsetArrays.parenttype(::Type{<:AlignedPitchedOffsetArray{T, S, SX, O, PadHead, A}}) where {T, S, SX, O, PadHead, A} =
    AlignedPitchedParent3D{T, S, SX, O, PadHead, A}
Base.size(::AlignedPitchedOffsetArray{T, S}) where {T, S} = S
Base.length(::AlignedPitchedOffsetArray{T, S}) where {T, S} = prod(S)
Base.axes(::AlignedPitchedOffsetArray{T, S, SX, O}) where {T, S, SX, O} =
    (IdOffsetRange(Base.OneTo(S[1]), O[1]), IdOffsetRange(Base.OneTo(S[2]), O[2]), IdOffsetRange(Base.OneTo(S[3]), O[3]))
Base.IndexStyle(::Type{<:AlignedPitchedOffsetArray}) = IndexCartesian()
KernelInterface.get_backend(a::AlignedPitchedOffsetArray) = KernelInterface.get_backend(a.storage)
Architectures.architecture(a::AlignedPitchedOffsetArray) = Architectures.architecture(a.storage)

@inline function Base.getindex(a::AlignedPitchedOffsetArray, i::Int, j::Int, k::Int)
    @boundscheck checkbounds(a, i, j, k)
    return @inbounds a.storage[aligned_storage_index(a, i, j, k)]
end

@inline function Base.setindex!(a::AlignedPitchedOffsetArray, v, i::Int, j::Int, k::Int)
    @boundscheck checkbounds(a, i, j, k)
    @inbounds a.storage[aligned_storage_index(a, i, j, k)] = v
    return a
end

Base.fill!(a::AlignedPitchedOffsetArray, v) = (fill!(a.storage, v); a)

function Base.copy(a::AlignedPitchedOffsetArray{T, S, SX, O, PadHead}) where {T, S, SX, O, PadHead}
    buf = copy(a.storage)
    return AlignedPitchedOffsetArray{T, S, SX, O, PadHead, typeof(buf)}(buf)
end

function Base.zero(a::AlignedPitchedOffsetArray{T, S, SX, O, PadHead}) where {T, S, SX, O, PadHead}
    buf = zero(a.storage)
    return AlignedPitchedOffsetArray{T, S, SX, O, PadHead, typeof(buf)}(buf)
end

function Base.copyto!(dst::AlignedPitchedOffsetArray{T, S, SX, O, PadHead},
                      src::AlignedPitchedOffsetArray{T, S, SX, O, PadHead}) where {T, S, SX, O, PadHead}
    copyto!(dst.storage, src.storage)
    return dst
end

Architectures.on_architecture(::Architectures.CPU, a::AlignedPitchedOffsetArray{T, S, SX, O}) where {T, S, SX, O} =
    StaticStridesOffsetArray(Array(parent(a)), O...)

# 3D 1-based parent view for AlignedPitchedOffsetArray
Base.size(::AlignedPitchedParent3D{T, S}) where {T, S} = S
Base.length(::AlignedPitchedParent3D{T, S}) where {T, S} = prod(S)
Base.IndexStyle(::Type{<:AlignedPitchedParent3D}) = IndexCartesian()
Base.BroadcastStyle(::Type{AlignedPitchedParent3D{T, S, SX, O, PadHead, A}}) where {T, S, SX, O, PadHead, A} =
    typeof(Base.Broadcast.BroadcastStyle(A))(Val(3))
KernelInterface.get_backend(p::AlignedPitchedParent3D) = KernelInterface.get_backend(p.storage)
Architectures.architecture(p::AlignedPitchedParent3D) = Architectures.architecture(p.storage)

@inline function Base.getindex(p::AlignedPitchedParent3D{T, S, SX, O, PadHead}, ip::Int, jp::Int, kp::Int) where {T, S, SX, O, PadHead}
    @boundscheck checkbounds(p, ip, jp, kp)
    return @inbounds p.storage[aligned_parent_index(Val(S), Val(SX), Val(PadHead), ip, jp, kp)]
end

@inline function Base.setindex!(p::AlignedPitchedParent3D{T, S, SX, O, PadHead}, v, ip::Int, jp::Int, kp::Int) where {T, S, SX, O, PadHead}
    @boundscheck checkbounds(p, ip, jp, kp)
    @inbounds p.storage[aligned_parent_index(Val(S), Val(SX), Val(PadHead), ip, jp, kp)] = v
    return p
end

function Base.similar(p::AlignedPitchedParent3D{T, S, SX, O, PadHead}, ::Type{E}, dims::Dims{3}) where {T, S, SX, O, PadHead, E}
    if E === T && dims == S
        buf = similar(p.storage)
        return AlignedPitchedParent3D{T, S, SX, O, PadHead, typeof(buf)}(buf)
    end
    return similar(p.storage, E, dims)
end

Base.similar(p::AlignedPitchedParent3D, ::Type{E}, dims::Dims) where E = similar(p.storage, E, dims)

function Base.copy(p::AlignedPitchedParent3D{T, S, SX, O, PadHead}) where {T, S, SX, O, PadHead}
    buf = copy(p.storage)
    return AlignedPitchedParent3D{T, S, SX, O, PadHead, typeof(buf)}(buf)
end

function Base.zero(p::AlignedPitchedParent3D{T, S, SX, O, PadHead}) where {T, S, SX, O, PadHead}
    buf = zero(p.storage)
    return AlignedPitchedParent3D{T, S, SX, O, PadHead, typeof(buf)}(buf)
end

Base.fill!(p::AlignedPitchedParent3D, v) = (fill!(p.storage, v); p)

function Base.copyto!(dst::AlignedPitchedParent3D{T, S, SX, O, PadHead},
                      src::AlignedPitchedParent3D{T, S, SX, O, PadHead}) where {T, S, SX, O, PadHead}
    copyto!(dst.storage, src.storage)
    return dst
end

function Base.Array(p::AlignedPitchedParent3D{T, S, SX, O, PadHead}) where {T, S, SX, O, PadHead}
    host_buf = Array(p.storage)
    Tx, Ty, Tz = S
    out = Array{T, 3}(undef, Tx, Ty, Tz)
    @inbounds for k in 1:Tz, j in 1:Ty
        src_base = PadHead + SX * ((j - 1) + Ty * (k - 1))
        for i in 1:Tx
            out[i, j, k] = host_buf[src_base + i]
        end
    end
    return out
end

Architectures.on_architecture(::Architectures.CPU, p::AlignedPitchedParent3D) = Array(p)

# 8-byte GPU device views for AlignedPitchedOffsetArray & AlignedPitchedParent3D
Base.size(::AlignedPitchedParent3DDev{T, S}) where {T, S} = S
Base.length(::AlignedPitchedParent3DDev{T, S}) where {T, S} = prod(S)
Base.IndexStyle(::Type{<:AlignedPitchedParent3DDev}) = IndexCartesian()
Base.pointer(a::AlignedPitchedParent3DDev) = a.ptr

@inline function Base.getindex(a::AlignedPitchedParent3DDev{T, S, SX, O, PadHead}, ip::Int, jp::Int, kp::Int) where {T, S, SX, O, PadHead}
    lin = aligned_parent_index(Val(S), Val(SX), Val(PadHead), ip, jp, kp)
    return Base.unsafe_load(a.ptr, lin, datatype_alignment(T))
end

@inline Base.getindex(a::AlignedPitchedParent3DDev, ip::Integer, jp::Integer, kp::Integer) = a[Int(ip), Int(jp), Int(kp)]

@inline function Base.setindex!(a::AlignedPitchedParent3DDev{T, S, SX, O, PadHead}, v, ip::Int, jp::Int, kp::Int) where {T, S, SX, O, PadHead}
    lin = aligned_parent_index(Val(S), Val(SX), Val(PadHead), ip, jp, kp)
    Base.unsafe_store!(a.ptr, convert(T, v)::T, lin, datatype_alignment(T))
    return a
end

@inline Base.setindex!(a::AlignedPitchedParent3DDev, v, ip::Integer, jp::Integer, kp::Integer) = (a[Int(ip), Int(jp), Int(kp)] = v; a)

Base.size(::AlignedPitchedDeviceArray{T, S}) where {T, S} = S
Base.length(::AlignedPitchedDeviceArray{T, S}) where {T, S} = prod(S)
OffsetArrays.offsets(::AlignedPitchedDeviceArray{T, S, SX, O}) where {T, S, SX, O} = O
Base.axes(::AlignedPitchedDeviceArray{T, S, SX, O}) where {T, S, SX, O} =
    (IdOffsetRange(Base.OneTo(S[1]), O[1]), IdOffsetRange(Base.OneTo(S[2]), O[2]), IdOffsetRange(Base.OneTo(S[3]), O[3]))
Base.IndexStyle(::Type{<:AlignedPitchedDeviceArray}) = IndexCartesian()
Base.pointer(a::AlignedPitchedDeviceArray) = a.ptr

@inline function Base.parent(a::AlignedPitchedDeviceArray{T, S, SX, O, PadHead, AS}) where {T, S, SX, O, PadHead, AS}
    base_ptr = a.ptr - aligned_origin_000_elem(Val(S), Val(SX), Val(O), Val(PadHead)) * aligned_sizeof(T)
    return AlignedPitchedParent3DDev{T, S, SX, O, PadHead, AS}(base_ptr)
end

@inline function Base.getindex(a::AlignedPitchedDeviceArray{T, S, SX, O, PadHead}, i::Int, j::Int, k::Int) where {T, S, SX, O, PadHead}
    # a.ptr is pre-offset to logical (0, 0, 0), avoiding constant displacement subtraction
    off = i + SX * (j + S[2] * k)
    return Base.unsafe_load(a.ptr, off + 1, datatype_alignment(T))
end

@inline Base.getindex(a::AlignedPitchedDeviceArray, i::Integer, j::Integer, k::Integer) = a[Int(i), Int(j), Int(k)]

@inline function Base.setindex!(a::AlignedPitchedDeviceArray{T, S, SX, O, PadHead}, v, i::Int, j::Int, k::Int) where {T, S, SX, O, PadHead}
    off = i + SX * (j + S[2] * k)
    Base.unsafe_store!(a.ptr, convert(T, v)::T, off + 1, datatype_alignment(T))
    return a
end

@inline Base.setindex!(a::AlignedPitchedDeviceArray, v, i::Integer, j::Integer, k::Integer) = (a[Int(i), Int(j), Int(k)] = v; a)

@static if HAS_KA_COARSENED_IDX
    @inline function Base.getindex(a::AlignedPitchedDeviceArray{T, S, SX, O, PadHead, GLOBAL_ADDRESS_SPACE},
                                   i::KernelAbstractions.CoarsenedIndex{C}, j::Integer, k::Integer) where {T, S, SX, O, PadHead, C}
        align = coarsened_byte_alignment(T, Val(SX), Val(O[1]), Val(PadHead), Val(C))
        base_elems = i.base + SX * (Int(j) + S[2] * Int(k))
        bp = assume_align_global(a.ptr + base_elems * aligned_sizeof(T), align)
        return Base.unsafe_load(bp, i.delta + 1, datatype_alignment(T))
    end

    @inline function Base.setindex!(a::AlignedPitchedDeviceArray{T, S, SX, O, PadHead, GLOBAL_ADDRESS_SPACE},
                                    v, i::KernelAbstractions.CoarsenedIndex{C}, j::Integer, k::Integer) where {T, S, SX, O, PadHead, C}
        align = coarsened_byte_alignment(T, Val(SX), Val(O[1]), Val(PadHead), Val(C))
        base_elems = i.base + SX * (Int(j) + S[2] * Int(k))
        bp = assume_align_global(a.ptr + base_elems * aligned_sizeof(T), align)
        Base.unsafe_store!(bp, convert(T, v)::T, i.delta + 1, datatype_alignment(T))
        return a
    end
end

function Adapt.adapt_structure(to, a::AlignedPitchedOffsetArray{T, S, SX, O, PadHead}) where {T, S, SX, O, PadHead}
    buf = Adapt.adapt(to, a.storage)
    return AlignedPitchedOffsetArray{eltype(buf), S, SX, O, PadHead, typeof(buf)}(buf)
end

function Adapt.adapt_structure(to, p::AlignedPitchedParent3D{T, S, SX, O, PadHead}) where {T, S, SX, O, PadHead}
    buf = Adapt.adapt(to, p.storage)
    return AlignedPitchedParent3D{eltype(buf), S, SX, O, PadHead, typeof(buf)}(buf)
end

#####
##### 2. ColumnBlockedOffsetArray (ColBlk32z: physical (W=32, Tz, NBX, Ty) + 3D parent)
#####

struct ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O, A <: AbstractVector{T}} <: AbstractOffsetArray{T, 3}
    storage :: A
end

struct ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP, A <: AbstractVector{T}} <: AbstractArray{T, 3}
    storage :: A
end

struct ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O, AS} <: AbstractOffsetArray{T, 3}
    ptr :: Core.LLVMPtr{T, AS}
end

struct ColumnBlockedParent3DDev{T, W, S, TZ, NBX, OXP, OYP, OZP, AS} <: AbstractArray{T, 3}
    ptr :: Core.LLVMPtr{T, AS}
end

function column_blocked_params(dims::NTuple{3, Int}, offs::NTuple{3, Int}; W::Int = 32)
    ispow2(W) || throw(ArgumentError("Warp tile width W must be a power of 2, got $W"))
    Tx, Ty, Tz = dims
    i_min = 1 + offs[1]
    i_max = Tx + offs[1]
    # Shift OX so logical i = 1 starts at lane 0 of a W-wide warp tile
    OX = cld(max(0, 1 - i_min), W) * W - 1
    OY = -offs[2] - 1
    OZ = -offs[3] - 1
    NBX = cld(i_max + OX + 1, W)
    total_len = W * Tz * NBX * Ty
    return (; W, S = dims, TZ = Tz, NBX, OX, OY, OZ, O = offs, total_len)
end

function ColumnBlockedOffsetArray(storage::A, dims::NTuple{3, Int}, offs::NTuple{3, Int};
                                  W::Int = 32) where {T, A <: AbstractVector{T}}
    p = column_blocked_params(dims, offs; W)
    length(storage) >= p.total_len ||
        throw(ArgumentError("Storage length $(length(storage)) is smaller than required $(p.total_len)"))
    return ColumnBlockedOffsetArray{T, p.W, p.S, p.TZ, p.NBX, p.OX, p.OY, p.OZ, p.O, A}(storage)
end

function ColumnBlockedOffsetArray(::Type{A}, ::Type{T}, dims::NTuple{3, Int}, offs::NTuple{3, Int};
                                  W::Int = 32, fillval = zero(T)) where {A, T}
    p = column_blocked_params(dims, offs; W)
    buf = A(undef, p.total_len)
    fill!(buf, convert(T, fillval))
    return ColumnBlockedOffsetArray{T, p.W, p.S, p.TZ, p.NBX, p.OX, p.OY, p.OZ, p.O, typeof(buf)}(buf)
end

@inline function colblock_linear_index(::Val{W}, ::Val{TZ}, ::Val{NBX}, ::Val{OX}, ::Val{OY}, ::Val{OZ},
                                       i::Integer, j::Integer, k::Integer) where {W, TZ, NBX, OX, OY, OZ}
    sh = trailing_zeros(W)
    ip = Int(i) + OX
    lane = ip & (W - 1)
    bx = ip >> sh
    return 1 + lane + (((Int(k) + OZ) + TZ * (bx + NBX * (Int(j) + OY))) << sh)
end

Base.parent(a::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O, A}) where {T, W, S, TZ, NBX, OX, OY, OZ, O, A} =
    ColumnBlockedParent3D{T, W, S, TZ, NBX, OX + O[1], OY + O[2], OZ + O[3], A}(a.storage)
Base.parent(p::ColumnBlockedParent3D) = p.storage
OffsetArrays.offsets(::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O} = O
OffsetArrays.parenttype(::Type{<:ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O, A}}) where {T, W, S, TZ, NBX, OX, OY, OZ, O, A} =
    ColumnBlockedParent3D{T, W, S, TZ, NBX, OX + O[1], OY + O[2], OZ + O[3], A}
Base.size(::ColumnBlockedOffsetArray{T, W, S}) where {T, W, S} = S
Base.length(::ColumnBlockedOffsetArray{T, W, S}) where {T, W, S} = prod(S)
Base.axes(::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O} =
    (IdOffsetRange(Base.OneTo(S[1]), O[1]), IdOffsetRange(Base.OneTo(S[2]), O[2]), IdOffsetRange(Base.OneTo(S[3]), O[3]))
Base.IndexStyle(::Type{<:ColumnBlockedOffsetArray}) = IndexCartesian()
KernelInterface.get_backend(a::ColumnBlockedOffsetArray) = KernelInterface.get_backend(a.storage)
Architectures.architecture(a::ColumnBlockedOffsetArray) = Architectures.architecture(a.storage)

@inline function Base.getindex(a::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ}, i::Int, j::Int, k::Int) where {T, W, S, TZ, NBX, OX, OY, OZ}
    @boundscheck checkbounds(a, i, j, k)
    return @inbounds a.storage[colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)]
end

@inline function Base.setindex!(a::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ}, v, i::Int, j::Int, k::Int) where {T, W, S, TZ, NBX, OX, OY, OZ}
    @boundscheck checkbounds(a, i, j, k)
    @inbounds a.storage[colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)] = v
    return a
end

Base.fill!(a::ColumnBlockedOffsetArray, v) = (fill!(a.storage, v); a)

function Base.copy(a::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O}
    buf = copy(a.storage)
    return ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O, typeof(buf)}(buf)
end

function Base.zero(a::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O}
    buf = zero(a.storage)
    return ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O, typeof(buf)}(buf)
end

function Base.copyto!(dst::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O},
                      src::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O}
    copyto!(dst.storage, src.storage)
    return dst
end

Architectures.on_architecture(::Architectures.CPU, a::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O} =
    StaticStridesOffsetArray(Array(parent(a)), O...)

# 3D 1-based parent view for ColumnBlockedOffsetArray
Base.size(::ColumnBlockedParent3D{T, W, S}) where {T, W, S} = S
Base.length(::ColumnBlockedParent3D{T, W, S}) where {T, W, S} = prod(S)
Base.IndexStyle(::Type{<:ColumnBlockedParent3D}) = IndexCartesian()
Base.BroadcastStyle(::Type{ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP, A}}) where {T, W, S, TZ, NBX, OXP, OYP, OZP, A} =
    typeof(Base.Broadcast.BroadcastStyle(A))(Val(3))
KernelInterface.get_backend(p::ColumnBlockedParent3D) = KernelInterface.get_backend(p.storage)
Architectures.architecture(p::ColumnBlockedParent3D) = Architectures.architecture(p.storage)

@inline function Base.getindex(p::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP}, ip::Int, jp::Int, kp::Int) where {T, W, S, TZ, NBX, OXP, OYP, OZP}
    @boundscheck checkbounds(p, ip, jp, kp)
    return @inbounds p.storage[colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OXP), Val(OYP), Val(OZP), ip, jp, kp)]
end

@inline function Base.setindex!(p::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP}, v, ip::Int, jp::Int, kp::Int) where {T, W, S, TZ, NBX, OXP, OYP, OZP}
    @boundscheck checkbounds(p, ip, jp, kp)
    @inbounds p.storage[colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OXP), Val(OYP), Val(OZP), ip, jp, kp)] = v
    return p
end

function Base.similar(p::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP}, ::Type{E}, dims::Dims{3}) where {T, W, S, TZ, NBX, OXP, OYP, OZP, E}
    if E === T && dims == S
        buf = similar(p.storage)
        return ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP, typeof(buf)}(buf)
    end
    return similar(p.storage, E, dims)
end

Base.similar(p::ColumnBlockedParent3D, ::Type{E}, dims::Dims) where E = similar(p.storage, E, dims)

function Base.copy(p::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP}) where {T, W, S, TZ, NBX, OXP, OYP, OZP}
    buf = copy(p.storage)
    return ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP, typeof(buf)}(buf)
end

function Base.zero(p::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP}) where {T, W, S, TZ, NBX, OXP, OYP, OZP}
    buf = zero(p.storage)
    return ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP, typeof(buf)}(buf)
end

Base.fill!(p::ColumnBlockedParent3D, v) = (fill!(p.storage, v); p)

function Base.copyto!(dst::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP},
                      src::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP}) where {T, W, S, TZ, NBX, OXP, OYP, OZP}
    copyto!(dst.storage, src.storage)
    return dst
end

function Base.Array(p::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP}) where {T, W, S, TZ, NBX, OXP, OYP, OZP}
    host_buf = Array(p.storage)
    Tx, Ty, Tz = S
    out = Array{T, 3}(undef, Tx, Ty, Tz)
    @inbounds for k in 1:Tz, j in 1:Ty, i in 1:Tx
        out[i, j, k] = host_buf[colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OXP), Val(OYP), Val(OZP), i, j, k)]
    end
    return out
end

Architectures.on_architecture(::Architectures.CPU, p::ColumnBlockedParent3D) = Array(p)

# 8-byte GPU device views for ColumnBlockedOffsetArray & ColumnBlockedParent3D
Base.size(::ColumnBlockedParent3DDev{T, W, S}) where {T, W, S} = S
Base.length(::ColumnBlockedParent3DDev{T, W, S}) where {T, W, S} = prod(S)
Base.IndexStyle(::Type{<:ColumnBlockedParent3DDev}) = IndexCartesian()
Base.pointer(a::ColumnBlockedParent3DDev) = a.ptr

@inline function Base.getindex(a::ColumnBlockedParent3DDev{T, W, S, TZ, NBX, OXP, OYP, OZP}, ip::Int, jp::Int, kp::Int) where {T, W, S, TZ, NBX, OXP, OYP, OZP}
    lin = colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OXP), Val(OYP), Val(OZP), ip, jp, kp)
    return Base.unsafe_load(a.ptr, lin, datatype_alignment(T))
end

@inline Base.getindex(a::ColumnBlockedParent3DDev, ip::Integer, jp::Integer, kp::Integer) = a[Int(ip), Int(jp), Int(kp)]

@inline function Base.setindex!(a::ColumnBlockedParent3DDev{T, W, S, TZ, NBX, OXP, OYP, OZP}, v, ip::Int, jp::Int, kp::Int) where {T, W, S, TZ, NBX, OXP, OYP, OZP}
    lin = colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OXP), Val(OYP), Val(OZP), ip, jp, kp)
    Base.unsafe_store!(a.ptr, convert(T, v)::T, lin, datatype_alignment(T))
    return a
end

@inline Base.setindex!(a::ColumnBlockedParent3DDev, v, ip::Integer, jp::Integer, kp::Integer) = (a[Int(ip), Int(jp), Int(kp)] = v; a)

Base.size(::ColumnBlockedDeviceArray{T, W, S}) where {T, W, S} = S
Base.length(::ColumnBlockedDeviceArray{T, W, S}) where {T, W, S} = prod(S)
OffsetArrays.offsets(::ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O} = O
Base.axes(::ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O} =
    (IdOffsetRange(Base.OneTo(S[1]), O[1]), IdOffsetRange(Base.OneTo(S[2]), O[2]), IdOffsetRange(Base.OneTo(S[3]), O[3]))
Base.IndexStyle(::Type{<:ColumnBlockedDeviceArray}) = IndexCartesian()
Base.pointer(a::ColumnBlockedDeviceArray) = a.ptr
@inline Base.parent(a::ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O, AS}) where {T, W, S, TZ, NBX, OX, OY, OZ, O, AS} =
    ColumnBlockedParent3DDev{T, W, S, TZ, NBX, OX + O[1], OY + O[2], OZ + O[3], AS}(a.ptr)

@inline function Base.getindex(a::ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ}, i::Int, j::Int, k::Int) where {T, W, S, TZ, NBX, OX, OY, OZ}
    lin = colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)
    return Base.unsafe_load(a.ptr, lin, datatype_alignment(T))
end

@inline Base.getindex(a::ColumnBlockedDeviceArray, i::Integer, j::Integer, k::Integer) = a[Int(i), Int(j), Int(k)]

@inline function Base.setindex!(a::ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ}, v, i::Int, j::Int, k::Int) where {T, W, S, TZ, NBX, OX, OY, OZ}
    lin = colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)
    Base.unsafe_store!(a.ptr, convert(T, v)::T, lin, datatype_alignment(T))
    return a
end

@inline Base.setindex!(a::ColumnBlockedDeviceArray, v, i::Integer, j::Integer, k::Integer) = (a[Int(i), Int(j), Int(k)] = v; a)

function Adapt.adapt_structure(to, a::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O}
    buf = Adapt.adapt(to, a.storage)
    return ColumnBlockedOffsetArray{eltype(buf), W, S, TZ, NBX, OX, OY, OZ, O, typeof(buf)}(buf)
end

function Adapt.adapt_structure(to, p::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP}) where {T, W, S, TZ, NBX, OXP, OYP, OZP}
    buf = Adapt.adapt(to, p.storage)
    return ColumnBlockedParent3D{eltype(buf), W, S, TZ, NBX, OXP, OYP, OZP, typeof(buf)}(buf)
end

@inline function adapt_parent_dev_to_offset(p::AlignedPitchedParent3DDev{T, S, SX, O, PadHead, AS}) where {T, S, SX, O, PadHead, AS}
    ptr_000 = p.ptr + aligned_origin_000_elem(Val(S), Val(SX), Val(O), Val(PadHead)) * aligned_sizeof(T)
    return AlignedPitchedDeviceArray{T, S, SX, O, PadHead, AS}(ptr_000)
end

@inline function adapt_colblk_parent_dev_to_offset(p::ColumnBlockedParent3DDev{T, W, S, TZ, NBX, OXP, OYP, OZP, AS}, ::Val{O}) where {T, W, S, TZ, NBX, OXP, OYP, OZP, AS, O}
    return ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OXP - O[1], OYP - O[2], OZP - O[3], O, AS}(p.ptr)
end

#####
##### 3. AoSoA32zTupleArray / Slice & AoS2ColumnBlockedOffsetArray
#####

struct AoSoA32zTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O, A <: AbstractVector{T}} <: AbstractOffsetArray{NTuple{K, T}, 3}
    storage :: A
end

struct AoSoA32zSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O, A <: AbstractVector{T}} <: AbstractOffsetArray{T, 3}
    storage :: A
end

struct AoSoA32zDeviceTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O, AS} <: AbstractOffsetArray{NTuple{K, T}, 3}
    ptr :: Core.LLVMPtr{T, AS}
end

struct AoSoA32zDeviceSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O, AS} <: AbstractOffsetArray{T, 3}
    ptr :: Core.LLVMPtr{T, AS}
end

function aosoa32z_params(dims::NTuple{3, Int}, offs::NTuple{3, Int}, K::Int; W::Int = 32)
    ispow2(W) || throw(ArgumentError("Warp tile width W must be a power of 2, got $W"))
    ispow2(K) || throw(ArgumentError("AoSoA field count K must be a power of 2, got $K"))
    p = column_blocked_params(dims, offs; W)
    return (; K, W, p.S, p.TZ, p.NBX, p.OX, p.OY, p.OZ, p.O, total_len = K * p.total_len)
end

function AoSoA32zTupleArray{T, K}(storage::A, dims::NTuple{3, Int}, offs::NTuple{3, Int};
                                  W::Int = 32) where {T, K, A <: AbstractVector{T}}
    p = aosoa32z_params(dims, offs, K; W)
    length(storage) >= p.total_len ||
        throw(ArgumentError("Storage length $(length(storage)) is smaller than required $(p.total_len)"))
    return AoSoA32zTupleArray{T, K, p.W, p.S, p.TZ, p.NBX, p.OX, p.OY, p.OZ, p.O, A}(storage)
end

function AoSoA32zTupleArray{T, K}(::Type{A}, dims::NTuple{3, Int}, offs::NTuple{3, Int};
                                  W::Int = 32, fillval = zero(T)) where {T, K, A}
    p = aosoa32z_params(dims, offs, K; W)
    buf = A(undef, p.total_len)
    fill!(buf, convert(T, fillval))
    return AoSoA32zTupleArray{T, K, p.W, p.S, p.TZ, p.NBX, p.OX, p.OY, p.OZ, p.O, typeof(buf)}(buf)
end

@inline function field_view(a::AoSoA32zTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O, A},
                            ::Val{Slot}) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O, A}
    (1 <= Slot <= K) || throw(ArgumentError("Slot $Slot must lie in 1:$K"))
    return AoSoA32zSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O, A}(a.storage)
end

@inline function field_view(a::AoSoA32zDeviceTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O, AS},
                            ::Val{Slot}) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O, AS}
    ptr_slot = a.ptr + (Slot - 1) * W * aligned_sizeof(T)
    return AoSoA32zDeviceSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O, AS}(ptr_slot)
end

Base.parent(a::AoSoA32zTupleArray) = a.storage
OffsetArrays.offsets(::AoSoA32zTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, K, W, S, TZ, NBX, OX, OY, OZ, O} = O
OffsetArrays.parenttype(::Type{<:AoSoA32zTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O, A}}) where {T, K, W, S, TZ, NBX, OX, OY, OZ, O, A} = A
Base.size(::AoSoA32zTupleArray{T, K, W, S}) where {T, K, W, S} = S
Base.length(::AoSoA32zTupleArray{T, K, W, S}) where {T, K, W, S} = prod(S)
Base.axes(::AoSoA32zTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, K, W, S, TZ, NBX, OX, OY, OZ, O} =
    (IdOffsetRange(Base.OneTo(S[1]), O[1]), IdOffsetRange(Base.OneTo(S[2]), O[2]), IdOffsetRange(Base.OneTo(S[3]), O[3]))
Base.IndexStyle(::Type{<:AoSoA32zTupleArray}) = IndexCartesian()

Base.parent(a::AoSoA32zSliceArray) = a.storage
OffsetArrays.offsets(::AoSoA32zSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O} = O
OffsetArrays.parenttype(::Type{<:AoSoA32zSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O, A}}) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O, A} = A
Base.size(::AoSoA32zSliceArray{T, K, Slot, W, S}) where {T, K, Slot, W, S} = S
Base.length(::AoSoA32zSliceArray{T, K, Slot, W, S}) where {T, K, Slot, W, S} = prod(S)
Base.axes(::AoSoA32zSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O} =
    (IdOffsetRange(Base.OneTo(S[1]), O[1]), IdOffsetRange(Base.OneTo(S[2]), O[2]), IdOffsetRange(Base.OneTo(S[3]), O[3]))
Base.IndexStyle(::Type{<:AoSoA32zSliceArray}) = IndexCartesian()

Base.size(::AoSoA32zDeviceTupleArray{T, K, W, S}) where {T, K, W, S} = S
Base.length(::AoSoA32zDeviceTupleArray{T, K, W, S}) where {T, K, W, S} = prod(S)
OffsetArrays.offsets(::AoSoA32zDeviceTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, K, W, S, TZ, NBX, OX, OY, OZ, O} = O
Base.axes(::AoSoA32zDeviceTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, K, W, S, TZ, NBX, OX, OY, OZ, O} =
    (IdOffsetRange(Base.OneTo(S[1]), O[1]), IdOffsetRange(Base.OneTo(S[2]), O[2]), IdOffsetRange(Base.OneTo(S[3]), O[3]))
Base.IndexStyle(::Type{<:AoSoA32zDeviceTupleArray}) = IndexCartesian()
Base.pointer(a::AoSoA32zDeviceTupleArray) = a.ptr

Base.size(::AoSoA32zDeviceSliceArray{T, K, Slot, W, S}) where {T, K, Slot, W, S} = S
Base.length(::AoSoA32zDeviceSliceArray{T, K, Slot, W, S}) where {T, K, Slot, W, S} = prod(S)
OffsetArrays.offsets(::AoSoA32zDeviceSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O} = O
Base.axes(::AoSoA32zDeviceSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O} =
    (IdOffsetRange(Base.OneTo(S[1]), O[1]), IdOffsetRange(Base.OneTo(S[2]), O[2]), IdOffsetRange(Base.OneTo(S[3]), O[3]))
Base.IndexStyle(::Type{<:AoSoA32zDeviceSliceArray}) = IndexCartesian()
Base.pointer(a::AoSoA32zDeviceSliceArray) = a.ptr

@inline function aosoa32z_base_index(::Val{K}, ::Val{W}, ::Val{TZ}, ::Val{NBX}, ::Val{OX}, ::Val{OY}, ::Val{OZ},
                                     i::Integer, j::Integer, k::Integer) where {K, W, TZ, NBX, OX, OY, OZ}
    sh_w = trailing_zeros(W)
    sh_kw = trailing_zeros(K * W)
    ip = Int(i) + OX
    lane = ip & (W - 1)
    bx = ip >> sh_w
    return 1 + lane + (((Int(k) + OZ) + TZ * (bx + NBX * (Int(j) + OY))) << sh_kw)
end

@inline @generated function Base.getindex(a::AoSoA32zTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ},
                                          i::Int, j::Int, k::Int) where {T, K, W, S, TZ, NBX, OX, OY, OZ}
    loads = [:(a.storage[base + $((s - 1) * W)]) for s in 1:K]
    return quote
        @boundscheck checkbounds(a, i, j, k)
        base = aosoa32z_base_index(Val($K), Val($W), Val($TZ), Val($NBX), Val($OX), Val($OY), Val($OZ), i, j, k)
        return @inbounds ($(loads...),)
    end
end

@inline @generated function Base.setindex!(a::AoSoA32zTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ},
                                           vals::NTuple{K, Any}, i::Int, j::Int, k::Int) where {T, K, W, S, TZ, NBX, OX, OY, OZ}
    stores = [:(a.storage[base + $((s - 1) * W)] = vals[$s]) for s in 1:K]
    return quote
        @boundscheck checkbounds(a, i, j, k)
        base = aosoa32z_base_index(Val($K), Val($W), Val($TZ), Val($NBX), Val($OX), Val($OY), Val($OZ), i, j, k)
        @inbounds begin
            $(stores...)
        end
        return a
    end
end

@inline function Base.getindex(a::AoSoA32zSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ}, i::Int, j::Int, k::Int) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ}
    @boundscheck checkbounds(a, i, j, k)
    base = aosoa32z_base_index(Val(K), Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)
    return @inbounds a.storage[base + (Slot - 1) * W]
end

@inline function Base.setindex!(a::AoSoA32zSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ}, v, i::Int, j::Int, k::Int) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ}
    @boundscheck checkbounds(a, i, j, k)
    base = aosoa32z_base_index(Val(K), Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)
    @inbounds a.storage[base + (Slot - 1) * W] = v
    return a
end

@inline @generated function Base.getindex(a::AoSoA32zDeviceTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ},
                                          i::Int, j::Int, k::Int) where {T, K, W, S, TZ, NBX, OX, OY, OZ}
    al = Base.datatype_alignment(T)
    loads = [:(Base.unsafe_load(a.ptr, base + $((s - 1) * W), Val($al))) for s in 1:K]
    return quote
        base = aosoa32z_base_index(Val($K), Val($W), Val($TZ), Val($NBX), Val($OX), Val($OY), Val($OZ), i, j, k)
        return ($(loads...),)
    end
end

@inline Base.getindex(a::AoSoA32zDeviceTupleArray, i::Integer, j::Integer, k::Integer) = a[Int(i), Int(j), Int(k)]

@inline @generated function Base.setindex!(a::AoSoA32zDeviceTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ},
                                           vals, i::Int, j::Int, k::Int) where {T, K, W, S, TZ, NBX, OX, OY, OZ}
    al = Base.datatype_alignment(T)
    stores = [:(Base.unsafe_store!(a.ptr, convert($T, tup[$s])::$T, base + $((s - 1) * W), Val($al))) for s in 1:K]
    return quote
        tup = convert(NTuple{$K, $T}, vals)::NTuple{$K, $T}
        base = aosoa32z_base_index(Val($K), Val($W), Val($TZ), Val($NBX), Val($OX), Val($OY), Val($OZ), i, j, k)
        $(stores...)
        return a
    end
end

@inline Base.setindex!(a::AoSoA32zDeviceTupleArray, vals, i::Integer, j::Integer, k::Integer) = (a[Int(i), Int(j), Int(k)] = vals; a)

@inline function Base.getindex(a::AoSoA32zDeviceSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ}, i::Int, j::Int, k::Int) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ}
    base = aosoa32z_base_index(Val(K), Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)
    return Base.unsafe_load(a.ptr, base, datatype_alignment(T))
end

@inline Base.getindex(a::AoSoA32zDeviceSliceArray, i::Integer, j::Integer, k::Integer) = a[Int(i), Int(j), Int(k)]

@inline function Base.setindex!(a::AoSoA32zDeviceSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ}, v, i::Int, j::Int, k::Int) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ}
    base = aosoa32z_base_index(Val(K), Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)
    Base.unsafe_store!(a.ptr, convert(T, v)::T, base, datatype_alignment(T))
    return a
end

@inline Base.setindex!(a::AoSoA32zDeviceSliceArray, v, i::Integer, j::Integer, k::Integer) = (a[Int(i), Int(j), Int(k)] = v; a)

function Adapt.adapt_structure(to, a::AoSoA32zTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, K, W, S, TZ, NBX, OX, OY, OZ, O}
    buf = Adapt.adapt(to, a.storage)
    return AoSoA32zTupleArray{eltype(buf), K, W, S, TZ, NBX, OX, OY, OZ, O, typeof(buf)}(buf)
end

function Adapt.adapt_structure(to, a::AoSoA32zSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O}
    buf = Adapt.adapt(to, a.storage)
    return AoSoA32zSliceArray{eltype(buf), K, Slot, W, S, TZ, NBX, OX, OY, OZ, O, typeof(buf)}(buf)
end

struct AoS2ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O, A <: AbstractVector{NTuple{2, T}}} <: AbstractOffsetArray{NTuple{2, T}, 3}
    storage :: A
end

struct AoS2ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O, AS} <: AbstractOffsetArray{NTuple{2, T}, 3}
    ptr :: Core.LLVMPtr{NTuple{2, VecElement{T}}, AS}
end

function AoS2ColumnBlockedOffsetArray(::Type{A}, ::Type{T}, dims::NTuple{3, Int}, offs::NTuple{3, Int};
                                      W::Int = 32, fillval::NTuple{2, T} = (zero(T), zero(T))) where {A, T}
    p = column_blocked_params(dims, offs; W)
    buf = A{NTuple{2, T}}(undef, p.total_len)
    fill!(buf, fillval)
    return AoS2ColumnBlockedOffsetArray{T, p.W, p.S, p.TZ, p.NBX, p.OX, p.OY, p.OZ, p.O, typeof(buf)}(buf)
end

Base.parent(a::AoS2ColumnBlockedOffsetArray) = a.storage
OffsetArrays.offsets(::AoS2ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O} = O
OffsetArrays.parenttype(::Type{<:AoS2ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O, A}}) where {T, W, S, TZ, NBX, OX, OY, OZ, O, A} = A
Base.size(::AoS2ColumnBlockedOffsetArray{T, W, S}) where {T, W, S} = S
Base.length(::AoS2ColumnBlockedOffsetArray{T, W, S}) where {T, W, S} = prod(S)
Base.axes(::AoS2ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O} =
    (IdOffsetRange(Base.OneTo(S[1]), O[1]), IdOffsetRange(Base.OneTo(S[2]), O[2]), IdOffsetRange(Base.OneTo(S[3]), O[3]))
Base.IndexStyle(::Type{<:AoS2ColumnBlockedOffsetArray}) = IndexCartesian()

@inline function Base.getindex(a::AoS2ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ}, i::Int, j::Int, k::Int) where {T, W, S, TZ, NBX, OX, OY, OZ}
    @boundscheck checkbounds(a, i, j, k)
    return @inbounds a.storage[colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)]
end

@inline function Base.setindex!(a::AoS2ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ}, v, i::Int, j::Int, k::Int) where {T, W, S, TZ, NBX, OX, OY, OZ}
    @boundscheck checkbounds(a, i, j, k)
    @inbounds a.storage[colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)] = convert(NTuple{2, T}, v)
    return a
end

Base.size(::AoS2ColumnBlockedDeviceArray{T, W, S}) where {T, W, S} = S
Base.length(::AoS2ColumnBlockedDeviceArray{T, W, S}) where {T, W, S} = prod(S)
OffsetArrays.offsets(::AoS2ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O} = O
Base.axes(::AoS2ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O} =
    (IdOffsetRange(Base.OneTo(S[1]), O[1]), IdOffsetRange(Base.OneTo(S[2]), O[2]), IdOffsetRange(Base.OneTo(S[3]), O[3]))
Base.IndexStyle(::Type{<:AoS2ColumnBlockedDeviceArray}) = IndexCartesian()
Base.pointer(a::AoS2ColumnBlockedDeviceArray) = a.ptr

@inline function Base.getindex(a::AoS2ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ}, i::Int, j::Int, k::Int) where {T, W, S, TZ, NBX, OX, OY, OZ}
    lin = colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)
    v = Base.unsafe_load(a.ptr, lin, Val(2 * aligned_sizeof(T)))
    return (v[1].value, v[2].value)
end

@inline Base.getindex(a::AoS2ColumnBlockedDeviceArray, i::Integer, j::Integer, k::Integer) = a[Int(i), Int(j), Int(k)]

@inline function Base.setindex!(a::AoS2ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ}, v, i::Int, j::Int, k::Int) where {T, W, S, TZ, NBX, OX, OY, OZ}
    pair = convert(NTuple{2, T}, v)::NTuple{2, T}
    lin = colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)
    Base.unsafe_store!(a.ptr, (VecElement(pair[1]), VecElement(pair[2])), lin, Val(2 * aligned_sizeof(T)))
    return a
end

@inline Base.setindex!(a::AoS2ColumnBlockedDeviceArray, v, i::Integer, j::Integer, k::Integer) = (a[Int(i), Int(j), Int(k)] = v; a)

function Adapt.adapt_structure(to, a::AoS2ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}) where {T, W, S, TZ, NBX, OX, OY, OZ, O}
    buf = Adapt.adapt(to, a.storage)
    return AoS2ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O, typeof(buf)}(buf)
end

#####
##### 4. Device views, transfers and allocation for any GPU
#####

# Device array of a layout whose storage starts at `ptr`
@inline device_view(::AlignedPitchedOffsetArray{T, S, SX, O, PadHead}, ptr::Core.LLVMPtr{T, AS}) where {T, S, SX, O, PadHead, AS} =
    adapt_parent_dev_to_offset(AlignedPitchedParent3DDev{T, S, SX, O, PadHead, AS}(ptr))

@inline device_view(::AlignedPitchedParent3D{T, S, SX, O, PadHead}, ptr::Core.LLVMPtr{T, AS}) where {T, S, SX, O, PadHead, AS} =
    AlignedPitchedParent3DDev{T, S, SX, O, PadHead, AS}(ptr)

@inline device_view(::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}, ptr::Core.LLVMPtr{T, AS}) where {T, W, S, TZ, NBX, OX, OY, OZ, O, AS} =
    ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O, AS}(ptr)

@inline device_view(::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP}, ptr::Core.LLVMPtr{T, AS}) where {T, W, S, TZ, NBX, OXP, OYP, OZP, AS} =
    ColumnBlockedParent3DDev{T, W, S, TZ, NBX, OXP, OYP, OZP, AS}(ptr)

@inline device_view(::AoSoA32zTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O}, ptr::Core.LLVMPtr{T, AS}) where {T, K, W, S, TZ, NBX, OX, OY, OZ, O, AS} =
    AoSoA32zDeviceTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O, AS}(ptr)

@inline device_view(::AoSoA32zSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O}, ptr::Core.LLVMPtr{T, AS}) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O, AS} =
    field_view(AoSoA32zDeviceTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O, AS}(ptr), Val(Slot))

@inline device_view(::AoS2ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}, ptr::Core.LLVMPtr{NTuple{2, T}, AS}) where {T, W, S, TZ, NBX, OX, OY, OZ, O, AS} =
    AoS2ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O, AS}(reinterpret(Core.LLVMPtr{NTuple{2, VecElement{T}}, AS}, ptr))

with_storage(::AlignedPitchedOffsetArray{T, S, SX, O, PadHead}, storage::A) where {T, S, SX, O, PadHead, A} =
    AlignedPitchedOffsetArray{eltype(A), S, SX, O, PadHead, A}(storage)

with_storage(::AlignedPitchedParent3D{T, S, SX, O, PadHead}, storage::A) where {T, S, SX, O, PadHead, A} =
    AlignedPitchedParent3D{eltype(A), S, SX, O, PadHead, A}(storage)

with_storage(::ColumnBlockedOffsetArray{T, W, S, TZ, NBX, OX, OY, OZ, O}, storage::A) where {T, W, S, TZ, NBX, OX, OY, OZ, O, A} =
    ColumnBlockedOffsetArray{eltype(A), W, S, TZ, NBX, OX, OY, OZ, O, A}(storage)

with_storage(::ColumnBlockedParent3D{T, W, S, TZ, NBX, OXP, OYP, OZP}, storage::A) where {T, W, S, TZ, NBX, OXP, OYP, OZP, A} =
    ColumnBlockedParent3D{eltype(A), W, S, TZ, NBX, OXP, OYP, OZP, A}(storage)

for Layout in (:AlignedPitchedOffsetArray, :AlignedPitchedParent3D, :ColumnBlockedOffsetArray, :ColumnBlockedParent3D)
    @eval Architectures.on_architecture(arch::Architectures.GPU, a::$Layout) = with_storage(a, on_architecture(arch, a.storage))
end

function copyto_parent_fallback!(dst::Union{AlignedPitchedParent3D, ColumnBlockedParent3D}, src::AbstractArray)
    length(dst) == length(src) ||
        throw(DimensionMismatch("Destination length $(length(dst)) does not match source length $(length(src))"))
    backend = KernelInterface.get_backend(dst.storage)
    if backend isa KernelAbstractions.CPU
        reshaped_src = size(src) == size(dst) ? src : reshape(src, size(dst))
        @inbounds for k in axes(dst, 3), j in axes(dst, 2), i in axes(dst, 1)
            dst[i, j, k] = reshaped_src[i, j, k]
        end
    else
        device_src = KernelInterface.get_backend(src) == backend ? src : Adapt.adapt(backend, src)
        dst .= size(device_src) == size(dst) ? device_src : reshape(device_src, size(dst))
    end
    return dst
end

for Parent in (:AlignedPitchedParent3D, :ColumnBlockedParent3D)
    @eval begin
        Base.copyto!(dst::$Parent, src::AbstractArray) = copyto_parent_fallback!(dst, src)
        Base.copyto!(dst::$Parent, src::CHOLMOD.Dense) = copyto_parent_fallback!(dst, src)
        Base.copyto!(dst::$Parent{T}, src::CHOLMOD.Dense{T}) where {T <: CHOLMOD.VTypes} = copyto_parent_fallback!(dst, src)
    end
end

# Offset array with a `layout` in memory from `allocate(T, dims...)`, with blocks of `W` columns if it is column blocked
function allocate_layout(allocate::F, ::Type{T}, dims::NTuple{3, Int}, offsets::NTuple{3, Int}, layout::Symbol; W::Int = 32) where {F, T}
    eligible_3d = isbitstype(T) && dims[1] > 1 && dims[2] > 1
    if eligible_3d && layout === :column_blocked
        return ColumnBlockedOffsetArray(allocate(T, column_blocked_params(dims, offsets; W).total_len), dims, offsets; W)
    elseif eligible_3d && layout === :aligned_pitched
        return AlignedPitchedOffsetArray(allocate(T, aligned_pitch_params(T, dims, offsets).total_len), dims, offsets)
    else
        return StaticStridesOffsetArray(allocate(T, dims...), offsets...)
    end
end
