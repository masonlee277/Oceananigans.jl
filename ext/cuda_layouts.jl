#####
##### CUDA methods of the GPU layouts, constant z-metric table, argument aliasing, and field allocators
#####

const HAS_CUDA_VMM = isdefined(CUDA, :CuVMMCompressedArray) && isdefined(CUDA, :zeros_vmm)
const HAS_CUDA_CONST_DEVICE_ARRAY = isdefined(CUDA, :ConstDeviceArray)
const HAS_CUDA_ALIAS_HOOKS = isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :alias_pointer_offset)
const HAS_CUDA_STREAMING_ALIGNED = isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :alias_streaming_aligned)

for Layout in (:AlignedPitchedOffsetArray, :AlignedPitchedParent3D, :ColumnBlockedOffsetArray, :ColumnBlockedParent3D,
               :AoSoA32zTupleArray, :AoSoA32zSliceArray, :AoS2ColumnBlockedOffsetArray)
    @eval function Adapt.adapt_structure(to::CUDA.KernelAdaptor, a::UT.$Layout)
        canonical_arrays_enabled() && return canonical_leaf(to, a)
        return device_view(a, pointer(Adapt.adapt(to, a.storage)))
    end
end

#####
##### 1. AlignedPitchedOffsetArray
#####

@static if HAS_CUDA_CONST_DEVICE_ARRAY
    @inline function Base.getindex(c::CUDA.ConstDeviceArray{T, 3, CUDA.AS.Global, <:AlignedPitchedDeviceArray{T, S, SX, O, PadHead, CUDA.AS.Global}},
                                   i::Integer, j::Integer, k::Integer) where {T, S, SX, O, PadHead}
        a = c.a
        off = Int(i) + SX * (Int(j) + S[2] * Int(k))
        return CUDA.unsafe_cached_load(a.ptr, off + 1, datatype_alignment(T))
    end

    @inline function Base.getindex(c::CUDA.ConstDeviceArray{T, 3, CUDA.AS.Global, <:AlignedPitchedParent3DDev{T, S, SX, O, PadHead, CUDA.AS.Global}},
                                   ip::Integer, jp::Integer, kp::Integer) where {T, S, SX, O, PadHead}
        a = c.a
        lin = aligned_parent_index(Val(S), Val(SX), Val(PadHead), ip, jp, kp)
        return CUDA.unsafe_cached_load(a.ptr, lin, datatype_alignment(T))
    end

    @static if HAS_KA_COARSENED_IDX
        @inline function Base.getindex(c::CUDA.ConstDeviceArray{T, 3, CUDA.AS.Global, <:AlignedPitchedDeviceArray{T, S, SX, O, PadHead, CUDA.AS.Global}},
                                       i::KernelAbstractions.CoarsenedIndex{C}, j::Integer, k::Integer) where {T, S, SX, O, PadHead, C}
            a = c.a
            align = coarsened_byte_alignment(T, Val(SX), Val(O[1]), Val(PadHead), Val(C))
            base_elems = i.base + SX * (Int(j) + S[2] * Int(k))
            bp = assume_align_global(a.ptr + base_elems * aligned_sizeof(T), align)
            return CUDA.unsafe_cached_load(bp, i.delta + 1, datatype_alignment(T))
        end
    end
end

#####
##### 2. ColumnBlockedOffsetArray
#####

@static if HAS_CUDA_CONST_DEVICE_ARRAY
    @inline function Base.getindex(c::CUDA.ConstDeviceArray{T, 3, CUDA.AS.Global, <:ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O, CUDA.AS.Global}},
                                   i::Integer, j::Integer, k::Integer) where {T, W, S, TZ, NBX, OX, OY, OZ, O}
        a = c.a
        lin = colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)
        return CUDA.unsafe_cached_load(a.ptr, lin, datatype_alignment(T))
    end

    @inline function Base.getindex(c::CUDA.ConstDeviceArray{T, 3, CUDA.AS.Global, <:ColumnBlockedParent3DDev{T, W, S, TZ, NBX, OXP, OYP, OZP, CUDA.AS.Global}},
                                   ip::Integer, jp::Integer, kp::Integer) where {T, W, S, TZ, NBX, OXP, OYP, OZP}
        a = c.a
        lin = colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OXP), Val(OYP), Val(OZP), ip, jp, kp)
        return CUDA.unsafe_cached_load(a.ptr, lin, datatype_alignment(T))
    end
end

#####
##### 3. AoSoA32zTupleArray and AoS2ColumnBlockedOffsetArray
#####

@static if HAS_CUDA_CONST_DEVICE_ARRAY
    @inline @generated function Base.getindex(c::CUDA.ConstDeviceArray{NTuple{K, T}, 3, CUDA.AS.Global, <:AoSoA32zDeviceTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O, CUDA.AS.Global}},
                                              i::Integer, j::Integer, k::Integer) where {T, K, W, S, TZ, NBX, OX, OY, OZ, O}
        al = Base.datatype_alignment(T)
        loads = [:(CUDA.unsafe_cached_load(a.ptr, base + $((s - 1) * W), Val($al))) for s in 1:K]
        return quote
            a = c.a
            base = aosoa32z_base_index(Val($K), Val($W), Val($TZ), Val($NBX), Val($OX), Val($OY), Val($OZ), i, j, k)
            return ($(loads...),)
        end
    end

    @inline function Base.getindex(c::CUDA.ConstDeviceArray{T, 3, CUDA.AS.Global, <:AoSoA32zDeviceSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O, CUDA.AS.Global}},
                                   i::Integer, j::Integer, k::Integer) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O}
        a = c.a
        base = aosoa32z_base_index(Val(K), Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)
        return CUDA.unsafe_cached_load(a.ptr, base, datatype_alignment(T))
    end
end

@static if HAS_CUDA_CONST_DEVICE_ARRAY
    @inline function Base.getindex(c::CUDA.ConstDeviceArray{NTuple{2, T}, 3, CUDA.AS.Global, <:AoS2ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O, CUDA.AS.Global}},
                                   i::Integer, j::Integer, k::Integer) where {T, W, S, TZ, NBX, OX, OY, OZ, O}
        a = c.a
        lin = colblock_linear_index(Val(W), Val(TZ), Val(NBX), Val(OX), Val(OY), Val(OZ), i, j, k)
        v = CUDA.unsafe_cached_load(a.ptr, lin, Val(2 * aligned_sizeof(T)))
        return (v[1].value, v[2].value)
    end
end

#####
##### 4. ConstZMetricTable (cmem[3] constant-bank 1D z-metrics with per-module upload cache)
#####

struct ConstZMetricTable{T, NMetrics, TZ, OZ, Sym}
    data :: Vector{T}
end

struct ConstZMetricVector{T, NMetrics, Slot, TZ, OZ, Sym} <: AbstractVector{T}
    data :: Vector{T}
end

struct ConstZMetricDeviceTable{T, NMetrics, TZ, OZ, Sym} end

struct ConstZMetricDeviceVector{T, NMetrics, Slot, TZ, OZ, Sym} <: AbstractVector{T} end

function ConstZMetricTable(metrics::NTuple{NMetrics, AbstractVector{T}}, Hz::Int;
                           sym::Symbol = :ocn_zmetrics_const) where {T, NMetrics}
    TZ = length(metrics[1])
    for metric in metrics
        length(metric) == TZ || throw(ArgumentError("All z-metric vectors must share length $TZ"))
    end
    buf = Vector{T}(undef, NMetrics * TZ)
    for slot in 1:NMetrics
        copyto!(buf, (slot - 1) * TZ + 1, collect(metrics[slot]), 1, TZ)
    end
    return ConstZMetricTable{T, NMetrics, TZ, Hz - 1, sym}(buf)
end

@inline Base.getindex(t::ConstZMetricTable{T, NMetrics, TZ, OZ}, slot::Integer, k::Integer) where {T, NMetrics, TZ, OZ} =
    @inbounds t.data[(Int(slot) - 1) * TZ + (Int(k) + OZ) + 1]

@inline metric_view(t::ConstZMetricTable{T, NMetrics, TZ, OZ, Sym}, ::Val{Slot}) where {T, NMetrics, Slot, TZ, OZ, Sym} =
    ConstZMetricVector{T, NMetrics, Slot, TZ, OZ, Sym}(t.data)

@inline metric_view(::ConstZMetricDeviceTable{T, NMetrics, TZ, OZ, Sym}, ::Val{Slot}) where {T, NMetrics, Slot, TZ, OZ, Sym} =
    ConstZMetricDeviceVector{T, NMetrics, Slot, TZ, OZ, Sym}()

Base.size(::ConstZMetricVector{T, NMetrics, Slot, TZ}) where {T, NMetrics, Slot, TZ} = (TZ,)
Base.axes(::ConstZMetricVector{T, NMetrics, Slot, TZ, OZ}) where {T, NMetrics, Slot, TZ, OZ} =
    (IdOffsetRange(Base.OneTo(TZ), -(OZ + 1)),)
@inline Base.getindex(v::ConstZMetricVector{T, NMetrics, Slot, TZ, OZ}, k::Int) where {T, NMetrics, Slot, TZ, OZ} =
    @inbounds v.data[(Slot - 1) * TZ + (k + OZ) + 1]

Base.size(::ConstZMetricDeviceVector{T, NMetrics, Slot, TZ}) where {T, NMetrics, Slot, TZ} = (TZ,)
Base.axes(::ConstZMetricDeviceVector{T, NMetrics, Slot, TZ, OZ}) where {T, NMetrics, Slot, TZ, OZ} =
    (IdOffsetRange(Base.OneTo(TZ), -(OZ + 1)),)

@inline @generated function const_zmetric_load(::Type{T}, ::Val{TotalElems}, ::Val{Sym}, idx0::Int64) where {T <: Union{Float32, Float64}, TotalElems, Sym}
    sname = string(Sym)
    llvm_t = T === Float32 ? "float" : "double"
    al = Base.aligned_sizeof(T)
    ir = @static if VERSION >= v"1.12.0-DEV.225" # opaque pointers
        """
        @$sname = weak addrspace(4) externally_initialized global [$TotalElems x $llvm_t] zeroinitializer, align 16
        define $llvm_t @entry(i64 %idx) alwaysinline {
          %p = getelementptr inbounds [$TotalElems x $llvm_t], ptr addrspace(4) @$sname, i64 0, i64 %idx
          %v = load $llvm_t, ptr addrspace(4) %p, align $al, !invariant.load !0
          ret $llvm_t %v
        }
        !0 = !{}
        """
    else
        """
        @$sname = weak addrspace(4) externally_initialized global [$TotalElems x $llvm_t] zeroinitializer, align 16
        define $llvm_t @entry(i64 %idx) alwaysinline {
          %p = getelementptr inbounds [$TotalElems x $llvm_t], [$TotalElems x $llvm_t] addrspace(4)* @$sname, i64 0, i64 %idx
          %v = load $llvm_t, $llvm_t addrspace(4)* %p, align $al, !invariant.load !0
          ret $llvm_t %v
        }
        !0 = !{}
        """
    end
    return :(Base.llvmcall(($ir, "entry"), $T, Tuple{Int64}, idx0))
end

@inline Base.getindex(::ConstZMetricDeviceTable{T, NMetrics, TZ, OZ, Sym}, slot::Integer, k::Integer) where {T, NMetrics, TZ, OZ, Sym} =
    const_zmetric_load(T, Val(NMetrics * TZ), Val(Sym), Int64((Int(slot) - 1) * TZ + (Int(k) + OZ)))

@inline Base.getindex(::ConstZMetricDeviceVector{T, NMetrics, Slot, TZ, OZ, Sym}, k::Integer) where {T, NMetrics, Slot, TZ, OZ, Sym} =
    const_zmetric_load(T, Val(NMetrics * TZ), Val(Sym), Int64((Slot - 1) * TZ + (Int(k) + OZ)))

Adapt.adapt_structure(::CUDA.KernelAdaptor, table::ConstZMetricTable{T, NMetrics, TZ, OZ, Sym}) where {T, NMetrics, TZ, OZ, Sym} =
    canonical_arrays_enabled() ? canonical_leaf(table) : ConstZMetricDeviceTable{T, NMetrics, TZ, OZ, Sym}()

Adapt.adapt_structure(::CUDA.KernelAdaptor, vector::ConstZMetricVector{T, NMetrics, Slot, TZ, OZ, Sym}) where {T, NMetrics, Slot, TZ, OZ, Sym} =
    canonical_arrays_enabled() ? canonical_leaf(vector) : ConstZMetricDeviceVector{T, NMetrics, Slot, TZ, OZ, Sym}()

const CONST_ZMETRIC_CACHE = Dict{Tuple{UInt, Symbol}, UInt}()
const CONST_ZMETRIC_CACHE_LOCK = ReentrantLock()

function upload_const_zmetrics!(kernel::CUDA.HostKernel,
                                table::ConstZMetricTable{T, NMetrics, TZ, OZ, Sym};
                                force::Bool = false) where {T, NMetrics, TZ, OZ, Sym}
    mod = kernel.fun.mod
    cache_key = (objectid(mod), Sym)
    data_hash = hash(table.data)
    if !force
        cached_hash = Base.@lock CONST_ZMETRIC_CACHE_LOCK get(CONST_ZMETRIC_CACHE, cache_key, UInt(0))
        cached_hash == data_hash && return nothing
    end
    CUDA.is_capturing() &&
        throw(ArgumentError("Cannot upload constant z-metric table while CUDA stream capture is active."))

    sym_name = string(Sym)
    ptr_ref = Ref{CuPtr{Cvoid}}()
    size_ref = Ref{Csize_t}()
    CUDADriver.cuModuleGetGlobal_v2(ptr_ref, size_ref, mod, sym_name)
    nbytes = sizeof(table.data)
    size_ref[] >= nbytes ||
        throw(ArgumentError("Constant bank symbol '$sym_name' has $(size_ref[]) bytes, need $nbytes bytes"))
    GC.@preserve table begin
        CUDADriver.cuMemcpyHtoD_v2(ptr_ref[], pointer(table.data), nbytes)
    end
    Base.@lock CONST_ZMETRIC_CACHE_LOCK (CONST_ZMETRIC_CACHE[cache_key] = data_hash)
    return ptr_ref[]
end

#####
##### 5. CUDA Argument Aliasing Extents & Streaming Alignment
#####

@static if HAS_CUDA_ALIAS_HOOKS
    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:AlignedPitchedDeviceArray{<:Any, <:Any, <:Any, <:Any, <:Any, CUDA.AS.Global}}) = 0
    @inline function CUDA.CUDACore.alias_extent(a::AlignedPitchedDeviceArray{T, S, SX, O, PadHead, CUDA.AS.Global}) where {T, S, SX, O, PadHead}
        es = aligned_sizeof(T)
        origin_bytes = reinterpret(UInt, aligned_origin_000_elem(Val(S), Val(SX), Val(O), Val(PadHead)) * es)
        total_bytes = UInt(PadHead + SX * S[2] * S[3]) * UInt(es)
        base = UInt(a.ptr) - origin_bytes
        return base, base + total_bytes
    end

    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:AlignedPitchedParent3DDev{<:Any, <:Any, <:Any, <:Any, <:Any, CUDA.AS.Global}}) = 0
    @inline function CUDA.CUDACore.alias_extent(a::AlignedPitchedParent3DDev{T, S, SX, O, PadHead, CUDA.AS.Global}) where {T, S, SX, O, PadHead}
        base = UInt(a.ptr)
        total_bytes = UInt(PadHead + SX * S[2] * S[3]) * UInt(aligned_sizeof(T))
        return base, base + total_bytes
    end

    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:ColumnBlockedDeviceArray{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, CUDA.AS.Global}}) = 0
    @inline function CUDA.CUDACore.alias_extent(a::ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O, CUDA.AS.Global}) where {T, W, S, TZ, NBX, OX, OY, OZ, O}
        base = UInt(a.ptr)
        total_bytes = UInt(W * TZ * NBX * S[2]) * UInt(aligned_sizeof(T))
        return base, base + total_bytes
    end

    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:ColumnBlockedParent3DDev{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, CUDA.AS.Global}}) = 0
    @inline function CUDA.CUDACore.alias_extent(a::ColumnBlockedParent3DDev{T, W, S, TZ, NBX, OXP, OYP, OZP, CUDA.AS.Global}) where {T, W, S, TZ, NBX, OXP, OYP, OZP}
        base = UInt(a.ptr)
        total_bytes = UInt(W * TZ * NBX * S[2]) * UInt(aligned_sizeof(T))
        return base, base + total_bytes
    end

    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:AoSoA32zDeviceTupleArray{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, CUDA.AS.Global}}) = 0
    @inline function CUDA.CUDACore.alias_extent(a::AoSoA32zDeviceTupleArray{T, K, W, S, TZ, NBX, OX, OY, OZ, O, CUDA.AS.Global}) where {T, K, W, S, TZ, NBX, OX, OY, OZ, O}
        base = UInt(a.ptr)
        total_bytes = UInt(K * W * TZ * NBX * S[2]) * UInt(aligned_sizeof(T))
        return base, base + total_bytes
    end

    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:AoSoA32zDeviceSliceArray{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, CUDA.AS.Global}}) = 0
    @inline function CUDA.CUDACore.alias_extent(a::AoSoA32zDeviceSliceArray{T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O, CUDA.AS.Global}) where {T, K, Slot, W, S, TZ, NBX, OX, OY, OZ, O}
        es = UInt(aligned_sizeof(T))
        shift = UInt((Slot - 1) * W) * es
        base = UInt(a.ptr) - shift
        total_bytes = UInt(K * W * TZ * NBX * S[2]) * es
        return base, base + total_bytes
    end

    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:AoS2ColumnBlockedDeviceArray{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, CUDA.AS.Global}}) = 0
    @inline function CUDA.CUDACore.alias_extent(a::AoS2ColumnBlockedDeviceArray{T, W, S, TZ, NBX, OX, OY, OZ, O, CUDA.AS.Global}) where {T, W, S, TZ, NBX, OX, OY, OZ, O}
        base = UInt(a.ptr)
        total_bytes = UInt(W * TZ * NBX * S[2]) * UInt(2 * aligned_sizeof(T))
        return base, base + total_bytes
    end
end

@static if HAS_CUDA_STREAMING_ALIGNED
    @inline function CUDA.CUDACore.alias_streaming_aligned(a::AlignedPitchedDeviceArray{T, S, SX, O, PadHead, CUDA.AS.Global}) where {T, S, SX, O, PadHead}
        es = aligned_sizeof(T)
        base, _ = CUDA.CUDACore.alias_extent(a)
        return (base & UInt(31)) == UInt(0) && (((PadHead - O[1]) * es) % 32) == 0 && ((SX * es) % 32) == 0
    end

    @inline function CUDA.CUDACore.alias_streaming_aligned(a::AlignedPitchedParent3DDev{T, S, SX, O, PadHead, CUDA.AS.Global}) where {T, S, SX, O, PadHead}
        es = aligned_sizeof(T)
        return (UInt(a.ptr) & UInt(31)) == UInt(0) && ((PadHead * es) % 32) == 0 && ((SX * es) % 32) == 0
    end

    @inline CUDA.CUDACore.alias_streaming_aligned(a::ColumnBlockedDeviceArray{T, W, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, CUDA.AS.Global}) where {T, W} =
        (UInt(a.ptr) & UInt(31)) == UInt(0) && ((W * aligned_sizeof(T)) % 32) == 0

    @inline CUDA.CUDACore.alias_streaming_aligned(a::ColumnBlockedParent3DDev{T, W, <:Any, <:Any, <:Any, OXP, <:Any, <:Any, CUDA.AS.Global}) where {T, W, OXP} =
        (UInt(a.ptr) & UInt(31)) == UInt(0) && ((W * aligned_sizeof(T)) % 32) == 0 && ((1 + OXP) & (W - 1)) == 0

    @inline CUDA.CUDACore.alias_streaming_aligned(a::AoSoA32zDeviceTupleArray{T, <:Any, W, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, CUDA.AS.Global}) where {T, W} =
        (UInt(a.ptr) & UInt(31)) == UInt(0) && ((W * aligned_sizeof(T)) % 32) == 0

    @inline CUDA.CUDACore.alias_streaming_aligned(a::AoSoA32zDeviceSliceArray{T, <:Any, <:Any, W, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, CUDA.AS.Global}) where {T, W} =
        (UInt(a.ptr) & UInt(31)) == UInt(0) && ((W * aligned_sizeof(T)) % 32) == 0

    @inline CUDA.CUDACore.alias_streaming_aligned(a::AoS2ColumnBlockedDeviceArray{T, W, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, CUDA.AS.Global}) where {T, W} =
        (UInt(a.ptr) & UInt(31)) == UInt(0) && ((2 * W * aligned_sizeof(T)) % 32) == 0
end

#####
##### 6. CUDA Field Allocators (AlignedPitched, ColBlk32z, and VMM Compression)
#####

function allocate_cuda_array(::Type{FT}, dims::Dims{N}; compressed::Bool = false) where {FT, N}
    @static if HAS_CUDA_VMM
        if compressed && isbitstype(FT) && prod(dims) > 0
            return CUDA.zeros_vmm(FT, dims; compress = true, fallback = true)
        end
    end
    return CUDA.zeros(FT, dims...)
end

function allocate_cuda_field_with_layout(::Type{FT}, Tsz, offsets, layout::Symbol, compressed::Bool) where FT
    data = UT.allocate_layout((T, dims...) -> allocate_cuda_array(T, dims; compressed), FT, Tsz, offsets, layout)
    # Only a `StaticStridesOffsetArray` can share its parent with the start state of a time step.
    UT.switched_off("F16") && return data
    return UT.StaticStridesOffsetArray(parent(data), offsets...)
end

function GD.allocate_field_data(arch::CUDAGPU, ::Type{FT}, Tsz::NTuple{3, Int}, offsets::NTuple{3, Int}) where FT
    ctx = GD.current_field_layout()
    layout = (ctx !== nothing && ctx.layout !== :default) ? ctx.layout : GD.gpu_layout_mode()
    vmm_mode = GD.vmm_compress_mode()
    compressed = (vmm_mode === :all) || (ctx !== nothing && ctx.compressed && vmm_mode !== :off)
    if layout === :legacy && !compressed
        return UT.StaticStridesOffsetArray(zeros(arch, FT, Tsz...), offsets...)
    end
    return allocate_cuda_field_with_layout(FT, Tsz, offsets, layout, compressed)
end

function GD.allocate_column_blocked_data(::CUDAGPU, ::Type{FT}, Tsz::NTuple{3, Int}, offsets::NTuple{3, Int};
                                         compressed::Bool = false) where FT
    return allocate_cuda_field_with_layout(FT, Tsz, offsets, :column_blocked, compressed)
end

function GD.allocate_vmm_field_data(::CUDAGPU, ::Type{FT}, Tsz::NTuple{3, Int}, offsets::NTuple{3, Int};
                                    layout::Symbol = :default) where FT
    resolved_layout = layout === :default ? GD.gpu_layout_mode() : layout
    return allocate_cuda_field_with_layout(FT, Tsz, offsets, resolved_layout, true)
end

#####
##### 7. Moving arrays into memory that the hardware compresses
#####

# Such memory comes in pages of 2 MiB. The end of a smaller array would waste more than an eighth of it.
const smallest_compressed_array = 2^24    # bytes

# Listing `F126` in the environment variable `AEOLUS_INFRA_DISABLE` when Julia starts turns it off.
function UT.compress_memory!(::CUDAGPU, x)
    isdefined(CUDA.CUDACore, :compress!) && !UT.switched_off("F126") || return nothing
    arrays = unique!(pointer, collect_large_arrays!(CuArray[], x))
    isempty(arrays) && return nothing
    moved = map(CUDA.CUDACore.compress!, arrays)
    CUDA.reclaim()      # else CUDA's pool keeps the memory that the arrays have left
    say_what_moved(arrays[moved], arrays[.!moved])
    return nothing
end

gigabytes(arrays) = round(sum(sizeof, arrays; init = 0) / 1e9; digits = 1)

# What stays in plain memory is slower and not wrong, so nobody would notice it without these lines
function say_what_moved(moved, left)
    plain = round(CUDA.CUDACore.used_memory() / 1e9; digits = 1)
    @info "$(length(moved)) arrays, $(gigabytes(moved)) GB, are in memory that the GPU compresses. All others, $plain GB, are in plain memory (`smooth_storage` names those that should move)"
    isempty(left) && return nothing
    reason = CUDA.CUDACore.supports_generic_compression() ? "there is no room for a second copy, or another array shares their memory" :
                                                           "this GPU or its driver doesn't have such memory"
    @warn "$(length(left)) arrays, $(gigabytes(left)) GB, should be in memory that the GPU compresses, and aren't: $reason. The results are the same, but steps take longer"
    return nothing
end

# The arrays of `x` that are large enough, in a list
collect_large_arrays!(arrays, x) = arrays
collect_large_arrays!(arrays, x::Union{Tuple, NamedTuple}) = foldl(collect_large_arrays!, x; init = arrays)
collect_large_arrays!(arrays, x::FD.Field) = collect_large_arrays!(arrays, x.data)
collect_large_arrays!(arrays, x::SO.BatchedTridiagonalSolver) = collect_large_arrays!(arrays, (x.t, x.factors))
collect_large_arrays!(arrays, x::SO.TridiagonalFactors) = collect_large_arrays!(arrays, (x.β, x.a))
collect_large_arrays!(arrays, x::UT.CoWPointerSwapArray) =
    foldl((found, slot) -> collect_large_arrays!(found, slot.data), x.pool.slots; init = arrays)     # both arrays that change places

function collect_large_arrays!(arrays, x::AbstractArray)
    storage = hasproperty(x, :storage) ? x.storage : parent(x)
    return storage === x ? arrays : collect_large_arrays!(arrays, storage)
end

collect_large_arrays!(arrays, x::CuArray) = sizeof(x) < smallest_compressed_array ? arrays : push!(arrays, x)
