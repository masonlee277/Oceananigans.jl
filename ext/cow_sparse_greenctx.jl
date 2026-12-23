#####
##### CUDA implementations of launches side by side, sparse warp masks, CoW interop, and paired reciprocal
#####

#####
##### Launches side by side
#####

# What share of the processors the shorter side gets. The longer side works on it, too, as soon as they are free, so it only has to be large enough that the shorter side ends first
const SHARE_BESIDE = 0.42
const THREADS_PER_PROCESSOR = 2048

# The processors of the device in two parts (green contexts), with a stream on each. They are never given back, because recorded graphs run on them. `nothing` where they can't be divided
const PROCESSOR_PARTS = Dict{CuContext, Union{Nothing, NTuple{2, CUDA.CuStream}}}()
const PROCESSOR_PARTS_LOCK = ReentrantLock()

function divide_processors()
    isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :split_green_contexts) && CUDA.driver_version() >= v"12.4" || return nothing
    try
        (; sm_count, granularity) = CUDA.CUDACore.sm_partition_granularity(CUDA.device())
        groups = sm_count ÷ granularity
        others = round(Int, SHARE_BESIDE * groups)
        0 < others < groups || return nothing
        return map(CUDA.CuStream, CUDA.CUDACore.split_green_contexts(CUDA.device(), granularity .* (groups - others, others); backfill = true))
    catch err
        @debug "The processors of this device can't be divided, so launches run one after the other" err
        return nothing
    end
end

processor_parts() = @lock PROCESSOR_PARTS_LOCK get!(divide_processors, PROCESSOR_PARTS, context())

UT.runs_side_by_side(::CUDAGPU, threads) = threads >= THREADS_PER_PROCESSOR * CUDA.CUDACore.sm_partition_granularity(CUDA.device()).sm_count && !isnothing(processor_parts())
UT.launch_side_by_side!(long::L, others::O, ::CUDAGPU) where {L, O} = (CUDA.CUDACore.green_ctx_fork_join!(CUDA.stream(), processor_parts()..., long, others); nothing)

#####
##### Sparse warp activity mask on CUDA
#####

@inline function cuda_lane_id()
    return Base.llvmcall(
        "%r = call i32 asm \"mov.u32 \$0, %laneid;\", \"=r\"()\nret i32 %r",
        UInt32, Tuple{})
end

@inline function cuda_global_red_or_u32!(ptr::Core.LLVMPtr{UInt32, CUDA.AS.Global}, value::UInt32)
    Base.llvmcall(
        "call void asm sideeffect \"red.global.or.b32 [\$0], \$1;\", \"l,r\"(i64 %0, i32 %1)\nret void",
        Cvoid, Tuple{UInt64, UInt32}, reinterpret(UInt64, ptr), value)
    return nothing
end

function Adapt.adapt_structure(to::CUDA.KernelAdaptor, mask::UT.SparseWarpMask{<:CuArray{UInt32, 1}})
    dev_bits = Adapt.adapt(to, mask.bits)
    return UT.SparseWarpMaskDev(pointer(dev_bits), Int32(mask.nwarps), Int32(cld(mask.block_size, 32)))
end

# `nwarps` is an `Int32`, so 32 bits of an index are enough, and those of a negative one are out of bounds.
# Without a check for the conversion, the index is computed with 32 bits, too.
CUDA.@device_override @inline function UT.mark_active_warp!(mask::UT.SparseWarpMaskDev{Core.LLVMPtr{UInt32, CUDA.AS.Global}, WholeRows},
                                                            warp_index::Integer, active::Bool) where WholeRows
    wid = warp_index % UInt32
    wid < mask.nwarps % UInt32 || return nothing
    amask = CUDA.active_mask()
    ballot = CUDA.vote_ballot_sync(amask, active)
    marks = ballot != zero(UInt32) && cuda_lane_id() == UInt32(trailing_zeros(ballot))
    if !WholeRows && ballot != zero(UInt32)
        # The first active lane marks its own row only
        first_wid = CUDA.shfl_sync(amask, wid, trailing_zeros(ballot) + 1)
        marks |= active & (wid != first_wid)
    end
    if marks
        word_index = wid >> UInt32(5)
        bit_mask = one(UInt32) << (wid & UInt32(31))
        cuda_global_red_or_u32!(mask.ptr + Int(word_index) * 4, bit_mask)
    end
    return nothing
end

CUDA.@device_override @inline function UT.warp_is_active(mask::UT.SparseWarpMaskDev{Core.LLVMPtr{UInt32, CUDA.AS.Global}},
                                                         warp_index::Integer)
    wid = warp_index % UInt32
    wid < mask.nwarps % UInt32 || return false
    word_index = wid >> UInt32(5)
    bit_index = wid & UInt32(31)
    # No kernel that asks for warps marks any. As a load of LLVM, and not as assembly, compiler passes know that it only reads
    word = CUDA.unsafe_cached_load(mask.ptr + Int(word_index) * 4, 1, Val(4))
    return ((word >> bit_index) & one(UInt32)) != zero(UInt32)
end

@static if HAS_CUDA_ALIAS_HOOKS
    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:UT.SparseWarpMaskDev{Core.LLVMPtr{UInt32, CUDA.AS.Global}}}) = 0
    @inline function CUDA.CUDACore.alias_extent(mask::UT.SparseWarpMaskDev{Core.LLVMPtr{UInt32, CUDA.AS.Global}})
        base = UInt(mask.ptr)
        nwords = max(1, cld(Int(mask.nwarps), 32))
        return base, base + UInt(nwords) * UInt(sizeof(UInt32))
    end
end

#####
##### CoWPointerSwapArray CUDA copyto!
#####

Base.copyto!(dst::CuArray, src::UT.GPUPointerSwapArray) = copyto!(dst, src.active.data)

#####
##### Paired dual-scalar fast reciprocal on CUDA
#####

CUDA.@device_override @inline UT.fast_rcp_f32(x::Float32) = fast_inv_cuda(x)
