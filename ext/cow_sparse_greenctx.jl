#####
##### CUDA implementations of Green contexts, sparse warp masks, CoW interop, and paired reciprocal
#####

const HAS_CUDA_GREEN_CTX = isdefined(CUDA, :AutoTuneGreenContext) && isdefined(CUDA, :green_ctx_fork_join!)

#####
##### Green context fork-join
#####

struct CUDAGreenContext{C} <: UT.DeviceRuntimeObject
    context :: C
end

function UT.green_ctx_create(::CUDAGPU; kwargs...)
    @static if HAS_CUDA_GREEN_CTX
        return CUDAGreenContext(CUDA.AutoTuneGreenContext(CUDA.device(); kwargs...))
    else
        return nothing
    end
end

UT.green_ctx_active_split(::CUDAGPU, ::Nothing) = nothing
UT.green_ctx_retune!(::CUDAGPU, ::Nothing, compute_time_ms::Real, memory_time_ms::Real) = false
UT.green_ctx_calibrate!(::CUDAGPU, ::Nothing, branch_a, branch_b; warmup::Int = 1, reps::Int = 3) = false

@static if HAS_CUDA_GREEN_CTX
    UT.green_ctx_active_split(::CUDAGPU, green_context::CUDAGreenContext) = CUDA.active_split(green_context.context)
    UT.green_ctx_retune!(::CUDAGPU, green_context::CUDAGreenContext, compute_time_ms::Real, memory_time_ms::Real) =
        CUDA.retune!(green_context.context, compute_time_ms, memory_time_ms)
    UT.green_ctx_calibrate!(::CUDAGPU, green_context::CUDAGreenContext, branch_a::FA, branch_b::FB;
                            warmup::Int = 1, reps::Int = 3) where {FA, FB} =
        CUDA.calibrate!(green_context.context, CUDA.stream(), branch_a, branch_b; warmup, reps)
    UT.green_ctx_fork_join!(::CUDAGPU, green_context::CUDAGreenContext, branch_a::FA, branch_b::FB) where {FA, FB} =
        CUDA.green_ctx_fork_join!(green_context.context, CUDA.stream(), branch_a, branch_b)
end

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

@inline function cuda_ldg_nc_u32(ptr::Core.LLVMPtr{UInt32, CUDA.AS.Global})
    return Base.llvmcall(
        "%r = call i32 asm \"ld.global.nc.u32 \$0, [\$1];\", \"=r,l\"(i64 %0)\nret i32 %r",
        UInt32, Tuple{UInt64}, reinterpret(UInt64, ptr))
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
    word = cuda_ldg_nc_u32(mask.ptr + Int(word_index) * 4)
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

function Base.copyto!(dst::UT.CoWPointerSwapArray, src::CuArray)
    UT.prepare_write!(dst; overwrite_mode = :full_interior)
    copyto!(dst.active.data, src)
    return dst
end

Base.copyto!(dst::CuArray, src::UT.CoWPointerSwapArray) = copyto!(dst, src.active.data)

#####
##### Paired dual-scalar fast reciprocal on CUDA
#####

CUDA.@device_override @inline UT.fast_rcp_f32(x::Float32) = fast_inv_cuda(x)
