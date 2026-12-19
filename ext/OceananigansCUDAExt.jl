module OceananigansCUDAExt

using CUDA: CUDA, CuArray, CuContext, CuDevice, CuDeviceArray, CuPtr, context,
    context!, cu, CUDA.CUDABackend
# TODO: when we'll support CUDA.jl v6 only, add `cuSPARSE`/`CUDACore`/`cuFFT` to
# list of triggers of this extensions, and simplify the conditions below.
if isdefined(CUDA, :cuSPARSE)
    using CUDA.cuSPARSE: CuSparseMatrixCSC
else
    using CUDA.CUSPARSE: CuSparseMatrixCSC
end
if isdefined(CUDA, :cuFFT)
    using CUDA.cuFFT: cuFFT
else
    const cuFFT = CUDA.CUFFT
end
using GPUArraysCore: allowscalar
using MPI: MPI
using Base.Libc.Libdl: dllist, dlopen, dlsym
using KernelAbstractions: KernelAbstractions, __iterspace, __dynamic_checkbounds
using OffsetArrays: AbstractOffsetArray
using SparseArrays: SparseMatrixCSC

using Oceananigans.Architectures: Architectures as AC
using Oceananigans.BoundaryConditions: BoundaryConditions as BC
using Oceananigans.DistributedComputations: DistributedComputations as DC, Distributed
using Oceananigans.Fields: Fields as FD
using Oceananigans.Grids: Grids as GD
using Oceananigans.MultiRegion: MultiRegion as MR
using Oceananigans.Solvers: Solvers as SO
using Oceananigans.Utils: Utils as UT, apply_regionally!, linear_expand, __linear_ndrange, MappedCompilerMetadata

const GPUVar = Union{CuArray, CuContext, CuPtr, Ptr}

function __init__()
    if CUDA.functional()
        @debug "CUDA-enabled GPU(s) detected:"
        for (gpu, dev) in enumerate(CUDA.devices())
            @debug "$dev: $(CUDA.name(dev))"
        end

        allowscalar(false)
    end
end

const CUDAGPU = AC.GPU{<:CUDABackend}
CUDAGPU() = AC.GPU(CUDABackend(always_inline=true))

# Keep default CUDA backend
function AC.GPU()
    if CUDA.has_cuda_gpu()
        return CUDAGPU()
    else
        msg = """We cannot make a GPU with the CUDA backend:
                 a CUDA GPU was not found!"""
        throw(ArgumentError(msg))
    end
end

function UT.versioninfo_with_gpu(::CUDAGPU)
    gpu_name = CUDA.CuDevice(0) |> CUDA.name
    return "CUDA GPU: $gpu_name"
end

Base.summary(::CUDAGPU) = "CUDAGPU"
AC.device!(::CUDAGPU, i) = CUDA.device!(i)

function DC.gpu_configuration(::CUDAGPU)
    device = CUDA.device()
    domain = CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_PCI_DOMAIN_ID)
    bus = CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_PCI_BUS_ID)
    slot = CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_PCI_DEVICE_ID)
    pci_address = string(string(domain; base=16, pad=4), ':', string(bus; base=16, pad=2), ':', string(slot; base=16, pad=2), ".0")
    # the vendor library also loads behind MPItrampoline, which does not forward MPIX extensions
    libraries = filter(contains("libmpi"), dllist())
    queries = filter(!isnothing, [dlsym(dlopen(library), :MPIX_Query_cuda_support; throw_error=false) for library in libraries])
    cray_gpu_support = MPI.MPI_LIBRARY == "CrayMPICH" ? get(ENV, "MPICH_GPU_SUPPORT_ENABLED", "0") == "1" : nothing
    gpu_aware_mpi = isempty(queries) ? cray_gpu_support : ccall(first(queries), Cint, ()) == 1
    memory_pool = get(ENV, "JULIA_CUDA_MEMORY_POOL", "cuda") == "cuda"
    return (; uuid = UInt128(CUDA.uuid(device)), pci_address, gpu_aware_mpi, memory_pool)
end

AC.architecture(::CuArray) = CUDAGPU()
AC.architecture(::Type{CuArray}) = CUDAGPU()
AC.architecture(::CuDeviceArray) = CUDAGPU()
AC.architecture(::Type{CuDeviceArray}) = CUDAGPU()
AC.architecture(::CuSparseMatrixCSC) = CUDAGPU()
AC.array_type(::AC.GPU{CUDABackend}) = CuArray

# Page-locked host memory whose device pointer is also a valid host pointer, for MPI without CUDA support
DC.host_mapped_zeros(::CUDAGPU, FT, dims...) = fill!(CuArray{FT, length(dims), CUDA.HostMemory}(undef, dims...), zero(FT))

AC.on_architecture(::CUDAGPU, a::Number) = a
AC.on_architecture(::AC.CPU, a::CuArray) = Array(a)
AC.on_architecture(::CUDAGPU, a::Array) = CuArray(a)
AC.on_architecture(::CUDAGPU, a::CuArray) = a
AC.on_architecture(::CUDAGPU, a::BitArray) = CuArray(a)
AC.on_architecture(::CUDAGPU, a::StepRangeLen) = a
AC.on_architecture(arch::Distributed, a::CuArray) = AC.on_architecture(AC.child_architecture(arch), a)

@inline AC.sparse_matrix_constructors(::AC.GPU{CUDABackend}, A::SparseMatrixCSC) = (CuArray(A.colptr), CuArray(A.rowval), CuArray(A.nzval),  (A.m, A.n))
@inline AC.sparse_matrix_constructors(::AC.CPU, A::CuSparseMatrixCSC) = (A.dims[1], A.dims[2], Int64.(Array(A.colPtr)), Int64.(Array(A.rowVal)), Array(A.nzVal))
@inline AC.sparse_matrix_constructors(::AC.GPU{CUDABackend}, A::CuSparseMatrixCSC) = (A.colPtr, A.rowVal, A.nzVal,  A.dims)

@inline AC.sparse_matrix(::AC.GPU{CUDABackend}, constr::Tuple) = CuSparseMatrixCSC(constr...)

@inline AC.on_architecture(::AC.CPU, A::CuSparseMatrixCSC)              = SparseMatrixCSC(AC.sparse_matrix_constructors(AC.CPU(), A)...)
@inline AC.on_architecture(::AC.GPU{CUDABackend}, A::SparseMatrixCSC)   = CuSparseMatrixCSC(AC.sparse_matrix_constructors(AC.GPU(), A)...)
@inline AC.on_architecture(::AC.GPU{CUDABackend}, A::CuSparseMatrixCSC) = A

# cu alters the type of `a`, so we convert it back to the correct type
AC.unified_array(::CUDAGPU, a::AbstractArray) = map(eltype(a), cu(a; unified = true))

## GPU to GPU copy of contiguous data
@inline function AC.device_copy_to!(dst::CuArray, src::CuArray; async::Bool = false)
    n = length(src)
    context!(context(src)) do
        GC.@preserve src dst begin
            unsafe_copyto!(pointer(dst, 1), pointer(src, 1), n; async)
        end
    end
    return dst
end

@inline AC.convert_to_device(::CUDAGPU, args) = CUDA.cudaconvert(args)
@inline AC.convert_to_device(::CUDAGPU, args::Tuple) = map(CUDA.cudaconvert, args)

BC.validate_boundary_condition_architecture(::CuArray, ::AC.GPU, bc, side) = nothing

BC.validate_boundary_condition_architecture(::CuArray, ::AC.CPU, bc, side) =
    throw(ArgumentError("$side $bc must use `Array` rather than `CuArray` on CPU architectures!"))

function SO.plan_forward_transform(A::CuArray, ::Union{GD.BoundaryTopology, GD.Periodic}, dims, planner_flag)
    length(dims) == 0 && return nothing
    return cuFFT.plan_fft!(A, dims)
end

FD.set!(v::FD.Field, a::CuArray) = FD.set_to_array!(v, a)
FD.set!(v::DC.DistributedField, a::CuArray) = FD.set_to_array!(v, a)
FD.set!(v::MR.MultiRegionField, a::CuArray) = apply_regionally!(FD.set!, v, a)

function SO.plan_backward_transform(A::CuArray, ::Union{GD.BoundaryTopology, GD.Periodic}, dims, planner_flag)
    length(dims) == 0 && return nothing
    return cuFFT.plan_ifft!(A, dims)
end

# CUDA version, the indices are passed implicitly
# You must not use KA here as this code is executed in another scope
CUDA.@device_override @inline function KernelAbstractions.__validindex(ctx::MappedCompilerMetadata)
    if __dynamic_checkbounds(ctx)
        index = @inbounds linear_expand(__iterspace(ctx), CUDA.blockIdx().x, CUDA.threadIdx().x)
        return index ≤ __linear_ndrange(ctx)
    else
        return true
    end
end

@inline UT.sync_device!(::CuDevice)      = CUDA.synchronize()
@inline UT.sync_device!(::CUDAGPU)       = CUDA.synchronize()
@inline UT.sync_device!(::CUDABackend)   = CUDA.synchronize()

# MPI needs the event's context bound to the thread that posts (for CUDA IPC)
struct ContextEvent
    event :: CUDA.CuEvent
    context :: CUDA.CuContext
end

DC.new_event(::CUDAGPU) = ContextEvent(CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING), CUDA.context())
DC.record_event!(event::ContextEvent, ::CUDAGPU) = CUDA.record(event.event, CUDA.stream())
DC.bind_thread_to_device!(event::ContextEvent) = CUDA.activate(event.context)

# Same as `CUDA.isdone`, without the allocation of its GC-safe ccall: the progress worker polls this in a loop,
# and `cuEventQuery` never blocks. The driver bindings live in `CUDA` on CUDA.jl v5 and in `CUDACore` on v6.
const CUDADriver = parentmodule(CUDA.isdone)

function DC.event_done(event::ContextEvent)
    result = ccall((:cuEventQuery, CUDADriver.libcuda), CUDADriver.CUresult, (CUDADriver.CUevent,), event.event)
    result == CUDADriver.ERROR_NOT_READY && return false
    result == CUDADriver.SUCCESS && return true
    return CUDADriver.throw_api_error(result)
end

# Use faster versions of `newton_div` on Nvidia GPUs
CUDA.@device_override UT.newton_div(::Type{UT.BackendOptimizedDivision}, a, b) = a * fast_inv_cuda(b)

function fast_inv_cuda(a::Float64)
    # Get the approximate reciprocal
    # https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-rcp-approx-ftz-f64
    # This instruction chops off last 32bits of mantissa and computes inverse
    # while treating all subnormal numbers as 0.0
    # If reciprocal would be subnormal, underflows to 0.0
    # 32 least significant bits of the result are filled with 0s
    inv_a = ccall("llvm.nvvm.rcp.approx.ftz.d", llvmcall, Float64, (Float64,), a)

    # Approximate the missing 32bits of mantissa with a single cubic iteration
    e = fma(inv_a, -a, 1.0)
    e = fma(e, e, e)
    inv_a = fma(e, inv_a, inv_a)
    return inv_a
end

function fast_inv_cuda(a::Float32)
    # This instruction just computes reciprocal flushing subnormals to 0.0
    # Hence for subnormal inputs it returns Inf
    # For large number whose reciprocal is subnormal it underflows to 0.0
    inv_a = ccall("llvm.nvvm.rcp.approx.ftz.f", llvmcall, Float32, (Float32,), a)
    return inv_a
end

# Other number types (e.g. BFloat16) have no approximate reciprocal instruction
fast_inv_cuda(a) = inv(a)

#####
##### L2 cache persistence and sm_80+ eviction-hint table loads
#####

@inline l2_persistence_span(data::CUDA.DenseCuArray) = (reinterpret(CuPtr{Cvoid}, pointer(data)), sizeof(data))
@inline l2_persistence_span(data::AbstractOffsetArray) = l2_persistence_span(parent(data))
@inline l2_persistence_span(data::UT.TabulatedFunction) = l2_persistence_span(data.table)
@inline l2_persistence_span(::Any) = (CuPtr{Cvoid}(0), 0)

@inline function l2_persistence_span(data::Tuple)
    low = UInt(0)
    high = UInt(0)
    total = UInt(0)
    contiguous = true
    largest_pointer = CuPtr{Cvoid}(0)
    largest_bytes = 0
    for item in data
        pointer_address, byte_count = l2_persistence_span(item)
        if byte_count > 0
            address = UInt(pointer_address)
            bytes = UInt(byte_count)
            end_address = address + bytes
            if total == 0
                low = address
                high = end_address
            elseif address == high && end_address >= address
                high = end_address
            elseif end_address == low && end_address >= address
                low = address
            else
                contiguous = false
            end
            total += bytes
            if byte_count > largest_bytes
                largest_pointer = pointer_address
                largest_bytes = byte_count
            end
        end
    end
    total == 0 && return (CuPtr{Cvoid}(0), 0)
    if contiguous && (high - low == total) && total <= UInt(typemax(Int))
        return (CuPtr{Cvoid}(low), Int(total))
    end
    return (largest_pointer, largest_bytes)
end

function ensure_persisting_l2_cache_size!(device, target_bytes::Int)
    maximum_persisting = Int(CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE))
    maximum_persisting == 0 && return 0
    desired_bytes = min(target_bytes, maximum_persisting)
    capture_status = Ref{CUDADriver.CUstreamCaptureStatus}()
    CUDADriver.cuStreamIsCapturing(CUDA.stream(), capture_status)
    capture_status[] != CUDADriver.CU_STREAM_CAPTURE_STATUS_NONE && return desired_bytes
    current_bytes = CUDA.limit(CUDA.LIMIT_PERSISTING_L2_CACHE_SIZE)
    if current_bytes < desired_bytes
        CUDA.limit!(CUDA.LIMIT_PERSISTING_L2_CACHE_SIZE, Csize_t(desired_bytes))
    end
    return desired_bytes
end

@static if !isdefined(CUDA, :with_l2_access_policy)
    @inline function set_driver_access_policy_window!(cuda_stream, window::CUDADriver.CUaccessPolicyWindow)
        attribute = Ref{CUDADriver.CUstreamAttrValue}(CUDADriver.CUstreamAttrValue(ntuple(_ -> 0x00, Val(64))))
        GC.@preserve attribute begin
            attribute_pointer = Base.unsafe_convert(Ptr{CUDADriver.CUstreamAttrValue}, attribute)
            attribute_pointer.accessPolicyWindow = window
            CUDADriver.cuStreamSetAttribute(cuda_stream, CUDADriver.CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, attribute)
        end
        return nothing
    end

    function with_driver_l2_access_policy(f::F, base_pointer::CuPtr{Cvoid}, window_bytes::Int, hit_ratio::Float32, cuda_stream) where F
        window = CUDADriver.CUaccessPolicyWindow(
            Ptr{Cvoid}(UInt(base_pointer)),
            Csize_t(window_bytes),
            Cfloat(hit_ratio),
            CUDADriver.CU_ACCESS_PROPERTY_PERSISTING,
            CUDADriver.CU_ACCESS_PROPERTY_NORMAL,
        )
        reset_window = CUDADriver.CUaccessPolicyWindow(
            C_NULL,
            Csize_t(0),
            Cfloat(zero(Float32)),
            CUDADriver.CU_ACCESS_PROPERTY_NORMAL,
            CUDADriver.CU_ACCESS_PROPERTY_NORMAL,
        )
        set_driver_access_policy_window!(cuda_stream, window)
        try
            return f()
        finally
            set_driver_access_policy_window!(cuda_stream, reset_window)
        end
    end
end

function UT.with_l2_persistence(f::F, ::Union{CUDAGPU, Distributed{<:CUDAGPU}}, data; hit_ratio = one(Float32)) where F
    @static if isdefined(CUDA, :with_l2_access_policy)
        base_pointer, byte_count = l2_persistence_span(data)
        window_bytes = min(byte_count, CUDA.max_access_policy_window_size())
        window_bytes > 0 && ensure_persisting_l2_cache_size!(CUDA.device(), window_bytes) == 0 && (window_bytes = 0)
        return GC.@preserve data CUDA.with_l2_access_policy(f, base_pointer, window_bytes; hit_ratio)
    else
        ratio = UT.validate_l2_hit_ratio(hit_ratio)
        device = CUDA.device()
        CUDA.capability(device) < v"8.0" && return f()

        base_pointer, byte_count = l2_persistence_span(data)
        byte_count == 0 && return f()

        maximum_window = Int(CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE))
        window_bytes = min(byte_count, maximum_window)
        (window_bytes == 0 || ensure_persisting_l2_cache_size!(device, window_bytes) == 0) && return f()

        return GC.@preserve data with_driver_l2_access_policy(f, base_pointer, window_bytes, ratio, CUDA.stream())
    end
end

@inline function UT.table_load(table::CuDeviceArray{T, N, CUDA.AS.Global}, indices::Vararg{Integer, N}) where {T, N}
    if isbitstype(T)
        linear_index = @inbounds LinearIndices(table)[indices...]
        return table_evict_last_load(pointer(table), linear_index, Val(Base.datatype_alignment(T)))
    end
    return @inbounds table[indices...]
end

@static if isdefined(CUDA, :unsafe_cached_load_evict_last)
    @inline table_evict_last_load(pointer_address, index, alignment::Val) = CUDA.unsafe_cached_load_evict_last(pointer_address, index, alignment)
else
    @inline function has_l2_eviction_hints()
        capability = CUDA.compute_capability()
        ptx = CUDA.ptx_isa_version()
        return (capability.major >= 0x00000008) &
               ((ptx.major > 0x00000007) | ((ptx.major == 0x00000007) & (ptx.minor >= 0x00000004)))
    end

    @inline function l2_evict_last_policy()
        return Base.llvmcall(
            ("""define i64 @entry() #0 {
                    %p = call i64 asm "createpolicy.fractional.L2::evict_last.b64 \$0, 1.0;", "=l"() #1
                    ret i64 %p
                }
                attributes #0 = { alwaysinline readnone nounwind }
                attributes #1 = { readnone nounwind }""", "entry"),
            UInt64, Tuple{})
    end

    @inline function table_evict_last_load(pointer_address::Core.LLVMPtr{Float32, CUDA.AS.Global}, index::Integer, alignment::Val)
        if has_l2_eviction_hints()
            address = UInt64(UInt(pointer_address + (Int(index) - 1) * sizeof(Float32)))
            bits = Base.llvmcall(
                """%v = call i32 asm "ld.global.nc.L2::cache_hint.b32 \$0, [\$1], \$2;", "=r,l,l"(i64 %0, i64 %1)
                   ret i32 %v""", UInt32, Tuple{UInt64, UInt64}, address, l2_evict_last_policy())
            return reinterpret(Float32, bits)
        end
        return CUDA.unsafe_cached_load(pointer_address, index, alignment)
    end

    @inline function table_evict_last_load(pointer_address::Core.LLVMPtr{Float64, CUDA.AS.Global}, index::Integer, alignment::Val)
        if has_l2_eviction_hints()
            address = UInt64(UInt(pointer_address + (Int(index) - 1) * sizeof(Float64)))
            bits = Base.llvmcall(
                """%v = call i64 asm "ld.global.nc.L2::cache_hint.b64 \$0, [\$1], \$2;", "=l,l,l"(i64 %0, i64 %1)
                   ret i64 %v""", UInt64, Tuple{UInt64, UInt64}, address, l2_evict_last_policy())
            return reinterpret(Float64, bits)
        end
        return CUDA.unsafe_cached_load(pointer_address, index, alignment)
    end

    @inline table_evict_last_load(pointer_address, index, alignment::Val) = CUDA.unsafe_cached_load(pointer_address, index, alignment)
end

end # module OceananigansCUDAExt
