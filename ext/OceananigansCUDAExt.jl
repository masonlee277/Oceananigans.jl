module OceananigansCUDAExt

using Adapt: Adapt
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
using SparseArrays: SparseMatrixCSC

using Oceananigans.Advection: Advection as AD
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

# Device array storing only a pointer; dimensions live in the type parameter S.
struct StaticDeviceArray{T, N, S, AS} <: DenseArray{T, N}
    ptr :: Core.LLVMPtr{T, AS}
end

StaticDeviceArray{T, N, S}(ptr::Core.LLVMPtr{T, AS}) where {T, N, S, AS} = StaticDeviceArray{T, N, S, AS}(ptr)

AC.architecture(::StaticDeviceArray) = CUDAGPU()
AC.architecture(::Type{StaticDeviceArray}) = CUDAGPU()

Base.size(::StaticDeviceArray{T, N, S}) where {T, N, S} = S
Base.IndexStyle(::Type{<:StaticDeviceArray}) = IndexLinear()
Base.elsize(::Type{<:StaticDeviceArray{T}}) where {T} = aligned_sizeof(T)
Base.pointer(a::StaticDeviceArray) = a.ptr
@inline Base.pointer(a::StaticDeviceArray{T}, i::Integer) where {T} = a.ptr + (Int(i) - 1) * aligned_sizeof(T)
Base.unsafe_convert(::Type{Core.LLVMPtr{T, AS}}, a::StaticDeviceArray{T, <:Any, <:Any, AS}) where {T, AS} = a.ptr
Base.show(io::IO, a::StaticDeviceArray{T, N, S}) where {T, N, S} = print(io, join(S, '×'), " StaticDeviceArray{", T, "} at ", repr(UInt(a.ptr)))
Base.show(io::IO, ::MIME"text/plain", a::StaticDeviceArray) = show(io, a)

@generated aligned_sizeof(::Type{T}) where {T} = Base.aligned_sizeof(T)
@generated datatype_alignment(::Type{T}) where {T} = :(Val($(Base.datatype_alignment(T))))

static_arrayref(::StaticDeviceArray, ::Integer) = error("StaticDeviceArray indexing is only supported on CUDA GPUs")
static_arrayset(::StaticDeviceArray, _, ::Integer) = error("StaticDeviceArray indexing is only supported on CUDA GPUs")

CUDA.@device_override @inline static_arrayref(a::StaticDeviceArray{T}, i::Integer) where {T} = Base.unsafe_load(a.ptr, i, datatype_alignment(T))

CUDA.@device_override @inline function static_arrayset(a::StaticDeviceArray{T}, v::T, i::Integer) where {T}
    Base.unsafe_store!(a.ptr, v, i, datatype_alignment(T))
    return a
end

Base.@propagate_inbounds function Base.getindex(a::StaticDeviceArray, i::Integer)
    @boundscheck ((one(i) <= i) & (i <= length(a))) || Base.throw_boundserror(a, i)
    return static_arrayref(a, i)
end

Base.@propagate_inbounds function Base.setindex!(a::StaticDeviceArray{T}, v, i::Integer) where {T}
    @boundscheck ((one(i) <= i) & (i <= length(a))) || Base.throw_boundserror(a, i)
    return static_arrayset(a, convert(T, v)::T, i)
end

function Adapt.adapt_structure(to::CUDA.KernelAdaptor, a::UT.StaticStridesOffsetArray{T, N, S}) where {T, N, S}
    p = Adapt.adapt(to, parent(a))
    p = (p isa CuDeviceArray{T, N} && isbitstype(T)) ? StaticDeviceArray{T, N, S}(p.ptr) : p
    return UT.rewrap(a, p)
end

if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :alias_pointer_offset)
    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:StaticDeviceArray{<:Any, <:Any, <:Any, CUDA.AS.Global}}) = 0
    @inline function CUDA.CUDACore.alias_extent(a::StaticDeviceArray{T, N, S, CUDA.AS.Global}) where {T, N, S}
        start = UInt(a.ptr)
        return start, start + UInt(prod(S) * aligned_sizeof(T))
    end
end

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

@inline adapt_cuda(to, arg) = Adapt.adapt(to, arg)
@inline @generated adapt_cuda(to, args::Tuple) = :(($([:(adapt_cuda(to, getfield(args, $i))) for i in 1:fieldcount(args)]...),))
@inline @generated adapt_cuda(to, args::NamedTuple{names}) where names = :(NamedTuple{names}(($([:(adapt_cuda(to, getfield(args, $i))) for i in 1:length(names)]...),)))

@inline AC.convert_to_device(::CUDAGPU, args) = adapt_cuda(CUDA.KernelAdaptor(), args)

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

AD._advection_workgroup(::CUDAGPU) = Val((32, 4))

const HAS_CUDA_MAXREGS  = hasfield(CUDABackend, :maxregs)
const HAS_CUDA_FASTMATH = hasfield(CUDABackend, :fastmath)
const HAS_CUDA_RDC      = hasfield(CUDABackend, :rdc)

if HAS_CUDA_MAXREGS
    @inline function UT.with_kernel_hints(dev::CUDABackend;
                                          always_inline = nothing,
                                          fastmath = nothing,
                                          maxregs = nothing)
        UT.validate_maxregs(maxregs)
        always_inline === nothing && fastmath === nothing && maxregs === nothing && return dev
        inline = something(always_inline, dev.always_inline)
        resolved_fastmath = something(fastmath, dev.fastmath)
        resolved_maxregs = maxregs === nothing ? dev.maxregs : Int(maxregs)
        @static if HAS_CUDA_RDC
            return CUDABackend(; prefer_blocks = dev.prefer_blocks, always_inline = inline,
                                 fastmath = resolved_fastmath, rdc = dev.rdc, maxregs = resolved_maxregs)
        else
            return CUDABackend(; prefer_blocks = dev.prefer_blocks, always_inline = inline,
                                 fastmath = resolved_fastmath, maxregs = resolved_maxregs)
        end
    end
else
    using Adapt: Adapt
    using KernelAbstractions.NDIteration: NDIteration

    const CUDABackendSupertype = supertype(CUDABackend)

    struct CUDACompileHintBackend{M <: Union{Nothing, Int}} <: CUDABackendSupertype
        backend :: CUDABackend
        fastmath :: Bool
        maxregs :: M
    end

    @inline UT.sync_device!(dev::CUDACompileHintBackend) = UT.sync_device!(dev.backend)
    @inline KernelAbstractions.synchronize(dev::CUDACompileHintBackend) = KernelAbstractions.synchronize(dev.backend)
    @inline KernelAbstractions.functional(dev::CUDACompileHintBackend) = KernelAbstractions.functional(dev.backend)
    @inline KernelAbstractions.allocate(dev::CUDACompileHintBackend, ::Type{T}, dims::Tuple; unified::Bool = false) where T = KernelAbstractions.allocate(dev.backend, T, dims; unified)
    @inline KernelAbstractions.ndevices(dev::CUDACompileHintBackend) = KernelAbstractions.ndevices(dev.backend)
    @inline KernelAbstractions.device(dev::CUDACompileHintBackend) = KernelAbstractions.device(dev.backend)
    @inline KernelAbstractions.device!(dev::CUDACompileHintBackend, id::Int) = KernelAbstractions.device!(dev.backend, id)
    @inline KernelAbstractions.copyto!(dev::CUDACompileHintBackend, dst, src) = KernelAbstractions.copyto!(dev.backend, dst, src)
    @inline KernelAbstractions.argconvert(::KernelAbstractions.Kernel{<:CUDACompileHintBackend}, arg) = CUDA.cudaconvert(arg)
    @inline Adapt.adapt_storage(dev::CUDACompileHintBackend, a::AbstractArray) = Adapt.adapt_storage(dev.backend, a)

    @inline function UT.with_kernel_hints(dev::CUDABackend;
                                          always_inline = nothing,
                                          fastmath = nothing,
                                          maxregs = nothing)
        UT.validate_maxregs(maxregs)
        always_inline === nothing && fastmath === nothing && maxregs === nothing && return dev
        inline = something(always_inline, dev.always_inline)
        default_fastmath = @static HAS_CUDA_FASTMATH ? dev.fastmath : (Base.JLOptions().fast_math == 1)
        resolved_fastmath = something(fastmath, default_fastmath)
        base = @static if HAS_CUDA_RDC
            CUDABackend(; prefer_blocks = dev.prefer_blocks, always_inline = inline, fastmath = resolved_fastmath, rdc = dev.rdc)
        elseif HAS_CUDA_FASTMATH
            CUDABackend(; prefer_blocks = dev.prefer_blocks, always_inline = inline, fastmath = resolved_fastmath)
        else
            CUDABackend(; prefer_blocks = dev.prefer_blocks, always_inline = inline)
        end
        if maxregs === nothing
            return (fastmath === nothing || HAS_CUDA_FASTMATH) ? base : CUDACompileHintBackend(base, resolved_fastmath, nothing)
        else
            return CUDACompileHintBackend(base, resolved_fastmath, Int(maxregs))
        end
    end

    @inline function UT.with_kernel_hints(dev::CUDACompileHintBackend;
                                          always_inline = nothing,
                                          fastmath = nothing,
                                          maxregs = nothing)
        UT.validate_maxregs(maxregs)
        always_inline === nothing && fastmath === nothing && maxregs === nothing && return dev
        resolved_always_inline = something(always_inline, dev.backend.always_inline)
        resolved_fastmath = something(fastmath, dev.fastmath)
        if maxregs === nothing
            return UT.with_kernel_hints(dev.backend; always_inline = resolved_always_inline,
                                        fastmath = resolved_fastmath, maxregs = dev.maxregs)
        else
            return UT.with_kernel_hints(dev.backend; always_inline = resolved_always_inline,
                                        fastmath = resolved_fastmath, maxregs = Int(maxregs))
        end
    end

    @inline distribute_threads(threads, total, ::Tuple{}) = ()
    @inline function distribute_threads(threads, total, ndrange::Tuple)
        dim = min(div(threads, total), first(ndrange))
        return (dim, distribute_threads(threads, total * dim, Base.tail(ndrange))...)
    end

    function (obj::KernelAbstractions.Kernel{<:CUDACompileHintBackend})(args::Vararg{Any, N};
                                                                        ndrange = nothing,
                                                                        workgroupsize = nothing) where N
        hint = KernelAbstractions.backend(obj)
        kernel_function = getfield(obj, :f)
        base_kernel = KernelAbstractions.Kernel{CUDABackend, KernelAbstractions.workgroupsize(obj),
                                                KernelAbstractions.ndrange(obj), typeof(kernel_function)}(hint.backend, kernel_function)
        ndrange, workgroupsize, iterspace, _ = KernelAbstractions.launch_config(base_kernel, ndrange, workgroupsize)
        ctx = KernelAbstractions.mkcontext(base_kernel, ndrange, iterspace)
        maxthreads = KernelAbstractions.workgroupsize(obj) <: NDIteration.StaticSize ?
            prod(NDIteration.get(KernelAbstractions.workgroupsize(obj))) : nothing

        if KernelAbstractions.workgroupsize(obj) <: NDIteration.DynamicSize && workgroupsize === nothing
            prod(ndrange) == 0 && return nothing
            compiled = @static if HAS_CUDA_RDC
                CUDA.@cuda(launch = false, always_inline = hint.backend.always_inline,
                           fastmath = hint.fastmath, rdc = hint.backend.rdc,
                           maxthreads = maxthreads, maxregs = hint.maxregs, obj.f(ctx, args...))
            else
                CUDA.@cuda(launch = false, always_inline = hint.backend.always_inline,
                           fastmath = hint.fastmath, maxthreads = maxthreads,
                           maxregs = hint.maxregs, obj.f(ctx, args...))
            end
            config = CUDA.launch_configuration(compiled.fun; max_threads = prod(ndrange))
            if hint.backend.prefer_blocks
                threads = min(prod(ndrange), config.threads)
                blocks_count = max(cld(prod(ndrange), threads), config.blocks)
                threads = cld(prod(ndrange), blocks_count)
            else
                threads = config.threads
            end
            workgroupsize = distribute_threads(threads, 1, ndrange)
            iterspace, _ = KernelAbstractions.partition(base_kernel, ndrange, workgroupsize)
            ctx = KernelAbstractions.mkcontext(base_kernel, ndrange, iterspace)
        end

        blocks = length(NDIteration.blocks(iterspace))
        threads = length(NDIteration.workitems(iterspace))
        blocks == 0 && return nothing
        @static if HAS_CUDA_RDC
            CUDA.@cuda(threads = threads, blocks = blocks,
                       always_inline = hint.backend.always_inline, fastmath = hint.fastmath,
                       rdc = hint.backend.rdc, maxthreads = maxthreads, maxregs = hint.maxregs,
                       obj.f(ctx, args...))
        else
            CUDA.@cuda(threads = threads, blocks = blocks,
                       always_inline = hint.backend.always_inline, fastmath = hint.fastmath,
                       maxthreads = maxthreads, maxregs = hint.maxregs, obj.f(ctx, args...))
        end
        return nothing
    end
end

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

const GlobalDeviceArray{T, N} = Union{CuDeviceArray{T, N, CUDA.AS.Global}, StaticDeviceArray{T, N, <:Any, CUDA.AS.Global}}
const CachedTableScalar = Union{Float32, Float64, NTuple{4, Float64}}
const CachedTableVec128 = Union{NTuple{4, Float32}, NTuple{2, Float64}}
const CachedTableVec128Ptr = Union{Core.LLVMPtr{NTuple{4, VecElement{Float32}}, CUDA.AS.Global},
                                   Core.LLVMPtr{NTuple{2, VecElement{Float64}}, CUDA.AS.Global}}

# Single base pointer + immediate-offset read-only loads for scalar and packed lookup tables
@inline UT.table_base(A::GlobalDeviceArray{T, N}, base::Integer) where {T <: CachedTableScalar, N} = pointer(A, base)

# Pack NTuple{2, Float32} as UInt64 so unsafe_cached_load emits ld.global.nc.b64 instead of uncached v2.b32
@inline function UT.table_base(A::GlobalDeviceArray{NTuple{2, Float32}, N}, base::Integer) where N
    return reinterpret(Core.LLVMPtr{UInt64, CUDA.AS.Global}, pointer(A, base))
end

@inline function UT.table_base(A::GlobalDeviceArray{T, N}, base::Integer) where {T <: CachedTableVec128, N}
    return reinterpret(Core.LLVMPtr{NTuple{fieldcount(T), VecElement{eltype(T)}}, CUDA.AS.Global}, pointer(A, base))
end

@inline function UT.table_load(ptr::Core.LLVMPtr{T, CUDA.AS.Global}, offset::Integer) where {T <: Union{Float32, Float64}}
    return CUDA.unsafe_cached_load(ptr, Int(offset) + 1, Val(sizeof(T)))
end

@inline function UT.table_load(ptr::Core.LLVMPtr{UInt64, CUDA.AS.Global}, offset::Integer)
    bits = CUDA.unsafe_cached_load(ptr, Int(offset) + 1, Val(8))
    return (reinterpret(Float32, bits % UInt32), reinterpret(Float32, (bits >> 32) % UInt32))
end

@inline function UT.table_load(ptr::CachedTableVec128Ptr, offset::Integer)
    return map(x -> x.value, CUDA.unsafe_cached_load(ptr, Int(offset) + 1, Val(16)))
end

@inline function UT.table_load(ptr::Core.LLVMPtr{NTuple{4, Float64}, CUDA.AS.Global}, offset::Integer)
    p2 = reinterpret(Core.LLVMPtr{NTuple{2, VecElement{Float64}}, CUDA.AS.Global}, ptr)
    i = 2 * Int(offset)
    v₁ = CUDA.unsafe_cached_load(p2, i + 1, Val(16))
    v₂ = CUDA.unsafe_cached_load(p2, i + 2, Val(16))
    return (v₁[1].value, v₁[2].value, v₂[1].value, v₂[2].value)
end

#####
##### CUDA graph capture
#####

UT.supports_graphs(::CUDAGPU) = true
UT.is_capturing_graph(::CUDAGPU) = CUDA.is_capturing()
UT.graph_handle_type(::CUDAGPU) = CUDA.CuGraphExec

function is_cuda_capture_error(err)
    return err isa CUDA.CuError && err.code in (CUDA.ERROR_STREAM_CAPTURE_UNSUPPORTED,
                                                CUDA.ERROR_STREAM_CAPTURE_INVALIDATED,
                                                CUDA.ERROR_STREAM_CAPTURE_IMPLICIT)
end

function record_cuda_graph(f)
    user_error = Ref{Any}(nothing)
    graph = try
        CUDA.capture(; flags = CUDA.STREAM_CAPTURE_MODE_THREAD_LOCAL, throw_error = false) do
            try
                f()
            catch err
                is_cuda_capture_error(err) || (user_error[] = err)
                rethrow()
            end
            return nothing
        end
    catch err
        isnothing(user_error[]) && is_cuda_capture_error(err) && return nothing
        rethrow()
    end
    isnothing(user_error[]) || throw(user_error[])
    return graph
end

function UT.capture_graph(::CUDAGPU, f)
    graph = record_cuda_graph(f)
    return isnothing(graph) ? nothing : CUDA.instantiate(graph)
end

function UT.update_graph(::CUDAGPU, exec::CUDA.CuGraphExec, f)
    graph = record_cuda_graph(f)
    isnothing(graph) && return nothing
    updated = try
        CUDA.update(exec, graph; throw_error = false)
    catch err
        # CUDA.jl v6 calls checked cuGraphExecUpdate, throwing even when throw_error = false
        err isa CUDA.CuError && err.code == CUDA.ERROR_GRAPH_EXEC_UPDATE_FAILURE ? false : rethrow()
    end
    return updated ? exec : CUDA.instantiate(graph)
end

UT.launch_graph(::CUDAGPU, exec::CUDA.CuGraphExec) = (CUDA.launch(exec); nothing)

end # module OceananigansCUDAExt
