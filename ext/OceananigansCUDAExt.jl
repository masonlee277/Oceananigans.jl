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
using KernelAbstractions: KernelAbstractions, Kernel, backend, launch_config, mkcontext,
    workgroupsize, __iterspace, __dynamic_checkbounds
using KernelAbstractions.NDIteration: NDIteration, StaticSize
using SparseArrays: SparseMatrixCSC
using Statistics: median

using Oceananigans.Architectures: Architectures as AC
using Oceananigans.BoundaryConditions: BoundaryConditions as BC
using Oceananigans.DistributedComputations: DistributedComputations as DC, Distributed
using Oceananigans.Fields: Fields as FD
using Oceananigans.Grids: Grids as GD
using Oceananigans.MultiRegion: MultiRegion as MR
using Oceananigans.Solvers: Solvers as SO
using Oceananigans.Utils: Utils as UT, apply_regionally!, linear_expand, __linear_ndrange,
    MappedCompilerMetadata, MappedKernel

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
##### Opt-in CUDA kernel launch autotuner and replay
#####

const HAS_CUDA_FASTMATH = hasfield(CUDABackend, :fastmath)
const HAS_CUDA_KERNEL_CALL = isdefined(CUDA, :KernelCall) &&
                             isdefined(CUDA, :kernel_compile) &&
                             isdefined(CUDA, :kernel_launch)
const HostArray = isdefined(Base, :Memory) ? Union{Array, Base.Memory} : Array
const CUDA_REPLAY_MISS = UT.TunedLaunchConfig(0, 0, 0, 0)
const CUDA_CONFIG_CACHE = Dict{Tuple{UInt, UInt, UInt, Int, Int}, UT.TunedLaunchConfig}()
const CUDA_CONFIG_EPOCH = Ref{Int}(-1)

@inline backend_fastmath(device_backend::CUDABackend) =
    @static HAS_CUDA_FASTMATH ? device_backend.fastmath : (Base.JLOptions().fast_math == 1)

@inline @generated function argument_signature_id(arguments::A) where A <: Tuple
    expression = :($(objectid(A)))
    for (index, parameter) in enumerate(A.parameters)
        if !isconcretetype(parameter) || parameter <: Type
            expression = :(hash(objectid(Core.Typeof(arguments[$index])), $expression))
        end
    end
    return expression
end

@inline @generated function build_cuda_kernel_call(kernel_function, context, arguments::Tuple)
    argument_expressions = [:(arguments[$index]) for index in 1:fieldcount(arguments)]
    return :(CUDA.KernelCall(kernel_function, context, $(argument_expressions...)))
end

@inline function compile_cuda_kernel(kernel_function, context, arguments::Tuple,
                                     device_backend::CUDABackend, maxthreads::Int,
                                     maxregs::Int, min_blocks::Int)
    always_inline = device_backend.always_inline
    fastmath = backend_fastmath(device_backend)
    @static if HAS_CUDA_KERNEL_CALL
        call = build_cuda_kernel_call(kernel_function, context, arguments)
        host_kernel = if maxregs == 0 && min_blocks == 0
            CUDA.kernel_compile(call; always_inline, fastmath, maxthreads)
        else
            CUDA.kernel_compile(call; always_inline, fastmath, maxthreads,
                                maxregs = maxregs > 0 ? maxregs : nothing,
                                blocks_per_sm = min_blocks > 0 ? min_blocks : nothing)
        end
        return host_kernel, call
    else
        converted_context = CUDA.cudaconvert(context)
        converted_arguments = map(CUDA.cudaconvert, arguments)
        signature = Tuple{Core.Typeof(converted_context), map(Core.Typeof, converted_arguments)...}
        host_kernel = if maxregs == 0 && min_blocks == 0
            CUDA.cufunction(kernel_function, signature; always_inline, fastmath, maxthreads)
        else
            CUDA.cufunction(kernel_function, signature; always_inline, fastmath, maxthreads,
                            maxregs = maxregs > 0 ? maxregs : nothing,
                            blocks_per_sm = min_blocks > 0 ? min_blocks : nothing)
        end
        return host_kernel, context
    end
end

@inline function execute_cuda_kernel!(host_kernel, payload, kernel_arguments::Tuple,
                                      threads::Int, blocks::Int)
    @static if HAS_CUDA_KERNEL_CALL
        CUDA.kernel_launch(host_kernel, payload; threads, blocks)
    else
        host_kernel(payload, kernel_arguments...; threads, blocks)
    end
    return nothing
end

@inline function tuned_cuda_iterspace(loop::Kernel{CUDABackend}, ::StaticSize{W}) where W
    device_backend = backend(loop)
    raw_function = getfield(loop, :f)
    tuned_loop = Kernel{typeof(device_backend), StaticSize{W},
                        KernelAbstractions.ndrange(loop), typeof(raw_function)}(device_backend, raw_function)
    ndrange_value, _, iterspace, _ = launch_config(tuned_loop, nothing, nothing)
    tuned_context = mkcontext(tuned_loop, ndrange_value, iterspace)
    threads = length(NDIteration.workitems(iterspace))
    blocks = length(NDIteration.blocks(iterspace))
    return device_backend, tuned_loop.f, tuned_context, threads, blocks
end

@noinline function launch_tuned_cuda!(loop::Kernel{CUDABackend}, workgroup::StaticSize{W},
                                      maxregs::Int, min_blocks::Int,
                                      kernel_arguments::A) where {W, A <: Tuple}
    device_backend, kernel_function, tuned_context, threads, blocks = tuned_cuda_iterspace(loop, workgroup)
    blocks == 0 && return nothing
    host_kernel, payload = compile_cuda_kernel(kernel_function, tuned_context, kernel_arguments,
                                               device_backend, threads, maxregs, min_blocks)
    execute_cuda_kernel!(host_kernel, payload, kernel_arguments, threads, blocks)
    return nothing
end

@noinline function dispatch_tuned_workgroup!(::Val{1}, loop::Kernel{CUDABackend},
                                             config::UT.TunedLaunchConfig,
                                             kernel_arguments::A) where A <: Tuple
    wx = config.workgroup_x
    maxregs = config.maxregs
    min_blocks = config.min_blocks
    wx == 32  && return launch_tuned_cuda!(loop, StaticSize{(32,)}(),  maxregs, min_blocks, kernel_arguments)
    wx == 64  && return launch_tuned_cuda!(loop, StaticSize{(64,)}(),  maxregs, min_blocks, kernel_arguments)
    wx == 128 && return launch_tuned_cuda!(loop, StaticSize{(128,)}(), maxregs, min_blocks, kernel_arguments)
    wx == 256 && return launch_tuned_cuda!(loop, StaticSize{(256,)}(), maxregs, min_blocks, kernel_arguments)
    wx == 512 && return launch_tuned_cuda!(loop, StaticSize{(512,)}(), maxregs, min_blocks, kernel_arguments)
    return launch_tuned_cuda!(loop, StaticSize{(wx,)}(), maxregs, min_blocks, kernel_arguments)
end

@noinline function dispatch_tuned_workgroup!(::Val{2}, loop::Kernel{CUDABackend},
                                             config::UT.TunedLaunchConfig,
                                             kernel_arguments::A) where A <: Tuple
    wx = config.workgroup_x
    wy = config.workgroup_y
    maxregs = config.maxregs
    min_blocks = config.min_blocks
    wx == 16  && wy == 16 && return launch_tuned_cuda!(loop, StaticSize{(16, 16)}(), maxregs, min_blocks, kernel_arguments)
    wx == 32  && wy == 4  && return launch_tuned_cuda!(loop, StaticSize{(32, 4)}(),  maxregs, min_blocks, kernel_arguments)
    wx == 32  && wy == 8  && return launch_tuned_cuda!(loop, StaticSize{(32, 8)}(),  maxregs, min_blocks, kernel_arguments)
    wx == 64  && wy == 4  && return launch_tuned_cuda!(loop, StaticSize{(64, 4)}(),  maxregs, min_blocks, kernel_arguments)
    wx == 128 && wy == 2  && return launch_tuned_cuda!(loop, StaticSize{(128, 2)}(), maxregs, min_blocks, kernel_arguments)
    wx == 256 && wy == 1  && return launch_tuned_cuda!(loop, StaticSize{(256, 1)}(), maxregs, min_blocks, kernel_arguments)
    wx == 32  && wy == 16 && return launch_tuned_cuda!(loop, StaticSize{(32, 16)}(), maxregs, min_blocks, kernel_arguments)
    return launch_tuned_cuda!(loop, StaticSize{(wx, wy)}(), maxregs, min_blocks, kernel_arguments)
end

@noinline function dispatch_tuned_workgroup!(::Val, loop::Kernel{CUDABackend},
                                             config::UT.TunedLaunchConfig,
                                             kernel_arguments::A) where A <: Tuple
    workgroup = config.workgroup_y == 0 ? (config.workgroup_x,) : (config.workgroup_x, config.workgroup_y)
    return launch_tuned_cuda!(loop, StaticSize{workgroup}(), config.maxregs, config.min_blocks, kernel_arguments)
end

@noinline function compile_tuned_candidate(loop::Kernel{CUDABackend}, workgroup::StaticSize{W},
                                           maxregs::Int, min_blocks::Int,
                                           kernel_arguments::A) where {W, A <: Tuple}
    device_backend, kernel_function, tuned_context, threads, blocks = tuned_cuda_iterspace(loop, workgroup)
    blocks == 0 && return nothing
    compiled = try
        compile_cuda_kernel(kernel_function, tuned_context, kernel_arguments,
                            device_backend, threads, maxregs, min_blocks)
    catch error
        (error isa CUDA.CuError || error isa CUDA.InvalidIRError) || rethrow()
        return nothing
    end
    host_kernel, payload = compiled
    threads <= Int(CUDA.maxthreads(host_kernel)) || return nothing
    return (host_kernel, payload, threads, blocks, Int(CUDA.registers(host_kernel)))
end

function compile_cuda_candidate(@nospecialize(loop::Kernel{CUDABackend}), workgroup::Tuple,
                                maxregs::Int, min_blocks::Int,
                                @nospecialize(kernel_arguments::Tuple),
                                maximum_threads::Int, maximum_x::Int, maximum_y::Int)
    valid = if length(workgroup) == 1
        1 <= workgroup[1] <= min(maximum_threads, maximum_x)
    else
        1 <= workgroup[1] <= maximum_x &&
        1 <= workgroup[2] <= maximum_y &&
        workgroup[1] * workgroup[2] <= maximum_threads
    end
    valid || return nothing
    return compile_tuned_candidate(loop, StaticSize{workgroup}(), maxregs, min_blocks, kernel_arguments)
end

function collect_mutable_cuda_arrays!(arrays::Vector{CuArray}, seen_objects::Base.IdSet{Any},
                                      seen_storage::Set{Tuple{UInt, Int}}, @nospecialize(value))
    if isbitstype(typeof(value)) || value isa Union{Type, Module, Symbol, AbstractString}
        return nothing
    end
    value in seen_objects && return nothing
    push!(seen_objects, value)

    if value isa CuArray
        storage_key = (UInt(pointer(value)), sizeof(value))
        if !(storage_key in seen_storage)
            push!(seen_storage, storage_key)
            push!(arrays, value)
        end
        return nothing
    end

    if value isa HostArray
        if !isbitstype(eltype(value))
            for index in eachindex(value)
                if isassigned(value, index)
                    collect_mutable_cuda_arrays!(arrays, seen_objects, seen_storage, value[index])
                end
            end
        end
        return nothing
    end

    for field_index in 1:nfields(value)
        if isdefined(value, field_index)
            collect_mutable_cuda_arrays!(arrays, seen_objects, seen_storage, getfield(value, field_index))
        end
    end
    return nothing
end

function time_cuda_candidate!(@nospecialize(loop::Kernel{CUDABackend}), workgroup::Tuple,
                              maxregs::Int, min_blocks::Int,
                              @nospecialize(kernel_arguments::Tuple), limits::Tuple{Int, Int, Int},
                              start_event::CUDA.CuEvent, stop_event::CUDA.CuEvent,
                              mutable_arrays::Vector{CuArray}, snapshots::Vector{CuArray})
    compiled = compile_cuda_candidate(loop, workgroup, maxregs, min_blocks, kernel_arguments, limits...)
    compiled === nothing && return nothing
    host_kernel, payload, threads, blocks, registers = compiled
    config = UT.autotuner_config

    for _ in 1:config.warmup_launches
        isempty(snapshots) || foreach(copyto!, mutable_arrays, snapshots)
        execute_cuda_kernel!(host_kernel, payload, kernel_arguments, threads, blocks)
    end
    CUDA.synchronize()

    samples = Vector{Float64}(undef, config.timed_launches)
    for sample_index in 1:config.timed_launches
        isempty(snapshots) || foreach(copyto!, mutable_arrays, snapshots)
        CUDA.record(start_event)
        execute_cuda_kernel!(host_kernel, payload, kernel_arguments, threads, blocks)
        CUDA.record(stop_event)
        CUDA.synchronize(stop_event)
        samples[sample_index] = Float64(CUDA.elapsed(start_event, stop_event)) * 1_000_000
    end
    return (median(samples), threads, registers)
end

function sweep_cuda_candidates!(@nospecialize(kernel!), @nospecialize(loop::Kernel{CUDABackend}),
                                worksize_tuple::Tuple, @nospecialize(kernel_arguments::Tuple),
                                limits::Tuple{Int, Int, Int}, maximum_threads_per_multiprocessor::Int)
    if isdefined(CUDA, :is_capturing) && CUDA.is_capturing()
        throw(ArgumentError("Cannot autotune kernels while CUDA stream capture is active."))
    end

    config = UT.autotuner_config
    default_workgroup = NDIteration.get(workgroupsize(loop))
    workgroup_candidates = UT.valid_workgroup_candidates(worksize_tuple, default_workgroup, limits...,
                                                         config.candidates_2d, config.candidates_1d)

    mutable_arrays = CuArray[]
    collect_mutable_cuda_arrays!(mutable_arrays, Base.IdSet{Any}(), Set{Tuple{UInt, Int}}(), kernel_arguments)
    required_bytes = isempty(mutable_arrays) ? 0 : sum(sizeof, mutable_arrays)
    free_bytes, _ = CUDA.memory_info()
    if required_bytes > 0 && required_bytes >= div(free_bytes, 2)
        @warn string("Skipping launch autotuning for ", kernel!,
                     " because snapshotting mutable GPU arguments requires ",
                     required_bytes, " bytes (available: ", free_bytes, " bytes).")
        return nothing
    end
    snapshots = CuArray[copy(array) for array in mutable_arrays]

    start_event = CUDA.CuEvent()
    stop_event = CUDA.CuEvent()
    best_workgroup = first(workgroup_candidates)
    best_maxregs = 0
    best_min_blocks = 0
    best_microseconds = typemax(Float64)
    default_microseconds = typemax(Float64)
    best_threads = 0
    best_registers = 0
    candidates_tested = 0
    found_candidate = false

    try
        for (index, workgroup) in enumerate(workgroup_candidates)
            result = time_cuda_candidate!(loop, workgroup, 0, 0, kernel_arguments, limits,
                                          start_event, stop_event, mutable_arrays, snapshots)
            result === nothing && continue
            median_microseconds, threads, registers = result
            candidates_tested += 1
            if index == 1
                default_microseconds = median_microseconds
            end
            if median_microseconds < best_microseconds
                best_microseconds = median_microseconds
                best_workgroup = workgroup
                best_threads = threads
                best_registers = registers
                found_candidate = true
            end
        end

        uncapped_registers = best_registers
        if found_candidate && uncapped_registers > config.maxregs_register_threshold
            register_candidates = Tuple{Int, Int}[]
            for maxregs in config.maxregs_candidates
                if 0 < maxregs < uncapped_registers
                    push!(register_candidates, (maxregs, 0))
                end
            end
            for min_blocks in config.min_blocks_candidates
                if min_blocks > 0 && best_threads * min_blocks <= maximum_threads_per_multiprocessor
                    push!(register_candidates, (0, min_blocks))
                end
            end
            for (maxregs, min_blocks) in register_candidates
                result = time_cuda_candidate!(loop, best_workgroup, maxregs, min_blocks, kernel_arguments,
                                              limits, start_event, stop_event, mutable_arrays, snapshots)
                result === nothing && continue
                median_microseconds, _, registers = result
                candidates_tested += 1
                if median_microseconds < best_microseconds
                    best_microseconds = median_microseconds
                    best_maxregs = maxregs
                    best_min_blocks = min_blocks
                    best_registers = registers
                end
            end
        end
    finally
        if !isempty(snapshots)
            foreach(copyto!, mutable_arrays, snapshots)
            CUDA.synchronize()
            foreach(CUDA.unsafe_free!, snapshots)
        end
    end

    found_candidate || return nothing
    if default_microseconds == typemax(Float64)
        default_microseconds = best_microseconds
    end

    is_one_dimensional = length(worksize_tuple) == 1
    default_pair = is_one_dimensional ? (default_workgroup[1], 0) : (default_workgroup[1], default_workgroup[2])
    tuned_config = UT.TunedLaunchConfig(best_workgroup[1], is_one_dimensional ? 0 : best_workgroup[2],
                                        best_maxregs, best_min_blocks)
    measurement = (; default_workgroup = default_pair, default_microseconds,
                   tuned_microseconds = best_microseconds, registers = best_registers, candidates_tested)
    return tuned_config, measurement
end

function lookup_cuda_config(replay_key::Tuple{UInt, UInt, UInt, Int, Int})
    return Base.@lock UT.AUTOTUNE_LOCK begin
        if CUDA_CONFIG_EPOCH[] != UT.AUTOTUNE_CACHE_EPOCH[]
            empty!(CUDA_CONFIG_CACHE)
            CUDA_CONFIG_EPOCH[] = UT.AUTOTUNE_CACHE_EPOCH[]
        end
        get(CUDA_CONFIG_CACHE, replay_key, nothing)
    end
end

@noinline function resolve_cuda_autotune_config!(@nospecialize(grid), @nospecialize(kernel!),
                                                 @nospecialize(loop::Kernel{CUDABackend}),
                                                 @nospecialize(worksize),
                                                 @nospecialize(kernel_arguments::Tuple),
                                                 replay_key::Tuple{UInt, UInt, UInt, Int, Int})
    device = CUDA.device()
    capability = CUDA.capability(device)
    limits = (Int(CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)),
              Int(CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X)),
              Int(CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y)))
    device_backend = backend(loop)
    worksize_tuple = UT.autotune_worksize_tuple(worksize)
    kernel_key = UT.kernel_autotune_key(kernel!, grid, kernel_arguments;
                                        always_inline = device_backend.always_inline,
                                        fastmath = backend_fastmath(device_backend))
    cache_key = (String(CUDA.name(device)), string(capability.major, '.', capability.minor),
                 kernel_key, Int[worksize_tuple...])

    cached = Base.@lock UT.AUTOTUNE_LOCK get(UT.AUTOTUNE_CACHE, cache_key, nothing)
    if cached !== nothing
        workgroup = cached.workgroup_y == 0 ? (cached.workgroup_x,) : (cached.workgroup_x, cached.workgroup_y)
        compiled = compile_cuda_candidate(loop, workgroup, cached.maxregs, cached.min_blocks,
                                          kernel_arguments, limits...)
        if compiled !== nothing
            Base.@lock UT.AUTOTUNE_LOCK (CUDA_CONFIG_CACHE[replay_key] = cached)
            return cached
        end
    end

    if cached !== nothing || UT.autotune_mode() === :replay
        Base.@lock UT.AUTOTUNE_LOCK (CUDA_CONFIG_CACHE[replay_key] = CUDA_REPLAY_MISS)
        return nothing
    end

    maximum_threads_per_multiprocessor = Int(CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR))
    swept = sweep_cuda_candidates!(kernel!, loop, worksize_tuple, kernel_arguments, limits,
                                   maximum_threads_per_multiprocessor)
    if swept === nothing
        Base.@lock UT.AUTOTUNE_LOCK (CUDA_CONFIG_CACHE[replay_key] = CUDA_REPLAY_MISS)
        return nothing
    end
    tuned_config, measurement = swept
    Base.@lock UT.AUTOTUNE_LOCK begin
        UT.AUTOTUNE_CACHE[cache_key] = tuned_config
        UT.AUTOTUNE_MEASUREMENTS[cache_key] = measurement
        CUDA_CONFIG_CACHE[replay_key] = tuned_config
    end
    return tuned_config
end

@noinline function UT.autotune_or_replay_launch!(arch::CUDAGPU, grid, kernel!::F,
                                                 loop::L, worksize,
                                                 kernel_arguments::A) where {F, L <: Kernel{CUDABackend}, A <: Tuple}
    device_backend = backend(loop)
    map_length = loop isa MappedKernel ? length(loop.index_map) : 0
    backend_flags = Int(device_backend.always_inline) + 2 * Int(backend_fastmath(device_backend))
    signature_id = hash(objectid(eltype(grid)), argument_signature_id(kernel_arguments))
    replay_key = (objectid(L), signature_id, objectid(CUDA.device()), map_length, backend_flags)

    config = lookup_cuda_config(replay_key)
    if config === nothing
        config = resolve_cuda_autotune_config!(grid, kernel!, loop, worksize, kernel_arguments, replay_key)
    end
    if config !== nothing && config !== CUDA_REPLAY_MISS
        dispatch_tuned_workgroup!(Val(length(NDIteration.get(workgroupsize(loop)))), loop, config, kernel_arguments)
        return nothing
    end

    loop(AC.convert_to_device(arch, kernel_arguments)...)
    return nothing
end

end # module OceananigansCUDAExt
