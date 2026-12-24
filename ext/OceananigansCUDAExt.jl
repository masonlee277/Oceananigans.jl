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
using KernelAbstractions: KernelAbstractions, Kernel, backend, workgroupsize
using KernelAbstractions.NDIteration: NDIteration, StaticSize
using KernelInterface: KernelInterface
using OffsetArrays: AbstractOffsetArray, IdOffsetRange
using SparseArrays: SparseMatrixCSC
using Statistics: median

using Oceananigans.Advection: Advection as AD
using Oceananigans.Architectures: Architectures as AC
using Oceananigans.BoundaryConditions: BoundaryConditions as BC
using Oceananigans.DistributedComputations: DistributedComputations as DC, Distributed
using Oceananigans.Fields: Fields as FD
using Oceananigans.Grids: Grids as GD
using Oceananigans.MultiRegion: MultiRegion as MR
using Oceananigans.Operators: Axᶠᶜᶜ, Ayᶜᶠᶜ, Ax_qᶠᶜᶜ, Ay_qᶜᶠᶜ, Az_qᶜᶜᶠ, V⁻¹ᶜᶜᶜ, ℑyᵃᶠᵃ
using Oceananigans.Solvers: Solvers as SO
using Oceananigans.TimeSteppers: TimeSteppers
using Oceananigans.Utils: Utils as UT, AlignedPitchedDeviceArray, AlignedPitchedOffsetArray, AlignedPitchedParent3D,
    AlignedPitchedParent3DDev, AoS2ColumnBlockedDeviceArray, AoS2ColumnBlockedOffsetArray, AoSoA32zDeviceSliceArray,
    AoSoA32zDeviceTupleArray, AoSoA32zSliceArray, AoSoA32zTupleArray, ColumnBlockedDeviceArray,
    ColumnBlockedOffsetArray, ColumnBlockedParent3D, ColumnBlockedParent3DDev, HAS_KA_COARSENED_IDX, StaticDeviceArray,
    adapt_colblk_parent_dev_to_offset, adapt_parent_dev_to_offset, aligned_origin_000_elem, aligned_origin_111_elem, aligned_parent_index,
    aligned_sizeof, aosoa32z_base_index, apply_regionally!, assume_align_global, coarsened_byte_alignment,
    colblock_linear_index, datatype_alignment, device_view, launch!

const GPUVar = Union{CuArray, CuContext, CuPtr, Ptr}

function __init__()
    precompiling = ccall(:jl_generating_output, Cint, ()) == 1
    !precompiling && UT.switched_off("F116") && @eval warps_cover_rows() = false
    !precompiling && UT.switched_on("F148") && @eval fills_places() = true
    !precompiling && (UT.switched_off("F99") || UT.switched_off("F116") || GD.gpu_layout_mode() !== :aligned_pitched) &&
        @eval @inline UT.line_start(::CUDABackend) = nothing
    UT.name_accuracies!(UT.APPROXIMATE_MATH[])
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

# Sweeps with local scratch are measured on compute capability 7.5 only. Other GPUs keep the scratch in global memory until they are.
# The targets `sm_90a` and `sm_100a` accept more shared memory per block than the others, which end at the default limit.
function SO.local_scratch_size(::CUDAGPU)
    UT.switched_off("F11") && return 0
    capability = CUDA.capability(CUDA.device())
    capability == v"7.5" || UT.switched_on("F11") || return 0
    limit = capability in (v"9.0", v"10.0") ? CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN :
                                              CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK
    return Int(CUDA.attribute(CUDA.device(), limit))
end

# Timed on compute capability 9.0 only
SO.splits_scratch(::CUDAGPU) =
    !UT.switched_off("F137") && (CUDA.capability(CUDA.device()) == v"9.0" || UT.switched_on("F137"))

SO.tries_one_more_group(::CUDAGPU) = UT.switched_on("F140f")

# One array alone loads little for a level and needs few registers: 0.87 of the time with 8 levels. Timed on compute capability 9.0 only, and
# not for the sweeps that mark columns. Listing `F167a` in `AEOLUS_INFRA_DISABLE` turns it off.
SO.most_levels_per_block(::CUDAGPU, alone) = alone && CUDA.capability(CUDA.device()) == v"9.0" && !UT.switched_off("F167a") ? 8 : 4

# An experiment: listing `F218` in `AEOLUS_INFRA_ENABLE` lets a warp have at most 56 loads on their way
SO.most_open_loads(::CUDAGPU) = UT.switched_on("F218") && CUDA.capability(CUDA.device()) == v"9.0" ? 56 : nothing

# A processor of NVIDIA's chips since 2018 has four parts, with 512 registers for each of 32 lanes, and up to 16 warps each
function SO.groups_beside_each_other(::CUDAGPU, width, bytes, registers=0)
    memory = Int(CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)) # all that a processor has
    by_memory = memory ÷ (bytes + 1024) # the driver takes up to 1 KB of it for each group
    warps = 4 * min(16, 512 ÷ max(8, 8cld(registers, 8)))
    return min(by_memory, warps ÷ cld(width, 32))
end

UT.registers_of_kernel(loop!::Kernel{<:CUDABackend}, ndrange, launch_args) =
    (kernel = compiled_kernel(loop!, ndrange, launch_args); isnothing(kernel) ? nothing : Int(CUDA.registers(kernel)))

# As `launch_kernel` of KernelAbstractions, up to the launch
function compiled_kernel(loop!::Kernel{<:CUDABackend}, ndrange, launch_args)
    device_backend, sizes_loop = backend(loop!), KernelAbstractions.sizes_only(loop!)
    skip, ndrange, workgroup, iterspace = KernelAbstractions.launch_setup(sizes_loop, ndrange, nothing)
    skip && return nothing
    mode = KernelAbstractions.select_launch(sizes_loop, workgroup, iterspace, Val(1))
    context = KernelAbstractions.mkcontext(loop!, ndrange, iterspace, mode; subgroups=KernelAbstractions.kernel_subgroups(loop!))
    arguments, state = KernelAbstractions.convert_arguments_once(device_backend, launch_args)
    try
        arguments = KernelAbstractions.apply_constargs(loop!.f(KernelAbstractions.ConstArgs(), arguments...), arguments)
        context = KernelAbstractions.convert_arg_with_state(device_backend, context, state)
        types = KernelAbstractions.converted_argument_types(context, arguments)
        range = something(ndrange, KernelAbstractions.static_ndrange(loop!))
        covered = KernelAbstractions.skip_bounds_check(device_backend) &&
                  first(KernelAbstractions.expect_coverage(device_backend, mode, range, iterspace, false, Val(1)))
        kernel = KernelAbstractions.kernel_function_converted(device_backend, loop!.f, covered ? KernelAbstractions.without_bounds_check(types) : types,
                                                              types, context, arguments; KernelAbstractions.compiler_options(loop!)...)
        return kernel.kern.kernel
    finally
        KernelAbstractions.release_converted_state(device_backend, state)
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

AC.architecture(::StaticDeviceArray) = CUDAGPU()
AC.architecture(::Type{StaticDeviceArray}) = CUDAGPU()

CUDA.@device_override @inline UT.static_arrayref(a::StaticDeviceArray{T}, i::Integer) where {T} = Base.unsafe_load(a.ptr, i, datatype_alignment(T))

CUDA.@device_override @inline function UT.static_arrayset(a::StaticDeviceArray{T}, v::T, i::Integer) where {T}
    Base.unsafe_store!(a.ptr, v, i, datatype_alignment(T))
    return a
end

Adapt.adapt_structure(to::CUDA.KernelAdaptor, a::UT.StaticStridesOffsetArray{T, N, S, O, <:UT.CoWPointerSwapArray}) where {T, N, S, O} =
    Adapt.adapt_structure(to, UT.rewrap(a, UT.active_data(parent(a))))

function Adapt.adapt_structure(to::CUDA.KernelAdaptor, a::UT.StaticStridesOffsetArray{T, N, S, O}) where {T, N, S, O}
    canonical_arrays_enabled() && parent(a) isa PitchedOrBlockedParent{T, S} && return canonical_leaf(to, a, parent(a))
    p = Adapt.adapt(to, parent(a))
    canonical_arrays_enabled() && p isa CuDeviceArray{T, N} && isbitstype(T) && return canonical_leaf(to, a, p)
    if p isa CuDeviceArray{T, N} && isbitstype(T)
        return UT.rewrap(a, StaticDeviceArray{T, N, S}(p.ptr))
    elseif N == 3 && p isa AlignedPitchedParent3DDev{T, S, <:Any, O}
        return adapt_parent_dev_to_offset(p)
    elseif N == 3 && p isa ColumnBlockedParent3DDev{T, <:Any, S}
        return adapt_colblk_parent_dev_to_offset(p, Val(O))
    end
    return UT.rewrap(a, p)
end

if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :alias_pointer_offset)
    @inline CUDA.CUDACore.alias_pointer_offset(::Type{<:StaticDeviceArray{<:Any, <:Any, <:Any, CUDA.AS.Global}}) = 0
    @inline function CUDA.CUDACore.alias_extent(a::StaticDeviceArray{T, N, S, CUDA.AS.Global}) where {T, N, S}
        start = UInt(a.ptr)
        return start, start + UInt(prod(S) * aligned_sizeof(T))
    end
end

# Parameters of a scheme have the same values in all launches, so kernels are compiled for them (where the compiler has the pass for it)
@static if isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :constant_numbers)
    CUDA.CUDACore.constant_numbers(T::Type) = UT.keeps_its_numbers(T)
    CUDA.CUDACore.constant_integers(::Type{<:UT.KeptNumbers}) = true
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

@inline UT.sync_device!(::CuDevice)      = CUDA.synchronize()
@inline UT.sync_device!(::CUDAGPU)       = CUDA.synchronize()
@inline UT.sync_device!(::CUDABackend)   = CUDA.synchronize()

AD._advection_workgroup(::CUDAGPU) = Val((32, 4))

# The 32 threads of a warp are neighbors in x, so that a load reads one cache line of an array and not halves of two.
# Listing `F116` in the environment variable `AEOLUS_INFRA_DISABLE` when Julia starts turns it off.
warps_cover_rows() = true

# Groups `width` wide may leave up to 3 % more threads without a cell than groups of 16 do
fits_rows(width, Wx) = width * cld(Wx, width) <= 1.03 * 16 * cld(Wx, 16)

# (recursive, so that the workgroup of a launch is inferred)
@inline widest_rows(::Tuple{}, Wx) = 16
@inline widest_rows(widths, Wx) = fits_rows(first(widths), Wx) ? first(widths) : widest_rows(Base.tail(widths), Wx)

function row_workgroup(widths, Wx, Wy, Wz...)
    square = UT.heuristic_workgroup(Wx, Wy, Wz...)
    warps_cover_rows() && square == (16, 16) || return square
    width = widest_rows(widths, Wx)
    return (width, 256 ÷ width)
end

row_workgroup(widths, Wx) = UT.heuristic_workgroup(Wx)

# The place of a warp is free again only when all warps of its group have ended, so in groups of 8 warps some places are always empty.
# Groups of two rows fill them. Listing `F148` in the environment variable `AEOLUS_INFRA_ENABLE` when Julia starts turns that on.
# A kernel whose groups go up the columns keeps its 8 rows: it runs for long, and its rows share what they load on each level.
fills_places() = false
const CellGroups = Union{StaticSize{(32, 8)}, StaticSize{(16, 16)}}

@inline UT.choose_group_rows(loop!::Kernel{<:CUDABackend, <:CellGroups}, worksize::StaticSize, device_args, ndrange_of) =
    fills_places() && length(NDIteration.get(worksize)) == 3 ? with_small_groups(loop!, worksize, device_args, ndrange_of) : loop!

function with_small_groups(loop!::Kernel{B, StaticSize{S}, N, F}, worksize, device_args, ndrange_of) where {B, S, N, F}
    small_loop! = Kernel{B, StaticSize{(S[1], 64 ÷ S[1])}, N, F}(backend(loop!), loop!.f)
    launch_args = map(arg -> UT.specialize_for_launch(arg, KernelAbstractions.workgroupsize(small_loop!), worksize), device_args)
    kernel = compiled_kernel(small_loop!, ndrange_of(small_loop!, worksize), launch_args)
    return isnothing(kernel) || goes_up_columns(kernel) ? loop! : small_loop!
end

goes_up_columns(kernel) = isdefined(CUDA.CUDACore, :GOES_UP_COLUMNS) && kernel.levels_in_use & CUDA.CUDACore.GOES_UP_COLUMNS != 0

@inline UT.workgroup_layout(::CUDABackend, grid_size) = StaticSize(row_workgroup((32,), grid_size...))
@inline UT.workgroup_layout(::CUDABackend, grid_size, ::Val{:yz}) = StaticSize(UT.heuristic_workgroup(grid_size...))

# Aligned arrays begin a cache line with the first cell of the interior in each row (see `aligned_pitch_params`), and so do groups of threads
# in launches over halos. Listing `F99` or `F116` in `AEOLUS_INFRA_DISABLE` when Julia starts turns it off, and so do arrays of other layouts.
@inline UT.line_start(::CUDABackend) = Val(1)

# Threads that go up columns side by side read neighboring lines on every level. Those of a stencil share more in groups that are less flat.
@inline UT.workgroup_layout(::CUDABackend, grid_size, ::Val{:xy}) = StaticSize(row_workgroup((256, 128, 64, 32), grid_size...))

#####
##### Several kernels in one launch
#####

# The pass that reads the notes below, and refuses a joined kernel if threads would see each other. The package KernelPasses has it.
const CUDACore = isdefined(CUDA, :CUDACore) ? CUDA.CUDACore : CUDA
const GPUCompiler = CUDACore.GPUCompiler
const compiler_passes = isdefined(GPUCompiler, :registered_passes) ? GPUCompiler.registered_passes : Ref(())
UT.joins_launches(::CUDAGPU) = any(((; pass),) -> pass.name == "F120" && GPUCompiler.is_enabled(pass), compiler_passes[])
# (also a kernel that says how accurate it is, beside one for which its launch says it)
UT.refused_to_join(::CUDAGPU, err) = err isa Union{GPUCompiler.KernelError, GPUCompiler.InvalidIRError} ||
                                     isdefined(GPUCompiler, :AccuraciesNeeded) && err isa GPUCompiler.AccuraciesNeeded

@static isdefined(CUDACore, :device_type) && (UT.device_type(::CUDAGPU, T) = CUDACore.device_type(T))

# Comments in the assembly. They touch no memory, so that they are in no optimization's way
note(text, types, parameters) = ("""
    define void @entry($types) alwaysinline {
        call void asm sideeffect "$text", "$(isempty(types) ? "" : "r")"($parameters) readnone nounwind
        ret void
    }""", "entry")

@eval begin
    CUDA.@device_override @inline UT.note_position(position::Int32) =
        Base.llvmcall($(note("// joined launches", "i32", "i32 %0")), Cvoid, Tuple{Int32}, position)

    CUDA.@device_override @inline UT.note_other_cell() =
        Base.llvmcall($(note("// a cell of another thread", "", "")), Cvoid, Tuple{})

    CUDA.@device_override @inline UT.note_stored(stored::Bool) =
        Base.llvmcall($(note("// stored", "i32", "i32 %0")), Cvoid, Tuple{Int32}, stored % Int32)
end

#####
##### Kernels that divide in different ways as one
#####

@static if isdefined(CUDACore, :CUDAKernels) && isdefined(CUDACore.CUDAKernels, :joined_backend)
    function UT.join_backends(backends::CUDABackend...)
        allequal(backends) || GPUCompiler.is_enabled("F123") || return nothing
        joined = CUDACore.CUDAKernels.joined_backend(backends...)
        return isnothing(joined) ? nothing : (first(joined), map(Val, last(joined)))
    end

    CUDA.@device_override @inline UT.with_accuracy(f, accuracy::Val, args...) = GPUCompiler.with_math(f, accuracy, args...)
end

@static if isdefined(CUDACore, :name_accuracy!)
    CUDA.@device_override @inline UT.begin_accuracy(::UT.Accuracy{name}) where name = GPUCompiler.begin_calculation(Val(name))
    CUDA.@device_override @inline UT.end_accuracy() = GPUCompiler.end_calculation()

    function UT.name_accuracies!(approximate::Bool)
        accuracy(; prec_div = 2, math_diet = :none, shared_recip = :none) = GPUCompiler.MathOptions(prec_div, math_diet, shared_recip)
        name! = CUDACore.name_accuracy!
        name!(:exact, accuracy())
        name!(:approximate, approximate ? accuracy(prec_div = 0, math_diet = :sfu_diet_keep_pow) : accuracy(math_diet = :exact_0ulp); kernel = (; codegen = :nvvm))
        name!(:approximate_divisions, approximate ? accuracy(prec_div = 0) : accuracy(); kernel = (; codegen = :nvvm))
        # (with memory that a group shares, this code generator gives worse code)
        name!(:corrected_divisions, accuracy(shared_recip = :rcp_2nr_markstein_all); without_shared_memory = (; codegen = :llvmgpu, lsr = false))
        return nothing
    end
end

const HAS_CUDA_MAXREGS     = hasfield(CUDABackend, :maxregs)
const HAS_CUDA_FASTMATH    = hasfield(CUDABackend, :fastmath)
const HAS_CUDA_RDC         = hasfield(CUDABackend, :rdc)
const HAS_CUDA_CODEGEN     = hasfield(CUDABackend, :codegen)
const HAS_CUDA_CLUSTERSIZE = hasfield(CUDABackend, :clustersize)
const HAS_CUDA_OPTIONS     = hasfield(CUDABackend, :options)
const HAS_KA_LAUNCH_CONV   = isdefined(KernelAbstractions, :supports_launch_converted)
const HAS_KA_SKIP_BOUNDS   = isdefined(KernelAbstractions, :skip_bounds_check)
const HAS_KA_KERNEL_FN_AS  = isdefined(KernelAbstractions, :kernel_function_as)
const HAS_KA_EXPECTED_WG   = isdefined(KernelAbstractions, :expected_workgroupsize)
const HAS_CUDA_POLICY_HOOK = isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :KERNEL_POLICY_HOOK)

struct CUDACompileHintBackend{M <: Union{Nothing, Int}, G <: Union{Nothing, Symbol}, C <: Union{Nothing, Dims{3}}} <: KernelInterface.Backend
    backend :: CUDABackend
    fastmath :: Bool
    maxregs :: M
    codegen :: G
    clustersize :: C
end

@inline function rebuild_cuda_backend(dev::CUDABackend, inline::Bool, resolved_fastmath::Bool,
                                      resolved_maxregs, resolved_codegen, resolved_clustersize, options)
    kw = (; prefer_blocks = dev.prefer_blocks, always_inline = inline)
    @static if HAS_CUDA_FASTMATH
        kw = merge(kw, (; fastmath = resolved_fastmath))
    end
    @static if HAS_CUDA_RDC
        kw = merge(kw, (; rdc = dev.rdc))
    end
    @static if HAS_CUDA_MAXREGS
        kw = merge(kw, (; maxregs = resolved_maxregs))
    end
    @static if HAS_CUDA_CODEGEN
        kw = merge(kw, (; codegen = resolved_codegen))
    end
    @static if HAS_CUDA_CLUSTERSIZE
        kw = merge(kw, (; clustersize = resolved_clustersize))
    end
    @static if HAS_CUDA_OPTIONS
        kw = merge(dev.options, options, kw)
    end
    return CUDABackend(; kw...)
end

@inline function compile_hint_kwargs(dev::CUDACompileHintBackend)
    kw = (;)
    @static if !HAS_CUDA_FASTMATH
        kw = merge(kw, (; fastmath = dev.fastmath))
    end
    @static if !HAS_CUDA_MAXREGS
        dev.maxregs === nothing || (kw = merge(kw, (; maxregs = dev.maxregs)))
    end
    @static if !HAS_CUDA_CODEGEN
        dev.codegen === nothing || (kw = merge(kw, (; codegen = dev.codegen)))
    end
    @static if !HAS_CUDA_CLUSTERSIZE
        dev.clustersize === nothing || (kw = merge(kw, (; clustersize = dev.clustersize)))
    end
    return kw
end

@inline UT.sync_device!(dev::CUDACompileHintBackend) = UT.sync_device!(dev.backend)
@inline Adapt.adapt_storage(dev::CUDACompileHintBackend, a::AbstractArray) = Adapt.adapt_storage(dev.backend, a)
@inline KernelInterface.allocate(dev::CUDACompileHintBackend, ::Type{T}, dims::Tuple; unified::Bool = false) where T = KernelInterface.allocate(dev.backend, T, dims; unified)
@inline KernelInterface.synchronize(dev::CUDACompileHintBackend) = KernelInterface.synchronize(dev.backend)
@inline KernelInterface.functional(dev::CUDACompileHintBackend) = KernelInterface.functional(dev.backend)
@inline KernelInterface.ndevices(dev::CUDACompileHintBackend) = KernelInterface.ndevices(dev.backend)
@inline KernelInterface.device(dev::CUDACompileHintBackend) = KernelInterface.device(dev.backend)
@inline KernelInterface.device(dev::CUDACompileHintBackend, a::AbstractArray) = KernelInterface.device(dev.backend, a)
@inline KernelInterface.device!(dev::CUDACompileHintBackend, id::Int) = KernelInterface.device!(dev.backend, id)
@inline KernelInterface.copyto!(dev::CUDACompileHintBackend, dst, src) = KernelInterface.copyto!(dev.backend, dst, src)
@inline KernelInterface.pagelock!(dev::CUDACompileHintBackend, a) = KernelInterface.pagelock!(dev.backend, a)
@inline KernelInterface.argconvert(dev::CUDACompileHintBackend, arg) = KernelInterface.argconvert(dev.backend, arg)
@inline KernelInterface.record_event(dev::CUDACompileHintBackend) = KernelInterface.record_event(dev.backend)
@inline KernelInterface.wait_event(dev::CUDACompileHintBackend, ev) = KernelInterface.wait_event(dev.backend, ev)
@inline KernelInterface.wait_event(::CUDACompileHintBackend, ::Nothing) = nothing
@inline KernelInterface.priority!(dev::CUDACompileHintBackend, prio::Symbol) = KernelInterface.priority!(dev.backend, prio)
@inline KernelInterface.max_work_group_size(dev::CUDACompileHintBackend) = KernelInterface.max_work_group_size(dev.backend)
@inline KernelInterface.max_work_group_dims(dev::CUDACompileHintBackend) = KernelInterface.max_work_group_dims(dev.backend)
@inline KernelInterface.max_num_groups(dev::CUDACompileHintBackend) = KernelInterface.max_num_groups(dev.backend)
@inline KernelInterface.sub_group_size(dev::CUDACompileHintBackend) = KernelInterface.sub_group_size(dev.backend)
@inline KernelInterface.multiprocessor_count(dev::CUDACompileHintBackend) = KernelInterface.multiprocessor_count(dev.backend)
@inline KernelInterface.supports_unified(dev::CUDACompileHintBackend) = KernelInterface.supports_unified(dev.backend)
@inline KernelInterface.supports_float64(dev::CUDACompileHintBackend) = KernelInterface.supports_float64(dev.backend)
@inline KernelInterface.supports_atomics(dev::CUDACompileHintBackend) = KernelInterface.supports_atomics(dev.backend)
@inline KernelInterface.supports_subgroups(dev::CUDACompileHintBackend) = KernelInterface.supports_subgroups(dev.backend)
@inline KernelInterface.supports_linear_subgroups(dev::CUDACompileHintBackend) = KernelInterface.supports_linear_subgroups(dev.backend)
@inline KernelInterface.supports_independent_subgroups(dev::CUDACompileHintBackend) = KernelInterface.supports_independent_subgroups(dev.backend)
@inline KernelInterface.supports_partitionable_subgroups(dev::CUDACompileHintBackend) = KernelInterface.supports_partitionable_subgroups(dev.backend)
@inline KernelInterface.supports_shuffle(dev::CUDACompileHintBackend, ::Type{T}) where T = KernelInterface.supports_shuffle(dev.backend, T)

@inline KernelInterface.max_work_group_size(kernel::KernelInterface.Kernel{<:CUDACompileHintBackend}) = KernelInterface.max_work_group_size(kernel.kern)
@inline KernelInterface.launch_configuration(kernel::KernelInterface.Kernel{<:CUDACompileHintBackend}; kwargs...) =
    KernelInterface.launch_configuration(kernel.kern; kwargs...)

function KernelInterface.launch(kernel::KernelInterface.Kernel{<:CUDACompileHintBackend}, groups::Dims{3}, items::Dims{3},
                                args::Tuple; kwargs...)
    cs = kernel.backend.clustersize
    if cs === nothing || haskey(kwargs, :clustersize)
        return KernelInterface.launch(kernel.kern, groups, items, args; kwargs...)
    end
    return KernelInterface.launch(kernel.kern, groups, items, args; clustersize = cs, kwargs...)
end

function KernelAbstractions.compiler_options(obj::KernelAbstractions.Kernel{<:CUDACompileHintBackend})
    if KernelAbstractions.workgroupsize(obj) <: NDIteration.StaticSize
        return (; maxthreads = prod(NDIteration.get(KernelAbstractions.workgroupsize(obj))))
    else
        return (;)
    end
end

function KernelInterface.kernel_function(dev::CUDACompileHintBackend, f::F, tt::TT = Tuple{}; name = nothing, kwargs...) where {F, TT}
    merged = merge(compile_hint_kwargs(dev), values(kwargs))
    inner = KernelInterface.kernel_function(dev.backend, f, tt; name, merged...)
    return (!HAS_CUDA_CLUSTERSIZE && dev.clustersize !== nothing) ? KernelInterface.Kernel(dev, inner) : inner
end

@static if HAS_KA_SKIP_BOUNDS
    @inline KernelAbstractions.skip_bounds_check(dev::CUDACompileHintBackend) = KernelAbstractions.skip_bounds_check(dev.backend)
end

@static if HAS_KA_EXPECTED_WG
    @inline KernelAbstractions.expected_workgroupsize(dev::CUDACompileHintBackend, nitems) = KernelAbstractions.expected_workgroupsize(dev.backend, nitems)
end

@static if HAS_KA_KERNEL_FN_AS
    Base.@nospecializeinfer function KernelAbstractions.kernel_function_as(dev::CUDACompileHintBackend, f::F,
                                                                           @nospecialize(compiled_tt::Type), tt::TT;
                                                                           name = nothing, kwargs...) where {F, TT}
        merged = merge(compile_hint_kwargs(dev), values(kwargs))
        inner = KernelAbstractions.kernel_function_as(dev.backend, f, compiled_tt, tt; name, merged...)
        return (!HAS_CUDA_CLUSTERSIZE && dev.clustersize !== nothing) ? KernelInterface.Kernel(dev, inner) : inner
    end
end

@static if HAS_KA_LAUNCH_CONV
    @inline KernelAbstractions.supports_launch_converted(dev::CUDACompileHintBackend) = KernelAbstractions.supports_launch_converted(dev.backend)
    @inline KernelAbstractions.convert_arguments_once(dev::CUDACompileHintBackend, args::Tuple) = KernelAbstractions.convert_arguments_once(dev.backend, args)
    @inline KernelAbstractions.convert_arg_with_state(dev::CUDACompileHintBackend, arg, state) = KernelAbstractions.convert_arg_with_state(dev.backend, arg, state)
    @inline KernelAbstractions.release_converted_state(dev::CUDACompileHintBackend, state) = KernelAbstractions.release_converted_state(dev.backend, state)

    Base.@nospecializeinfer function KernelAbstractions.kernel_function_converted(dev::CUDACompileHintBackend, f::F,
                                                                                  @nospecialize(compiled_tt::Type), tt::TT,
                                                                                  converted_ctx, constified_args::Tuple;
                                                                                  name = nothing, kwargs...) where {F, TT}
        merged = merge(compile_hint_kwargs(dev), values(kwargs))
        return KernelAbstractions.kernel_function_converted(dev.backend, f, compiled_tt, tt, converted_ctx, constified_args; name, merged...)
    end

    @inline function KernelAbstractions.launch_converted_kernel(dev::CUDACompileHintBackend, obj::KernelInterface.Kernel,
                                                                groups::Dims{3}, items::Dims{3},
                                                                converted_all::Tuple, orig_args::Tuple, state)
        if !HAS_CUDA_CLUSTERSIZE && dev.clustersize !== nothing && isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :managed_kernel_launch)
            _, managed = state
            f = obj.kern.f
            k = obj.kern.kernel
            GC.@preserve f orig_args begin
                CUDA.CUDACore.managed_kernel_launch(CUDA.CUDACore.LLVMBackend(), k, converted_all, managed;
                                                    threads = items, blocks = groups, clustersize = dev.clustersize)
            end
            return nothing
        end
        return KernelAbstractions.launch_converted_kernel(dev.backend, obj, groups, items, converted_all, orig_args, state)
    end
end

@inline function UT.with_kernel_hints(dev::CUDABackend;
                                      always_inline = nothing,
                                      fastmath = nothing,
                                      maxregs = nothing,
                                      codegen = nothing,
                                      clustersize = nothing,
                                      options...)
    UT.validate_maxregs(maxregs)
    UT.validate_codegen(codegen)
    norm_clustersize = UT.normalize_clustersize(clustersize)
    always_inline === nothing && fastmath === nothing && maxregs === nothing && codegen === nothing && clustersize === nothing && isempty(options) && return dev
    inline = something(always_inline, dev.always_inline)
    default_fastmath = @static HAS_CUDA_FASTMATH ? dev.fastmath : (Base.JLOptions().fast_math == 1)
    resolved_fastmath = something(fastmath, default_fastmath)
    default_maxregs = @static HAS_CUDA_MAXREGS ? dev.maxregs : nothing
    resolved_maxregs = maxregs === nothing ? default_maxregs : Int(maxregs)
    default_codegen = @static HAS_CUDA_CODEGEN ? dev.codegen : nothing
    resolved_codegen = codegen === nothing ? default_codegen : codegen
    default_clustersize = @static HAS_CUDA_CLUSTERSIZE ? dev.clustersize : nothing
    resolved_clustersize = clustersize === nothing ? default_clustersize : norm_clustersize

    base = rebuild_cuda_backend(dev, inline, resolved_fastmath, resolved_maxregs, resolved_codegen, resolved_clustersize, values(options))
    needs_wrapper = (!HAS_CUDA_FASTMATH && fastmath !== nothing) ||
                    (!HAS_CUDA_MAXREGS && resolved_maxregs !== nothing) ||
                    (!HAS_CUDA_CODEGEN && resolved_codegen !== nothing) ||
                    (!HAS_CUDA_CLUSTERSIZE && resolved_clustersize !== nothing)
    return needs_wrapper ? CUDACompileHintBackend(base, resolved_fastmath, resolved_maxregs, resolved_codegen, resolved_clustersize) : base
end

@inline function UT.with_kernel_hints(dev::CUDACompileHintBackend;
                                      always_inline = nothing,
                                      fastmath = nothing,
                                      maxregs = nothing,
                                      codegen = nothing,
                                      clustersize = nothing,
                                      options...)
    UT.validate_maxregs(maxregs)
    UT.validate_codegen(codegen)
    norm_clustersize = UT.normalize_clustersize(clustersize)
    always_inline === nothing && fastmath === nothing && maxregs === nothing && codegen === nothing && clustersize === nothing && isempty(options) && return dev
    resolved_always_inline = something(always_inline, dev.backend.always_inline)
    resolved_fastmath = something(fastmath, dev.fastmath)
    resolved_maxregs = maxregs === nothing ? dev.maxregs : Int(maxregs)
    resolved_codegen = codegen === nothing ? dev.codegen : codegen
    resolved_clustersize = clustersize === nothing ? dev.clustersize : norm_clustersize
    return UT.with_kernel_hints(dev.backend;
                                always_inline = resolved_always_inline,
                                fastmath = resolved_fastmath,
                                maxregs = resolved_maxregs,
                                codegen = resolved_codegen,
                                clustersize = resolved_clustersize,
                                options...)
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

include("cuda_layouts.jl")
include("canonical_layouts.jl")
include("cow_sparse_greenctx.jl")

@inline UT.table_base(A::CuDeviceArray{<:UT.CachedTableEntry, <:Any, CUDA.AS.Global}, base::Integer) = UT.packed_table_pointer(pointer(A, base))

CUDA.@device_override @inline UT.table_pointer_load(ptr::Core.LLVMPtr, index::Integer, alignment::Val) = table_evict_last_load(ptr, index, alignment)

#####
##### CUDA graph capture
#####

UT.supports_graphs(::CUDAGPU) = true
UT.is_capturing_graph(::CUDAGPU) = CUDA.is_capturing()
UT.graph_handle_type(::CUDAGPU) = CUDA.CuGraphExec

const CUDA_CAPTURE_ERROR_TYPE = isdefined(CUDA, :CaptureError) ? CUDA.CaptureError : Union{}
const CUDA_CAPTURE_ERROR_CODES = isdefined(CUDA, :ERROR_CAPTURED_EVENT) ?
    (CUDA.ERROR_STREAM_CAPTURE_UNSUPPORTED,
     CUDA.ERROR_STREAM_CAPTURE_INVALIDATED,
     CUDA.ERROR_STREAM_CAPTURE_IMPLICIT,
     CUDA.ERROR_CAPTURED_EVENT) :
    (CUDA.ERROR_STREAM_CAPTURE_UNSUPPORTED,
     CUDA.ERROR_STREAM_CAPTURE_INVALIDATED,
     CUDA.ERROR_STREAM_CAPTURE_IMPLICIT)

function is_cuda_capture_error(err)
    return err isa CUDA_CAPTURE_ERROR_TYPE ||
           (err isa CUDA.CuError && err.code in CUDA_CAPTURE_ERROR_CODES)
end

const CUDA_CAPTURE_HAS_MODE = hasmethod(CUDA.capture, Tuple{Function}, (:mode,))

const CUDA_CAPTURE_OPTIONS = CUDA_CAPTURE_HAS_MODE ? (; mode = CUDA.STREAM_CAPTURE_MODE_THREAD_LOCAL) :
                                                    (; flags = CUDA.STREAM_CAPTURE_MODE_THREAD_LOCAL)

# In a recorded step a launch waits only for those that it shares memory with, if one of both writes it. The others run
# beside each other: when the last blocks of a launch leave room, the next one begins. Listing `F154` in the environment
# variable `AEOLUS_INFRA_ENABLE` turns it on.
needed_edges_only() = hasmethod(CUDA.capture, Tuple{Function}, (:mode, :needed_edges)) && UT.switched_on("F154")

function record_cuda_graph(f)
    options = needed_edges_only() ? merge(CUDA_CAPTURE_OPTIONS, (; needed_edges = true)) : CUDA_CAPTURE_OPTIONS
    graph = UT.record_graph(f, body -> CUDA.capture(body; options..., throw_error = false), is_cuda_capture_error)
    isnothing(graph) || !haskey(options, :needed_edges) || UT.report_graph!(graph.report)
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

#####
##### Opt-in CUDA kernel launch autotuner and replay
#####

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

@inline function autotune_cuda_backend(device_backend::CUDABackend, maxregs::Int)
    @static if HAS_CUDA_MAXREGS
        resolved_maxregs = maxregs > 0 ? maxregs : nothing
        device_backend.maxregs === resolved_maxregs && return device_backend
        resolved_fastmath = @static HAS_CUDA_FASTMATH ? device_backend.fastmath : (Base.JLOptions().fast_math == 1)
        resolved_codegen = @static HAS_CUDA_CODEGEN ? device_backend.codegen : nothing
        resolved_clustersize = @static HAS_CUDA_CLUSTERSIZE ? device_backend.clustersize : nothing
        return rebuild_cuda_backend(device_backend, device_backend.always_inline, resolved_fastmath,
                                    resolved_maxregs, resolved_codegen, resolved_clustersize)
    else
        return device_backend
    end
end

@inline function compile_tuned_ki_kernel(device_backend::CUDABackend, raw_function, tt,
                                         maxthreads::Int, maxregs::Int, min_blocks::Int)
    compile_backend = autotune_cuda_backend(device_backend, maxregs)
    @static if HAS_CUDA_MAXREGS
        if min_blocks == 0
            return KernelInterface.kernel_function(compile_backend, raw_function, tt; maxthreads)
        else
            return KernelInterface.kernel_function(compile_backend, raw_function, tt;
                                                   maxthreads, blocks_per_sm = min_blocks)
        end
    else
        if maxregs == 0 && min_blocks == 0
            return KernelInterface.kernel_function(compile_backend, raw_function, tt; maxthreads)
        elseif maxregs > 0 && min_blocks == 0
            return KernelInterface.kernel_function(compile_backend, raw_function, tt; maxthreads, maxregs)
        elseif maxregs == 0
            return KernelInterface.kernel_function(compile_backend, raw_function, tt;
                                                   maxthreads, blocks_per_sm = min_blocks)
        else
            return KernelInterface.kernel_function(compile_backend, raw_function, tt;
                                                   maxthreads, maxregs, blocks_per_sm = min_blocks)
        end
    end
end

@inline function launch_tuned_cuda_mode!(device_backend::CUDABackend, raw_function, tuned_loop, sizes_loop,
                                         launch_mode, subgroups, ndrange_value, iterspace,
                                         maxregs::Int, min_blocks::Int,
                                         converted_arguments::Tuple)
    ctx = KernelAbstractions.mkcontext(tuned_loop, ndrange_value, iterspace, launch_mode; subgroups)
    prepared_args, tt = KernelAbstractions.prepare_arguments(device_backend, raw_function, ctx, converted_arguments)
    ctx, groups, items = KernelAbstractions.launch_geometry(sizes_loop, launch_mode, subgroups,
                                                            ndrange_value, iterspace, ctx, nothing)
    ki_kernel = compile_tuned_ki_kernel(device_backend, raw_function, tt, prod(items), maxregs, min_blocks)
    KernelInterface.check_work_group_size(ki_kernel, items)
    KernelInterface.launch(ki_kernel, groups, items, KernelAbstractions.prepend(ctx, prepared_args))
    return nothing
end

@noinline function launch_tuned_cuda!(loop::Kernel{CUDABackend}, worksize, workgroup::StaticSize{W},
                                      maxregs::Int, min_blocks::Int,
                                      kernel_arguments::A) where {W, A <: Tuple}
    device_backend = backend(loop)
    raw_function = getfield(loop, :f)
    tuned_loop = Kernel{typeof(device_backend), StaticSize{W},
                        KernelAbstractions.ndrange(loop), typeof(raw_function)}(device_backend, raw_function)
    sizes_loop = KernelAbstractions.sizes_only(tuned_loop)
    skip, ndrange_value, workgroupsize_value, iterspace = KernelAbstractions.launch_setup(sizes_loop, UT.launch_ndrange(tuned_loop, worksize), nothing)
    skip && return nothing

    launch_mode = KernelAbstractions.select_launch(sizes_loop, workgroupsize_value, iterspace)
    subgroups = KernelAbstractions.kernel_subgroups(tuned_loop)
    GC.@preserve kernel_arguments begin
        converted_arguments = adapt_cuda(CUDA.KernelAdaptor(), kernel_arguments)
        T = KernelAbstractions.narrow_index_type(device_backend)
        if launch_mode === KernelAbstractions.NDLaunch{T}()
            launch_tuned_cuda_mode!(device_backend, raw_function, tuned_loop, sizes_loop,
                                    KernelAbstractions.NDLaunch{T}(), subgroups, ndrange_value, iterspace,
                                    maxregs, min_blocks, converted_arguments)
        else
            Base.inferencebarrier(launch_tuned_cuda_mode!)(device_backend, raw_function, tuned_loop, sizes_loop,
                                                           launch_mode, subgroups, ndrange_value, iterspace,
                                                           maxregs, min_blocks, converted_arguments)
        end
    end
    return nothing
end

@noinline function dispatch_tuned_workgroup!(::Val{1}, loop::Kernel{CUDABackend}, worksize,
                                             config::UT.TunedLaunchConfig,
                                             kernel_arguments::A) where A <: Tuple
    wx = config.workgroup_x
    maxregs = config.maxregs
    min_blocks = config.min_blocks
    wx == 32  && return launch_tuned_cuda!(loop, worksize, StaticSize{(32,)}(),  maxregs, min_blocks, kernel_arguments)
    wx == 64  && return launch_tuned_cuda!(loop, worksize, StaticSize{(64,)}(),  maxregs, min_blocks, kernel_arguments)
    wx == 128 && return launch_tuned_cuda!(loop, worksize, StaticSize{(128,)}(), maxregs, min_blocks, kernel_arguments)
    wx == 256 && return launch_tuned_cuda!(loop, worksize, StaticSize{(256,)}(), maxregs, min_blocks, kernel_arguments)
    wx == 512 && return launch_tuned_cuda!(loop, worksize, StaticSize{(512,)}(), maxregs, min_blocks, kernel_arguments)
    return launch_tuned_cuda!(loop, worksize, StaticSize{(wx,)}(), maxregs, min_blocks, kernel_arguments)
end

@noinline function dispatch_tuned_workgroup!(::Val{2}, loop::Kernel{CUDABackend}, worksize,
                                             config::UT.TunedLaunchConfig,
                                             kernel_arguments::A) where A <: Tuple
    wx = config.workgroup_x
    wy = config.workgroup_y
    maxregs = config.maxregs
    min_blocks = config.min_blocks
    wx == 16  && wy == 16 && return launch_tuned_cuda!(loop, worksize, StaticSize{(16, 16)}(), maxregs, min_blocks, kernel_arguments)
    wx == 32  && wy == 4  && return launch_tuned_cuda!(loop, worksize, StaticSize{(32, 4)}(),  maxregs, min_blocks, kernel_arguments)
    wx == 32  && wy == 8  && return launch_tuned_cuda!(loop, worksize, StaticSize{(32, 8)}(),  maxregs, min_blocks, kernel_arguments)
    wx == 64  && wy == 4  && return launch_tuned_cuda!(loop, worksize, StaticSize{(64, 4)}(),  maxregs, min_blocks, kernel_arguments)
    wx == 128 && wy == 2  && return launch_tuned_cuda!(loop, worksize, StaticSize{(128, 2)}(), maxregs, min_blocks, kernel_arguments)
    wx == 256 && wy == 1  && return launch_tuned_cuda!(loop, worksize, StaticSize{(256, 1)}(), maxregs, min_blocks, kernel_arguments)
    wx == 32  && wy == 16 && return launch_tuned_cuda!(loop, worksize, StaticSize{(32, 16)}(), maxregs, min_blocks, kernel_arguments)
    return launch_tuned_cuda!(loop, worksize, StaticSize{(wx, wy)}(), maxregs, min_blocks, kernel_arguments)
end

@noinline function dispatch_tuned_workgroup!(::Val, loop::Kernel{CUDABackend}, worksize,
                                             config::UT.TunedLaunchConfig,
                                             kernel_arguments::A) where A <: Tuple
    workgroup = config.workgroup_y == 0 ? (config.workgroup_x,) : (config.workgroup_x, config.workgroup_y)
    return launch_tuned_cuda!(loop, worksize, StaticSize{workgroup}(), config.maxregs, config.min_blocks, kernel_arguments)
end

@noinline function compile_tuned_candidate(loop::Kernel{CUDABackend}, worksize, workgroup::StaticSize{W},
                                           maxregs::Int, min_blocks::Int,
                                           kernel_arguments::A) where {W, A <: Tuple}
    device_backend = backend(loop)
    raw_function = getfield(loop, :f)
    tuned_loop = Kernel{typeof(device_backend), StaticSize{W},
                        KernelAbstractions.ndrange(loop), typeof(raw_function)}(device_backend, raw_function)
    sizes_loop = KernelAbstractions.sizes_only(tuned_loop)
    skip, ndrange_value, workgroupsize_value, iterspace = KernelAbstractions.launch_setup(sizes_loop, UT.launch_ndrange(tuned_loop, worksize), nothing)
    skip && return nothing

    launch_mode = KernelAbstractions.select_launch(sizes_loop, workgroupsize_value, iterspace)
    subgroups = KernelAbstractions.kernel_subgroups(tuned_loop)
    ctx = KernelAbstractions.mkcontext(tuned_loop, ndrange_value, iterspace, launch_mode; subgroups)
    converted_arguments = adapt_cuda(CUDA.KernelAdaptor(), kernel_arguments)
    prepared_args, tt = KernelAbstractions.prepare_arguments(device_backend, raw_function, ctx, converted_arguments)
    ctx, groups, items = KernelAbstractions.launch_geometry(sizes_loop, launch_mode, subgroups,
                                                            ndrange_value, iterspace, ctx, nothing)
    threads = prod(items)
    ki_kernel = try
        compile_tuned_ki_kernel(device_backend, raw_function, tt, threads, maxregs, min_blocks)
    catch error
        (error isa CUDA.CuError || error isa CUDA.InvalidIRError) || rethrow()
        return nothing
    end
    threads <= KernelInterface.max_work_group_size(ki_kernel) || return nothing
    launch_args = KernelAbstractions.prepend(ctx, prepared_args)
    return (ki_kernel, launch_args, groups, items, threads, Int(CUDA.registers(ki_kernel.kern.kernel)))
end

function compile_cuda_candidate(@nospecialize(loop::Kernel{CUDABackend}), @nospecialize(worksize),
                                workgroup::Tuple, maxregs::Int, min_blocks::Int,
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
    return compile_tuned_candidate(loop, worksize, StaticSize{workgroup}(), maxregs, min_blocks, kernel_arguments)
end

function collect_mutable_cuda_arrays!(arrays::Vector{CuArray}, seen_objects::Base.IdSet{Any},
                                      seen_storage::Set{Tuple{UInt, Int}}, @nospecialize(value))
    if isbitstype(typeof(value)) || value isa Union{Type, Module, Symbol, AbstractString}
        return nothing
    end
    value in seen_objects && return nothing
    push!(seen_objects, value)

    if value isa UT.CoWPointerSwapArray
        collect_mutable_cuda_arrays!(arrays, seen_objects, seen_storage, value.active.data)
        return nothing
    end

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

function time_cuda_candidate!(@nospecialize(loop::Kernel{CUDABackend}), @nospecialize(worksize),
                              workgroup::Tuple, maxregs::Int, min_blocks::Int,
                              @nospecialize(kernel_arguments::Tuple), limits::Tuple{Int, Int, Int},
                              start_event::CUDA.CuEvent, stop_event::CUDA.CuEvent,
                              mutable_arrays::Vector{CuArray}, snapshots::Vector{CuArray})
    compiled = compile_cuda_candidate(loop, worksize, workgroup, maxregs, min_blocks, kernel_arguments, limits...)
    compiled === nothing && return nothing
    ki_kernel, launch_args, groups, items, threads, registers = compiled
    config = UT.autotuner_config

    GC.@preserve kernel_arguments begin
        for _ in 1:config.warmup_launches
            isempty(snapshots) || foreach(copyto!, mutable_arrays, snapshots)
            KernelInterface.launch(ki_kernel, groups, items, launch_args)
        end
        CUDA.synchronize()

        samples = Vector{Float64}(undef, config.timed_launches)
        for sample_index in 1:config.timed_launches
            isempty(snapshots) || foreach(copyto!, mutable_arrays, snapshots)
            CUDA.record(start_event)
            KernelInterface.launch(ki_kernel, groups, items, launch_args)
            CUDA.record(stop_event)
            CUDA.synchronize(stop_event)
            samples[sample_index] = Float64(CUDA.elapsed(start_event, stop_event)) * 1_000_000
        end
        return (median(samples), threads, registers)
    end
end

function sweep_cuda_candidates!(@nospecialize(kernel!), @nospecialize(loop::Kernel{CUDABackend}),
                                @nospecialize(worksize), worksize_tuple::Tuple,
                                @nospecialize(kernel_arguments::Tuple),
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
            result = time_cuda_candidate!(loop, worksize, workgroup, 0, 0, kernel_arguments, limits,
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
                result = time_cuda_candidate!(loop, worksize, best_workgroup, maxregs, min_blocks, kernel_arguments,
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
        compiled = compile_cuda_candidate(loop, worksize, workgroup, cached.maxregs, cached.min_blocks,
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
    swept = sweep_cuda_candidates!(kernel!, loop, worksize, worksize_tuple, kernel_arguments, limits,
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
    skip_autotune = false
    @static if HAS_CUDA_MAXREGS
        skip_autotune |= (device_backend.maxregs !== nothing)
    end
    @static if HAS_CUDA_CODEGEN
        skip_autotune |= (device_backend.codegen !== nothing)
    end
    @static if HAS_CUDA_CLUSTERSIZE
        skip_autotune |= (device_backend.clustersize !== nothing)
    end
    @static if HAS_CUDA_POLICY_HOOK
        skip_autotune |= (CUDA.CUDACore.KERNEL_POLICY_HOOK[] !== nothing)
    end
    if skip_autotune
        GC.@preserve kernel_arguments begin
            loop(AC.convert_to_device(arch, kernel_arguments)...; ndrange = UT.launch_ndrange(loop, worksize))
        end
        return nothing
    end

    map_length = worksize isa UT.IndexMap ? length(worksize) : 0
    backend_flags = Int(device_backend.always_inline) + 2 * Int(backend_fastmath(device_backend))
    signature_id = hash(objectid(eltype(grid)), argument_signature_id(kernel_arguments))
    replay_key = (objectid(L), signature_id, objectid(CUDA.device()), map_length, backend_flags)

    config = lookup_cuda_config(replay_key)
    if config === nothing
        config = resolve_cuda_autotune_config!(grid, kernel!, loop, worksize, kernel_arguments, replay_key)
    end
    if config !== nothing && config !== CUDA_REPLAY_MISS
        dispatch_tuned_workgroup!(Val(length(NDIteration.get(workgroupsize(loop)))), loop, worksize, config, kernel_arguments)
        return nothing
    end

    GC.@preserve kernel_arguments begin
        loop(AC.convert_to_device(arch, kernel_arguments)...; ndrange = UT.launch_ndrange(loop, worksize))
    end
    return nothing
end

#####
##### L2 cache persistence and sm_80+ eviction-hint table loads
#####

@inline l2_persistence_span(data::CUDA.DenseCuArray) = (reinterpret(CuPtr{Cvoid}, pointer(data)), sizeof(data))
@inline l2_persistence_span(data::AlignedPitchedParent3D{<:Any, <:Any, <:Any, <:Any, <:Any, <:CUDA.DenseCuArray}) = l2_persistence_span(data.storage)
@inline l2_persistence_span(data::ColumnBlockedParent3D{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:CUDA.DenseCuArray}) = l2_persistence_span(data.storage)
@inline l2_persistence_span(data::UT.CoWPointerSwapArray) = l2_persistence_span(data.active.data)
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

    @inline function table_evict_last_load(pointer_address::Core.LLVMPtr{UInt64, CUDA.AS.Global}, index::Integer, alignment::Val)
        if has_l2_eviction_hints()
            address = UInt64(UInt(pointer_address + (Int(index) - 1) * sizeof(UInt64)))
            return Base.llvmcall(
                """%v = call i64 asm "ld.global.nc.L2::cache_hint.b64 \$0, [\$1], \$2;", "=l,l,l"(i64 %0, i64 %1)
                   ret i64 %v""", UInt64, Tuple{UInt64, UInt64}, address, l2_evict_last_policy())
        end
        return CUDA.unsafe_cached_load(pointer_address, index, alignment)
    end

    @inline function table_evict_last_load(pointer_address::Core.LLVMPtr{NTuple{4, VecElement{Float32}}, CUDA.AS.Global}, index::Integer, alignment::Val)
        if has_l2_eviction_hints()
            address = UInt64(UInt(pointer_address + (Int(index) - 1) * 16))
            return Base.llvmcall(
                """%s = call { i32, i32, i32, i32 } asm "ld.global.nc.L2::cache_hint.v4.b32 {\$0, \$1, \$2, \$3}, [\$4], \$5;", "=r,=r,=r,=r,l,l"(i64 %0, i64 %1)
                   %a0 = extractvalue { i32, i32, i32, i32 } %s, 0
                   %a1 = extractvalue { i32, i32, i32, i32 } %s, 1
                   %a2 = extractvalue { i32, i32, i32, i32 } %s, 2
                   %a3 = extractvalue { i32, i32, i32, i32 } %s, 3
                   %f0 = bitcast i32 %a0 to float
                   %f1 = bitcast i32 %a1 to float
                   %f2 = bitcast i32 %a2 to float
                   %f3 = bitcast i32 %a3 to float
                   %v0 = insertelement <4 x float> undef, float %f0, i32 0
                   %v1 = insertelement <4 x float> %v0, float %f1, i32 1
                   %v2 = insertelement <4 x float> %v1, float %f2, i32 2
                   %v3 = insertelement <4 x float> %v2, float %f3, i32 3
                   ret <4 x float> %v3""",
                NTuple{4, VecElement{Float32}}, Tuple{UInt64, UInt64}, address, l2_evict_last_policy())
        end
        return CUDA.unsafe_cached_load(pointer_address, index, alignment)
    end

    @inline function table_evict_last_load(pointer_address::Core.LLVMPtr{NTuple{2, VecElement{Float64}}, CUDA.AS.Global}, index::Integer, alignment::Val)
        if has_l2_eviction_hints()
            address = UInt64(UInt(pointer_address + (Int(index) - 1) * 16))
            return Base.llvmcall(
                """%s = call { i64, i64 } asm "ld.global.nc.L2::cache_hint.v2.b64 {\$0, \$1}, [\$2], \$3;", "=l,=l,l,l"(i64 %0, i64 %1)
                   %a0 = extractvalue { i64, i64 } %s, 0
                   %a1 = extractvalue { i64, i64 } %s, 1
                   %f0 = bitcast i64 %a0 to double
                   %f1 = bitcast i64 %a1 to double
                   %v0 = insertelement <2 x double> undef, double %f0, i32 0
                   %v1 = insertelement <2 x double> %v0, double %f1, i32 1
                   ret <2 x double> %v1""",
                NTuple{2, VecElement{Float64}}, Tuple{UInt64, UInt64}, address, l2_evict_last_policy())
        end
        return CUDA.unsafe_cached_load(pointer_address, index, alignment)
    end

    @inline table_evict_last_load(pointer_address, index, alignment::Val) = CUDA.unsafe_cached_load(pointer_address, index, alignment)
end

#####
##### sm_80+ cp.async shared-memory horizontal WENO5 tile prefetcher
#####

const ASYNC_BLOCK_WIDTH  = 32
const ASYNC_BLOCK_HEIGHT = 8
const WENO5_HALO_WIDTH   = 3
const ASYNC_TILE_WIDTH   = ASYNC_BLOCK_WIDTH + 2 * WENO5_HALO_WIDTH
const ASYNC_TILE_HEIGHT  = ASYNC_BLOCK_HEIGHT + 2 * WENO5_HALO_WIDTH
# 16-byte aligned row stride (160 B Float32 / 320 B Float64); warps read unit-stride along x so bank conflicts stay zero
const ASYNC_TILE_STRIDE  = 40

const MOMENTUM_ASYNC_BLOCK_WIDTH     = 32
const MOMENTUM_ASYNC_BLOCK_HEIGHT    = 4
const MOMENTUM_ASYNC_THREADS         = MOMENTUM_ASYNC_BLOCK_WIDTH * MOMENTUM_ASYNC_BLOCK_HEIGHT
const MOMENTUM_FIELD_TILE_WIDTH      = MOMENTUM_ASYNC_BLOCK_WIDTH + 2 * WENO5_HALO_WIDTH
const MOMENTUM_FIELD_TILE_HEIGHT     = MOMENTUM_ASYNC_BLOCK_HEIGHT + 2 * WENO5_HALO_WIDTH
const MOMENTUM_FIELD_TILE_STRIDE     = ASYNC_TILE_STRIDE
const MOMENTUM_TRANSPORT_TILE_HEIGHT = MOMENTUM_ASYNC_BLOCK_HEIGHT + 1
# 16-byte aligned stride (144 B Float32 / 288 B Float64); double-buffered primary + transport tiles total 4.53 KiB/CTA in Float32
const MOMENTUM_TRANSPORT_TILE_STRIDE = 36

for bytes in (4, 8, 16)
    ir = """
    call void asm sideeffect "cp.async.ca.shared.global [\$0], [\$1], $bytes;", "l,l,~{memory}"(i64 %0, i64 %1)
    ret void
    """
    @eval @inline function cp_async_ca_shared_global(destination::Core.LLVMPtr{T, 3}, source::Core.LLVMPtr{T, 1}, ::Val{$bytes}) where T
        Base.llvmcall($ir, Cvoid, Tuple{UInt64, UInt64}, reinterpret(UInt64, destination), reinterpret(UInt64, source))
        return nothing
    end
end

@inline function cp_async_commit_group()
    Base.llvmcall(
        """
        call void asm sideeffect "cp.async.commit_group;", "~{memory}"()
        ret void
        """,
        Cvoid, Tuple{})
    return nothing
end

for pending in (0, 1)
    ir = """
    call void asm sideeffect "cp.async.wait_group $pending;", "~{memory}"()
    ret void
    """
    @eval @inline function cp_async_wait_group(::Val{$pending})
        Base.llvmcall($ir, Cvoid, Tuple{})
        return nothing
    end
end

@inline function load_chunk_scalar_async!(tile, source_base_pointer, tile_column, destination_index,
                                          parent_column, parent_row, parent_columns, row_stride, plane_stride_offset,
                                          row_in_bounds, ::Val{tile_width}, ::Val{vector_length}) where {tile_width, vector_length}
    FT = eltype(tile)
    element_bytes = Val(sizeof(FT))
    @inbounds for offset in 0:(vector_length - 1)
        column = tile_column + offset
        if column ≤ tile_width
            source_column = parent_column + offset
            if row_in_bounds & (1 ≤ source_column) & (source_column ≤ parent_columns)
                source_index = source_column + (parent_row - 1) * row_stride + plane_stride_offset
                source_pointer = source_base_pointer + (source_index - 1) * aligned_sizeof(FT)
                cp_async_ca_shared_global(pointer(tile, destination_index + offset), source_pointer, element_bytes)
            else
                tile[destination_index + offset] = zero(FT)
            end
        end
    end
    return nothing
end

@inline function load_tile_async_pitched!(tile, source_base_pointer,
                                          parent_columns, parent_rows, row_stride,
                                          column_offset, row_offset, plane_stride_offset,
                                          origin_column, origin_row, thread_linear_index, buffer_offset,
                                          ::Val{thread_count}, ::Val{tile_width}, ::Val{tile_height}, ::Val{tile_stride},
                                          ::Val{halo_x}, ::Val{halo_y}) where {thread_count, tile_width, tile_height, tile_stride, halo_x, halo_y}
    FT = eltype(tile)
    vector_length = 16 ÷ sizeof(FT)
    chunks_per_row = cld(tile_width, vector_length)
    total_chunks = chunks_per_row * tile_height

    chunk_index = thread_linear_index
    while chunk_index < total_chunks
        tile_row = chunk_index ÷ chunks_per_row + 1
        chunk_column = chunk_index % chunks_per_row
        tile_column = chunk_column * vector_length + 1
        global_column = origin_column + tile_column - halo_x
        global_row = origin_row + tile_row - halo_y
        parent_column = global_column - column_offset
        parent_row = global_row - row_offset
        destination_index = buffer_offset + tile_column + (tile_row - 1) * tile_stride
        row_in_bounds = (1 ≤ parent_row) & (parent_row ≤ parent_rows)
        vector_in_bounds = row_in_bounds & (tile_column + vector_length - 1 ≤ tile_width) &
                           (1 ≤ parent_column) & (parent_column + vector_length - 1 ≤ parent_columns)

        used_vector = false
        if vector_in_bounds
            source_index = parent_column + (parent_row - 1) * row_stride + plane_stride_offset
            destination_pointer = pointer(tile, destination_index)
            source_pointer = source_base_pointer + (source_index - 1) * aligned_sizeof(FT)
            sixteen_byte_aligned = ((reinterpret(UInt64, destination_pointer) | reinterpret(UInt64, source_pointer)) & UInt64(15)) == UInt64(0)
            if sixteen_byte_aligned
                cp_async_ca_shared_global(destination_pointer, source_pointer, Val(16))
                used_vector = true
            end
        end

        if !used_vector
            load_chunk_scalar_async!(tile, source_base_pointer, tile_column, destination_index,
                                     parent_column, parent_row, parent_columns, row_stride, plane_stride_offset,
                                     row_in_bounds, Val(tile_width), Val(vector_length))
        end

        chunk_index += thread_count
    end

    return nothing
end

@inline function load_tile_async!(tile, field_data::UT.StaticStridesOffsetArray{FT, 3, S, O},
                                  origin_column, origin_row, vertical_index, thread_linear_index, buffer_offset,
                                  thread_count::Val, tile_width::Val, tile_height::Val, tile_stride::Val,
                                  halo_x::Val, halo_y::Val) where {FT, S, O}
    parent_columns, parent_rows, _ = S
    column_offset, row_offset, plane_offset = O
    parent_plane = vertical_index - plane_offset
    plane_stride_offset = (parent_plane - 1) * parent_columns * parent_rows
    return load_tile_async_pitched!(tile, pointer(parent(field_data)),
                                    parent_columns, parent_rows, parent_columns,
                                    column_offset, row_offset, plane_stride_offset,
                                    origin_column, origin_row, thread_linear_index, buffer_offset,
                                    thread_count, tile_width, tile_height, tile_stride, halo_x, halo_y)
end

@inline function load_tile_async!(tile, field_data::AlignedPitchedDeviceArray{FT, S, SX, O, PadHead},
                                  origin_column, origin_row, vertical_index, thread_linear_index, buffer_offset,
                                  thread_count::Val, tile_width::Val, tile_height::Val, tile_stride::Val,
                                  halo_x::Val, halo_y::Val) where {FT, S, SX, O, PadHead}
    parent_columns, parent_rows, _ = S
    column_offset, row_offset, plane_offset = O
    parent_plane = vertical_index - plane_offset
    plane_stride_offset = PadHead + (parent_plane - 1) * SX * parent_rows
    base_pointer = field_data.ptr - aligned_origin_000_elem(Val(S), Val(SX), Val(O), Val(PadHead)) * aligned_sizeof(FT)
    return load_tile_async_pitched!(tile, base_pointer,
                                    parent_columns, parent_rows, SX,
                                    column_offset, row_offset, plane_stride_offset,
                                    origin_column, origin_row, thread_linear_index, buffer_offset,
                                    thread_count, tile_width, tile_height, tile_stride, halo_x, halo_y)
end

@inline function load_tile_async!(tile, field_data::DenseLeaf{FT, 3, <:ShapedLayout{<:StridedLayout{Strides}, S, O}},
                                  origin_column, origin_row, vertical_index, thread_linear_index, buffer_offset,
                                  thread_count::Val, tile_width::Val, tile_height::Val, tile_stride::Val,
                                  halo_x::Val, halo_y::Val) where {FT, Strides, S, O}
    parent_columns, parent_rows, _ = S
    column_offset, row_offset, plane_offset = O
    base_pointer = pointer(offset_leaf(field_data, sum(O .* Strides)))
    plane_stride_offset = (vertical_index - plane_offset - 1) * Strides[3]
    return load_tile_async_pitched!(tile, base_pointer,
                                    parent_columns, parent_rows, Strides[2],
                                    column_offset, row_offset, plane_stride_offset,
                                    origin_column, origin_row, thread_linear_index, buffer_offset,
                                    thread_count, tile_width, tile_height, tile_stride, halo_x, halo_y)
end

const AsyncOffsetFieldData{FT} = Union{UT.StaticStridesOffsetArray{FT, 3}, AlignedPitchedDeviceArray{FT}, ShapedLeaf{FT, 3}}

@inline tile_direction_stencil(tile, cx, cy, ::Val{1}, buffer...) = @inbounds (tile[cx - 3, cy, buffer...], tile[cx - 2, cy, buffer...], tile[cx - 1, cy, buffer...], tile[cx, cy, buffer...], tile[cx + 1, cy, buffer...], tile[cx + 2, cy, buffer...], tile[cx + 3, cy, buffer...])
@inline tile_direction_stencil(tile, cx, cy, ::Val{2}, buffer...) = @inbounds (tile[cx, cy - 3, buffer...], tile[cx, cy - 2, buffer...], tile[cx, cy - 1, buffer...], tile[cx, cy, buffer...], tile[cx, cy + 1, buffer...], tile[cx, cy + 2, buffer...], tile[cx, cy + 3, buffer...])

@inline horizontal_face_area(i, j, k, grid, ::Val{1}) = Axᶠᶜᶜ(i, j, k, grid)
@inline horizontal_face_area(i, j, k, grid, ::Val{2}) = Ayᶜᶠᶜ(i, j, k, grid)

@inline function horizontal_face_flux_difference(i, j, k, grid, scheme::AD.WENO{3}, dir, ψ⁻, ψ⁺, c₃, c₄, c₅, u⁻, u⁺, A⁻, A⁺)
    F⁻ = A⁻ * u⁻ * AD.weno_reconstruct_stencil(ψ⁻, grid, scheme, AD.bias(u⁻))
    F⁺ = A⁺ * u⁺ * AD.weno_reconstruct_stencil(ψ⁺, grid, scheme, AD.bias(u⁺))
    return F⁺ - F⁻
end

@inline function horizontal_face_flux_difference(i, j, k, grid, scheme::AD.BoundsPreservingWENO5, dir, ψ⁻, ψ⁺, c₃, c₄, c₅, u⁻, u⁺, A⁻, A⁺)
    θ = scheme.bounds.limiter
    θ⁻ = @inbounds θ[AD.shifted_indices(i, j, k, dir, -1)...]
    θ₀ = @inbounds θ[i, j, k]
    θ⁺ = @inbounds θ[AD.shifted_indices(i, j, k, dir,  1)...]

    c₊ᴸ = AD.rescaled_reconstruction(AD.weno_reconstruct_stencil(ψ⁺, grid, scheme, AD.LeftBias),  c₄, θ₀)
    c₊ᴿ = AD.rescaled_reconstruction(AD.weno_reconstruct_stencil(ψ⁺, grid, scheme, AD.RightBias), c₅, θ⁺)
    c₋ᴸ = AD.rescaled_reconstruction(AD.weno_reconstruct_stencil(ψ⁻, grid, scheme, AD.LeftBias),  c₃, θ⁻)
    c₋ᴿ = AD.rescaled_reconstruction(AD.weno_reconstruct_stencil(ψ⁻, grid, scheme, AD.RightBias), c₄, θ₀)
    F⁺ = A⁺ * AD.upwind_biased_product(u⁺, c₊ᴸ, c₊ᴿ)
    F⁻ = A⁻ * AD.upwind_biased_product(u⁻, c₋ᴸ, c₋ᴿ)
    return F⁺ - F⁻
end

@inline horizontal_weno5_direction_divergence(tx, ty, i, j, k, grid, scheme, tile, ::FD.ZeroField, c, dir) = zero(grid)

@inline function horizontal_weno5_direction_divergence(tx, ty, i, j, k, grid, scheme, tile, u, c, dir)
    cx = tx + WENO5_HALO_WIDTH
    cy = ty + WENO5_HALO_WIDTH
    c₁, c₂, c₃, c₄, c₅, c₆, c₇ = tile_direction_stencil(tile, cx, cy, dir)

    i⁺, j⁺, k⁺ = AD.shifted_indices(i, j, k, dir, 1)
    ℓ = (GD.Center(), GD.Center(), GD.Center())
    ψ⁻ = AD.extrapolate_stencil((c₁, c₂, c₃, c₄, c₅, c₆), i,  j,  k,  grid, scheme, dir, ℓ, c)
    ψ⁺ = AD.extrapolate_stencil((c₂, c₃, c₄, c₅, c₆, c₇), i⁺, j⁺, k⁺, grid, scheme, dir, ℓ, c)

    u⁻ = @inbounds u[i,  j,  k]
    u⁺ = @inbounds u[i⁺, j⁺, k⁺]
    A⁻ = horizontal_face_area(i,  j,  k,  grid, dir)
    A⁺ = horizontal_face_area(i⁺, j⁺, k⁺, grid, dir)
    return horizontal_face_flux_difference(i, j, k, grid, scheme, dir, ψ⁻, ψ⁺, c₃, c₄, c₅, u⁻, u⁺, A⁻, A⁺)
end

function _cuda_async_horizontal_weno5_flux_divergence!(divergence, grid, scheme, u, v, c::AsyncOffsetFieldData{FT},
                                                       ::Val{accumulate}) where {FT, accumulate}
    tile = CUDA.CuStaticSharedArray(FT, (ASYNC_TILE_STRIDE, ASYNC_TILE_HEIGHT))

    tx = Int(CUDA.threadIdx().x)
    ty = Int(CUDA.threadIdx().y)
    i₀ = (Int(CUDA.blockIdx().x) - 1) * ASYNC_BLOCK_WIDTH
    j₀ = (Int(CUDA.blockIdx().y) - 1) * ASYNC_BLOCK_HEIGHT
    k  = Int(CUDA.blockIdx().z)

    load_tile_async!(tile, c, i₀, j₀, k, (ty - 1) * ASYNC_BLOCK_WIDTH + (tx - 1), 0,
                     Val(ASYNC_BLOCK_WIDTH * ASYNC_BLOCK_HEIGHT), Val(ASYNC_TILE_WIDTH), Val(ASYNC_TILE_HEIGHT),
                     Val(ASYNC_TILE_STRIDE), Val(WENO5_HALO_WIDTH), Val(WENO5_HALO_WIDTH))

    # All threads in the CTA execute commit, wait, and barrier unconditionally
    cp_async_commit_group()
    cp_async_wait_group(Val(0))
    CUDA.sync_threads()

    i = i₀ + tx
    j = j₀ + ty
    Nx, Ny, _ = size(grid)

    if i ≤ Nx && j ≤ Ny
        Fx = horizontal_weno5_direction_divergence(tx, ty, i, j, k, grid, scheme, tile, u, c, Val(1))
        Fy = horizontal_weno5_direction_divergence(tx, ty, i, j, k, grid, scheme, tile, v, c, Val(2))
        ∇F = V⁻¹ᶜᶜᶜ(i, j, k, grid) * (Fx + Fy)
        if accumulate
            @inbounds divergence[i, j, k] += ∇F
        else
            @inbounds divergence[i, j, k] = ∇F
        end
    end

    return nothing
end

function async_field_supported(grid, field)
    field isa FD.Field || return false
    field.indices === (Colon(), Colon(), Colon()) || return false
    (field.grid === grid || (GD.halo_size(field.grid) == GD.halo_size(grid) && field.grid == grid)) || return false
    storage = UT.active_data(parent(field.data))
    return storage isa CuArray{<:Union{Float32, Float64}, 3} ||
           storage isa AlignedPitchedParent3D{<:Union{Float32, Float64}, <:Any, <:Any, <:Any, <:Any, <:CuArray}
end

function async_horizontal_tile_supported(grid, scheme, c)
    grid isa GD.AbstractUnderlyingGrid || return false
    (grid isa AD.XFG || grid isa AD.YFG) && return false
    UT.worksize(grid) == size(grid) || return false
    c isa FD.Field{GD.Center, GD.Center, GD.Center} || return false
    Hx, Hy, _ = GD.halo_size(grid)
    Hx ≥ GD.required_halo_size_x(scheme) && Hy ≥ GD.required_halo_size_y(scheme) || return false
    return async_field_supported(grid, c)
end

function AD.launch_horizontal_weno_flux_divergence!(arch::CUDAGPU, grid, scheme::AD.WENO{3}, divergence, u, v, c,
                                                     accumulate::Val, use_async::Bool)
    if use_async && CUDA.capability(CUDA.device()) ≥ v"8.0" && async_horizontal_tile_supported(grid, scheme, c)
        Nx, Ny, Nz = size(grid)
        threads = (ASYNC_BLOCK_WIDTH, ASYNC_BLOCK_HEIGHT)
        blocks = (cld(Nx, ASYNC_BLOCK_WIDTH), cld(Ny, ASYNC_BLOCK_HEIGHT), Nz)
        CUDA.@cuda threads=threads blocks=blocks always_inline=true _cuda_async_horizontal_weno5_flux_divergence!(
            divergence, grid, scheme, u, v, with_shape(c), accumulate)
        return nothing
    end

    launch!(arch, grid, :xyz, AD._horizontal_weno_flux_divergence!, divergence, grid, scheme, u, v, c, accumulate)
    return nothing
end

#####
##### sm_80+ cp.async double-buffered shared-memory momentum WENO5 (+ AIVA) tile kernel
#####

@inline momentum_secondary_transport(U, V, ::Val{1}) = V
@inline momentum_secondary_transport(U, V, ::Val{2}) = U
@inline momentum_secondary_transport(U, V, ::Val{3}) = V

@inline momentum_secondary_tile_spec(::Val{1}) = (Val(MOMENTUM_ASYNC_BLOCK_WIDTH + 1), Val(1), Val(0))
@inline momentum_secondary_tile_spec(::Val{2}) = (Val(MOMENTUM_ASYNC_BLOCK_WIDTH + 1), Val(0), Val(1))
@inline momentum_secondary_tile_spec(::Val{3}) = (Val(MOMENTUM_ASYNC_BLOCK_WIDTH),     Val(0), Val(0))

@inline allocate_momentum_transport_tile(::Type{FT}, ::FD.ZeroField) where FT = nothing
@inline allocate_momentum_transport_tile(::Type{FT}, secondary) where FT = CUDA.CuStaticSharedArray(FT, (MOMENTUM_TRANSPORT_TILE_STRIDE, MOMENTUM_TRANSPORT_TILE_HEIGHT, 2))

@inline load_momentum_secondary_tile_async!(::Nothing, ::FD.ZeroField, args...) = nothing

@inline function load_momentum_secondary_tile_async!(transport_tile, secondary, i₀, j₀, k, thread_linear_index, buffer, direction)
    tile_width, halo_x, halo_y = momentum_secondary_tile_spec(direction)
    buffer_offset = (buffer - 1) * MOMENTUM_TRANSPORT_TILE_STRIDE * MOMENTUM_TRANSPORT_TILE_HEIGHT
    load_tile_async!(transport_tile, secondary, i₀, j₀, k, thread_linear_index, buffer_offset,
                     Val(MOMENTUM_ASYNC_THREADS), tile_width, Val(MOMENTUM_TRANSPORT_TILE_HEIGHT),
                     Val(MOMENTUM_TRANSPORT_TILE_STRIDE), halo_x, halo_y)
    return nothing
end

@inline function load_momentum_tiles_async!(field_tile, transport_tile, ϕ, secondary, i₀, j₀, k, thread_linear_index, buffer, direction)
    field_offset = (buffer - 1) * MOMENTUM_FIELD_TILE_STRIDE * MOMENTUM_FIELD_TILE_HEIGHT
    load_tile_async!(field_tile, ϕ, i₀, j₀, k, thread_linear_index, field_offset,
                     Val(MOMENTUM_ASYNC_THREADS), Val(MOMENTUM_FIELD_TILE_WIDTH), Val(MOMENTUM_FIELD_TILE_HEIGHT),
                     Val(MOMENTUM_FIELD_TILE_STRIDE), Val(WENO5_HALO_WIDTH), Val(WENO5_HALO_WIDTH))
    load_momentum_secondary_tile_async!(transport_tile, secondary, i₀, j₀, k, thread_linear_index, buffer, direction)
    return nothing
end

@inline function momentum_async_flux_difference(field_tile, buffer, tx, ty, i, j, k, grid, scheme, direction, flux_direction, ϕ, T⁻, T⁺)
    cx = tx + WENO5_HALO_WIDTH
    cy = ty + WENO5_HALO_WIDTH
    ϕ₁, ϕ₂, ϕ₃, ϕ₄, ϕ₅, ϕ₆, ϕ₇ = tile_direction_stencil(field_tile, cx, cy, flux_direction, buffer)

    i⁺, j⁺, k⁺ = AD.shifted_indices(i, j, k, flux_direction, 1)
    ℓ = AD.momentum_location(direction)
    ψ⁻ = AD.extrapolate_stencil((ϕ₁, ϕ₂, ϕ₃, ϕ₄, ϕ₅, ϕ₆), i,  j,  k,  grid, scheme, flux_direction, ℓ, ϕ)
    ψ⁺ = AD.extrapolate_stencil((ϕ₂, ϕ₃, ϕ₄, ϕ₅, ϕ₆, ϕ₇), i⁺, j⁺, k⁺, grid, scheme, flux_direction, ℓ, ϕ)

    F⁻ = T⁻ * AD.weno_reconstruct_stencil(ψ⁻, grid, scheme, AD.bias(T⁻))
    F⁺ = T⁺ * AD.weno_reconstruct_stencil(ψ⁺, grid, scheme, AD.bias(T⁺))
    return F⁺ - F⁻
end

@inline initial_momentum_horizontal_carry(i, j, start_z, Nx, tx, in_bounds, grid, U, V, ::Union{Val{1}, Val{2}}, ::Type{FT}) where FT = nothing

@inline function initial_momentum_horizontal_carry(i, j, start_z, Nx, tx, in_bounds, grid, U, V, ::Val{3}, ::Type{FT}) where FT
    previous_k = start_z - 1
    if U isa FD.ZeroField
        previous_west_transport, previous_east_transport = zero(FT), zero(FT)
    else
        q₀ = in_bounds ? Ax_qᶠᶜᶜ(i, j, previous_k, grid, U) : zero(FT)
        shuffled = CUDA.shfl_down_sync(0xffffffff, q₀, 1)
        previous_west_transport = q₀
        previous_east_transport = in_bounds ? ((tx == MOMENTUM_ASYNC_BLOCK_WIDTH || i == Nx) ? Ax_qᶠᶜᶜ(i + 1, j, previous_k, grid, U) : shuffled) : zero(FT)
    end

    if V isa FD.ZeroField
        previous_south_transport, previous_north_transport = zero(FT), zero(FT)
    else
        previous_south_transport = in_bounds ? Ay_qᶜᶠᶜ(i, j,     previous_k, grid, V) : zero(FT)
        previous_north_transport = in_bounds ? Ay_qᶜᶠᶜ(i, j + 1, previous_k, grid, V) : zero(FT)
    end

    return (previous_west_transport, previous_east_transport, previous_south_transport, previous_north_transport)
end

@inline function momentum_async_horizontal_sum(field_tile, transport_tile, buffer, tx, ty, i, j, k, start_x, Nx, in_bounds,
                                               grid, scheme, ::Val{1}, U, V, ϕ, carry, ::Type{FT}) where FT
    half = convert(FT, 1//2)
    Fx = zero(FT)
    if !(U isa FD.ZeroField)
        q₀ = in_bounds ? Ax_qᶠᶜᶜ(i, j, k, grid, U) : zero(FT)
        shuffled_left  = CUDA.shfl_up_sync(0xffffffff, q₀, 1)
        shuffled_right = CUDA.shfl_down_sync(0xffffffff, q₀, 1)
        if in_bounds
            q⁻ = (tx == 1 || i == start_x) ? Ax_qᶠᶜᶜ(i - 1, j, k, grid, U) : shuffled_left
            q⁺ = (tx == MOMENTUM_ASYNC_BLOCK_WIDTH || i == Nx) ? Ax_qᶠᶜᶜ(i + 1, j, k, grid, U) : shuffled_right
            T⁻ = half * (q⁻ + q₀)
            T⁺ = half * (q₀ + q⁺)
            Fx = momentum_async_flux_difference(field_tile, buffer, tx, ty, i, j, k, grid, scheme, Val(1), Val(1), ϕ, T⁻, T⁺)
        end
    end

    Fy = zero(FT)
    if !(V isa FD.ZeroField) && in_bounds
        T⁻ = half * (Ayᶜᶠᶜ(i - 1, j,     k, grid) * @inbounds(transport_tile[tx, ty,     buffer]) +
                     Ayᶜᶠᶜ(i,     j,     k, grid) * @inbounds(transport_tile[tx + 1, ty,     buffer]))
        T⁺ = half * (Ayᶜᶠᶜ(i - 1, j + 1, k, grid) * @inbounds(transport_tile[tx, ty + 1, buffer]) +
                     Ayᶜᶠᶜ(i,     j + 1, k, grid) * @inbounds(transport_tile[tx + 1, ty + 1, buffer]))
        Fy = momentum_async_flux_difference(field_tile, buffer, tx, ty, i, j, k, grid, scheme, Val(1), Val(2), ϕ, T⁻, T⁺)
    end

    return Fx + Fy, carry
end

@inline function momentum_async_horizontal_sum(field_tile, transport_tile, buffer, tx, ty, i, j, k, start_x, Nx, in_bounds,
                                               grid, scheme, ::Val{2}, U, V, ϕ, carry, ::Type{FT}) where FT
    half = convert(FT, 1//2)
    Fx = zero(FT)
    if !(U isa FD.ZeroField) && in_bounds
        T⁻ = half * (Axᶠᶜᶜ(i,     j - 1, k, grid) * @inbounds(transport_tile[tx,     ty,     buffer]) +
                     Axᶠᶜᶜ(i,     j,     k, grid) * @inbounds(transport_tile[tx,     ty + 1, buffer]))
        T⁺ = half * (Axᶠᶜᶜ(i + 1, j - 1, k, grid) * @inbounds(transport_tile[tx + 1, ty,     buffer]) +
                     Axᶠᶜᶜ(i + 1, j,     k, grid) * @inbounds(transport_tile[tx + 1, ty + 1, buffer]))
        Fx = momentum_async_flux_difference(field_tile, buffer, tx, ty, i, j, k, grid, scheme, Val(2), Val(1), ϕ, T⁻, T⁺)
    end

    Fy = zero(FT)
    if !(V isa FD.ZeroField) && in_bounds
        q⁻ = Ay_qᶜᶠᶜ(i, j - 1, k, grid, V)
        q₀ = Ay_qᶜᶠᶜ(i, j,     k, grid, V)
        q⁺ = Ay_qᶜᶠᶜ(i, j + 1, k, grid, V)
        T⁻ = half * (q⁻ + q₀)
        T⁺ = half * (q₀ + q⁺)
        Fy = momentum_async_flux_difference(field_tile, buffer, tx, ty, i, j, k, grid, scheme, Val(2), Val(2), ϕ, T⁻, T⁺)
    end

    return Fx + Fy, carry
end

@inline function momentum_async_horizontal_sum(field_tile, transport_tile, buffer, tx, ty, i, j, k, start_x, Nx, in_bounds,
                                               grid, scheme, ::Val{3}, U, V, ϕ, carry, ::Type{FT}) where FT
    previous_west_transport, previous_east_transport, previous_south_transport, previous_north_transport = carry
    half = convert(FT, 1//2)

    Fx = zero(FT)
    if !(U isa FD.ZeroField)
        current_west_transport = in_bounds ? Ax_qᶠᶜᶜ(i, j, k, grid, U) : zero(FT)
        shuffled_right = CUDA.shfl_down_sync(0xffffffff, current_west_transport, 1)
        if in_bounds
            current_east_transport = (tx == MOMENTUM_ASYNC_BLOCK_WIDTH || i == Nx) ? Ax_qᶠᶜᶜ(i + 1, j, k, grid, U) : shuffled_right
            T⁻ = half * (previous_west_transport + current_west_transport)
            T⁺ = half * (previous_east_transport + current_east_transport)
            Fx = momentum_async_flux_difference(field_tile, buffer, tx, ty, i, j, k, grid, scheme, Val(3), Val(1), ϕ, T⁻, T⁺)
            previous_west_transport, previous_east_transport = current_west_transport, current_east_transport
        end
    end

    Fy = zero(FT)
    if !(V isa FD.ZeroField) && in_bounds
        current_south_transport = Ayᶜᶠᶜ(i, j,     k, grid) * @inbounds(transport_tile[tx, ty,     buffer])
        current_north_transport = Ayᶜᶠᶜ(i, j + 1, k, grid) * @inbounds(transport_tile[tx, ty + 1, buffer])
        T⁻ = half * (previous_south_transport + current_south_transport)
        T⁺ = half * (previous_north_transport + current_north_transport)
        Fy = momentum_async_flux_difference(field_tile, buffer, tx, ty, i, j, k, grid, scheme, Val(3), Val(2), ϕ, T⁻, T⁺)
        previous_south_transport, previous_north_transport = current_south_transport, current_north_transport
    end

    return Fx + Fy, (previous_west_transport, previous_east_transport, previous_south_transport, previous_north_transport)
end

@inline momentum_async_vertical_transport(i, j, k, start_x, grid, ::FD.ZeroField, ::Val{1}, previous, tx, in_bounds, ::Type{FT}) where FT = zero(FT), previous
@inline momentum_async_vertical_transport(i, j, k, start_x, grid, ::FD.ZeroField, ::Val{2}, previous, tx, in_bounds, ::Type{FT}) where FT = zero(FT), previous
@inline momentum_async_vertical_transport(i, j, k, start_x, grid, ::FD.ZeroField, ::Val{3}, previous, tx, in_bounds, ::Type{FT}) where FT = zero(FT), previous

@inline function momentum_async_vertical_transport(i, j, k, start_x, grid, W, ::Val{1}, previous, tx, in_bounds, ::Type{FT}) where FT
    q₀ = in_bounds ? Az_qᶜᶜᶠ(i, j, k, grid, W) : zero(FT)
    shuffled_left = CUDA.shfl_up_sync(0xffffffff, q₀, 1)
    if in_bounds
        q⁻ = (tx == 1 || i == start_x) ? Az_qᶜᶜᶠ(i - 1, j, k, grid, W) : shuffled_left
        return convert(FT, 1//2) * (q⁻ + q₀), nothing
    end
    return zero(FT), nothing
end

@inline momentum_async_vertical_transport(i, j, k, start_x, grid, W, ::Val{2}, previous, tx, in_bounds, ::Type{FT}) where FT = (in_bounds ? ℑyᵃᶠᵃ(i, j, k, grid, Az_qᶜᶜᶠ, W) : zero(FT)), nothing

@inline function momentum_async_vertical_transport(i, j, k, start_x, grid, W, ::Val{3}, previous, tx, in_bounds, ::Type{FT}) where FT
    if in_bounds
        next = Az_qᶜᶜᶠ(i, j, k, grid, W)
        return convert(FT, 1//2) * (previous + next), next
    end
    return zero(FT), previous
end

@inline function momentum_async_vertical_face_flux(i, j, k, start_x, grid, scheme, direction, W, vertical_velocity, ϕ, ψ, previous, tx, in_bounds, ::Type{FT}) where FT
    w̃, next_transport = momentum_async_vertical_transport(i, j, k, start_x, grid, W, direction, previous, tx, in_bounds, FT)
    in_bounds || return zero(FT), next_transport
    return AD.momentum_vertical_face_flux(i, j, k, grid, scheme, direction, w̃, vertical_velocity, ϕ, ψ), next_transport
end

function _cuda_async_momentum_weno5_flux_divergence!(divergence, grid, scheme, direction, U, V, W, vertical_velocity,
                                                     ϕ::AsyncOffsetFieldData{FT},
                                                     offsets::NTuple{3, Int},
                                                     ::Val{include_vertical}, ::Val{accumulate}) where {FT, include_vertical, accumulate}
    secondary = momentum_secondary_transport(U, V, direction)
    field_tile = CUDA.CuStaticSharedArray(FT, (MOMENTUM_FIELD_TILE_STRIDE, MOMENTUM_FIELD_TILE_HEIGHT, 2))
    transport_tile = allocate_momentum_transport_tile(FT, secondary)

    tx = Int(CUDA.threadIdx().x)
    ty = Int(CUDA.threadIdx().y)
    thread_linear_index = (ty - 1) * MOMENTUM_ASYNC_BLOCK_WIDTH + (tx - 1)
    i₀ = (Int(CUDA.blockIdx().x) - 1) * MOMENTUM_ASYNC_BLOCK_WIDTH
    j₀ = (Int(CUDA.blockIdx().y) - 1) * MOMENTUM_ASYNC_BLOCK_HEIGHT
    i  = i₀ + tx
    j  = j₀ + ty
    Nx, Ny, Nz = size(grid)
    start_x = 1 + offsets[1]
    start_y = 1 + offsets[2]
    start_z = 1 + offsets[3]
    in_bounds = (start_x ≤ i) & (i ≤ Nx) & (start_y ≤ j) & (j ≤ Ny)

    # Prologue: prefetch k = start_z into buffer 1
    load_momentum_tiles_async!(field_tile, transport_tile, ϕ, secondary, i₀, j₀, start_z, thread_linear_index, 1, direction)
    cp_async_commit_group()

    horizontal_carry = initial_momentum_horizontal_carry(i, j, start_z, Nx, tx, in_bounds, grid, U, V, direction, FT)

    if include_vertical
        ϕ₁ = in_bounds ? @inbounds(ϕ[i, j, start_z - 3]) : zero(FT)
        ϕ₂ = in_bounds ? @inbounds(ϕ[i, j, start_z - 2]) : zero(FT)
        ϕ₃ = in_bounds ? @inbounds(ϕ[i, j, start_z - 1]) : zero(FT)
        ϕ₄ = in_bounds ? @inbounds(ϕ[i, j, start_z])     : zero(FT)
        ϕ₅ = in_bounds ? @inbounds(ϕ[i, j, start_z + 1]) : zero(FT)
        ϕ₆ = in_bounds ? @inbounds(ϕ[i, j, start_z + 2]) : zero(FT)
        vertical_transport = in_bounds ? AD.initial_momentum_vertical_transport(i, j, start_z, grid, W, direction) :
                             (direction === Val(3) ? zero(FT) : nothing)
        F⁻, vertical_transport = momentum_async_vertical_face_flux(i, j, start_z, start_x, grid, scheme, direction, W, vertical_velocity, ϕ,
                                                                   (ϕ₁, ϕ₂, ϕ₃, ϕ₄, ϕ₅, ϕ₆), vertical_transport, tx, in_bounds, FT)
    end

    current_buffer = 1
    for k in start_z:Nz
        next_buffer = 3 - current_buffer
        if k < Nz
            load_momentum_tiles_async!(field_tile, transport_tile, ϕ, secondary, i₀, j₀, k + 1, thread_linear_index, next_buffer, direction)
            cp_async_commit_group()
            cp_async_wait_group(Val(1))
        else
            cp_async_wait_group(Val(0))
        end
        CUDA.sync_threads()

        δF, horizontal_carry = momentum_async_horizontal_sum(field_tile, transport_tile, current_buffer, tx, ty, i, j, k, start_x, Nx, in_bounds,
                                                             grid, scheme, direction, U, V, ϕ, horizontal_carry, FT)

        if include_vertical
            ϕ₁, ϕ₂, ϕ₃, ϕ₄, ϕ₅ = ϕ₂, ϕ₃, ϕ₄, ϕ₅, ϕ₆
            ϕ₆ = in_bounds ? @inbounds(ϕ[i, j, k + 3]) : zero(FT)
            F⁺, vertical_transport = momentum_async_vertical_face_flux(i, j, k + 1, start_x, grid, scheme, direction, W, vertical_velocity, ϕ,
                                                                       (ϕ₁, ϕ₂, ϕ₃, ϕ₄, ϕ₅, ϕ₆), vertical_transport, tx, in_bounds, FT)
            δF = δF + (F⁺ - F⁻)
            F⁻ = F⁺
        end

        if in_bounds
            ∇F = AD.momentum_inverse_volume(i, j, k, grid, direction) * δF
            if accumulate
                @inbounds divergence[i, j, k] += ∇F
            else
                @inbounds divergence[i, j, k] = ∇F
            end
        end

        if k < Nz
            CUDA.sync_threads()
        end
        current_buffer = next_buffer
    end

    return nothing
end

momentum_field_location_matches(ϕ, ::Val{1}) = ϕ isa FD.Field{GD.Face,   GD.Center, GD.Center}
momentum_field_location_matches(ϕ, ::Val{2}) = ϕ isa FD.Field{GD.Center, GD.Face,   GD.Center}
momentum_field_location_matches(ϕ, ::Val{3}) = ϕ isa FD.Field{GD.Center, GD.Center, GD.Face}

momentum_secondary_location_matches(secondary, ::Union{Val{1}, Val{3}}) = secondary isa FD.Field{GD.Center, GD.Face, GD.Center}
momentum_secondary_location_matches(secondary, ::Val{2})                = secondary isa FD.Field{GD.Face, GD.Center, GD.Center}

transport_eltype_matches(field, ::Type{FT}) where FT = field isa FD.ZeroField || eltype(field) == FT

function async_momentum_tile_supported(grid, scheme, direction, U, V, W, vertical_velocity, ϕ; include_vertical::Bool = false)
    grid isa GD.AbstractUnderlyingGrid || return false
    (grid isa AD.XFG || grid isa AD.YFG || grid isa AD.ZFG) && return false
    UT.worksize(grid) == size(grid) || return false
    momentum_field_location_matches(ϕ, direction) || return false
    Hx, Hy, Hz = GD.halo_size(grid)
    required_vertical_halo = include_vertical ? GD.required_halo_size_z(scheme) : 1
    Hx ≥ GD.required_halo_size_x(scheme) && Hy ≥ GD.required_halo_size_y(scheme) && Hz ≥ required_vertical_halo || return false
    async_field_supported(grid, ϕ) || return false

    FT = eltype(ϕ)
    eltype(grid) == FT && eltype(scheme) == FT || return false
    transport_eltype_matches(U, FT) && transport_eltype_matches(V, FT) || return false

    secondary = momentum_secondary_transport(U, V, direction)
    if !(secondary isa FD.ZeroField)
        momentum_secondary_location_matches(secondary, direction) || return false
        async_field_supported(grid, secondary) || return false
    end

    if include_vertical
        transport_eltype_matches(W, FT) && transport_eltype_matches(vertical_velocity, FT) || return false
        time_discretization = TimeSteppers.time_discretization(scheme)
        if time_discretization isa UT.AdaptiveVerticallyImplicitDiscretization
            typeof(time_discretization.cfl) == FT && eltype(time_discretization.Δt) == FT || return false
        end
    end

    return true
end

function launch_cuda_async_momentum_weno5!(grid, scheme, direction, divergence, U, V, W, vertical_velocity, ϕ,
                                           offsets::NTuple{3, Int}, include_vertical::Val, accumulate::Val)
    Nx, Ny, _ = size(grid)
    threads = (MOMENTUM_ASYNC_BLOCK_WIDTH, MOMENTUM_ASYNC_BLOCK_HEIGHT)
    blocks = (cld(Nx, MOMENTUM_ASYNC_BLOCK_WIDTH), cld(Ny, MOMENTUM_ASYNC_BLOCK_HEIGHT))
    CUDA.@cuda threads=threads blocks=blocks always_inline=true _cuda_async_momentum_weno5_flux_divergence!(
        divergence, grid, scheme, direction, with_shape(U), with_shape(V), W, vertical_velocity, with_shape(ϕ),
        offsets, include_vertical, accumulate)
    return nothing
end

function AD.launch_horizontal_momentum_weno_flux_divergence!(arch::CUDAGPU, grid, scheme::AD.WENO{3}, direction,
                                                              divergence, U, V, ϕ, accumulate::Val,
                                                              use_async::Bool, exclude_periphery::Bool)
    if use_async && CUDA.capability(CUDA.device()) ≥ v"8.0" &&
       async_momentum_tile_supported(grid, scheme, direction, U, V, FD.ZeroField(), FD.ZeroField(), ϕ; include_vertical=false)
        offsets = AD.momentum_periphery_offsets(grid, direction, exclude_periphery)
        launch_cuda_async_momentum_weno5!(grid, scheme, direction, divergence, U, V, FD.ZeroField(), FD.ZeroField(), ϕ,
                                          offsets, Val(false), accumulate)
        return nothing
    end

    launch!(arch, grid, :xyz, AD._horizontal_momentum_weno_flux_divergence!, divergence, grid, scheme, direction, U, V, ϕ, accumulate;
            exclude_periphery)
    return nothing
end

function AD.launch_streaming_momentum_weno_flux_divergence!(arch::CUDAGPU, grid, scheme::AD.WENO{3}, direction,
                                                             divergence, U, V, W, vertical_velocity, ϕ,
                                                             accumulate::Val, use_async::Bool, exclude_periphery::Bool)
    offsets = AD.momentum_periphery_offsets(grid, direction, exclude_periphery)

    if use_async && CUDA.capability(CUDA.device()) ≥ v"8.0" &&
       async_momentum_tile_supported(grid, scheme, direction, U, V, W, vertical_velocity, ϕ; include_vertical=true)
        launch_cuda_async_momentum_weno5!(grid, scheme, direction, divergence, U, V, W, vertical_velocity, ϕ,
                                          offsets, Val(true), accumulate)
        return nothing
    end

    skip_inactive = !exclude_periphery && !isnothing(UT.get_active_cells_map(grid, Val(:xyz)))
    launch!(arch, grid, :xy, AD._streaming_momentum_weno5_flux_divergence!,
            divergence, grid, scheme, direction, U, V, W, vertical_velocity, ϕ,
            1 + offsets[3], Val(true), accumulate, Val(skip_inactive); exclude_periphery)
    return nothing
end

UT.supports_warp_compaction(::CUDAGPU) = true

const REGISTERS_PER_SM = 65536      # for one lane each, on every GPU from the Volta generation to Blackwell

# As many threads as fit on an SM with the register limit of the kernel, up to 512 (measured on an H100 with a kernel whose code is
# twice as long as the instruction cache: 256 threads 1.04 times as fast as 128, 512 threads 1.05 times). 256 always fit.
# Listing `F49` in the environment variable `AEOLUS_INFRA_DISABLE` turns it off.
function UT.list_workgroup_size(dev::CUDABackend)
    UT.switched_off("F49") && return 128
    maxregs = @static HAS_CUDA_MAXREGS ? dev.maxregs : nothing
    return isnothing(maxregs) ? 256 : prevpow(2, clamp(REGISTERS_PER_SM ÷ maxregs, 256, 512))
end

CUDA.@device_override @inline UT.warp_ballot(predicate::Bool) = CUDA.vote_ballot_sync(UInt32(0xffffffff), predicate)

# Exact quotients without a branch (`Utils.exact_quotient`). The product is an instruction of its own, which nothing fuses with a sum. For all
# divisors with 24 ones, two corrections of the first guess gave the nearest number on an H100 (24 December 2026). No other chip was tested
CUDA.@device_override @inline UT.approximate_reciprocal(b::Float32) = ccall("llvm.nvvm.rcp.approx.ftz.f", llvmcall, Float32, (Float32,), b)
CUDA.@device_override @inline UT.rounded_product(x::Float32, y::Float32) = ccall("llvm.nvvm.mul.rn.f", llvmcall, Float32, (Float32, Float32), x, y)
CUDA.@device_override @inline UT.corrects_all_ones() = (capability = CUDA.compute_capability(); (capability.major == 9) & (capability.minor == 0))

# (timed on an H100 only. A warp whose columns aren't all in the grid can't vote)
SO.marches_columns(::CUDAGPU, grid) =
    size(grid, 1) % 32 == 0 && size(grid, 2) % 4 == 0 && CUDA.capability(CUDA.device()) == v"9.0" && !UT.switched_off("F192")

# One instruction, `redux.sync`, from the A100 on. It compares integers: the bits of a number that isn't negative have the order of the
# numbers, and those of NaN are larger than all others. Without its sign, -0.0 is the smallest and not the largest.
UT.supports_warp_maximum(::CUDAGPU) = true
CUDA.@device_override @inline UT.warp_maximum(x) = CUDA.CUDACore.KI.sub_group_reduce(max, x)
CUDA.@device_override @inline UT.warp_maximum(x::Float32) = reinterpret(Float32, CUDA.CUDACore.KI.sub_group_reduce(max, reinterpret(UInt32, abs(x))))

end # module OceananigansCUDAExt
