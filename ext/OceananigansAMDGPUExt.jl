module OceananigansAMDGPUExt

using Adapt: Adapt
using AMDGPU: AMDGPU, HIP, ROCArray, ROCBackend, ROCDeviceArray
using AMDGPU.Device: @device_override
using AMDGPU.rocSPARSE: ROCSparseMatrixCSC
using AbstractFFTs: plan_fft!, plan_ifft!
using KernelAbstractions: KernelAbstractions
using KernelAbstractions.NDIteration: StaticSize
using KernelInterface: KernelInterface
using SparseArrays: SparseMatrixCSC

using Oceananigans.Advection: Advection as AD
using Oceananigans.Architectures: Architectures as AC
using Oceananigans.BoundaryConditions: BoundaryConditions as BC
using Oceananigans.DistributedComputations: DistributedComputations as DC, Distributed
using Oceananigans.Fields: Fields as FD, Field
using Oceananigans.Grids: Grids as GD
using Oceananigans.MultiRegion: MultiRegion as MR
using Oceananigans.Solvers: Solvers as SO
using Oceananigans.Utils: Utils as UT, StaticDeviceArray, apply_regionally!, datatype_alignment

const GPUVar = Union{ROCArray, Ptr}

# `AEOLUS_INFRA_DISABLE=F92`, read when this extension is loaded, selects the workgroups, divisions, device arrays and
# field layouts that all backends share, and launches without HIP graphs
const amd_kernels_enabled = Ref(true)

function __init__()
    amd_kernels_enabled[] = "F92" ∉ eachsplit(get(ENV, "AEOLUS_INFRA_DISABLE", ""), ',')
    if AMDGPU.functional()
        @debug "ROCm-enabled GPU(s) detected:"
        for (gpu, dev) in enumerate(AMDGPU.devices())
            @debug "$dev: $(AMDGPU.HIP.name(dev))"
        end
    end
end

const ROCGPU = AC.GPU{ROCBackend}
ROCGPU() = AC.GPU(AMDGPU.ROCBackend())

Base.summary(::ROCGPU) = "ROCGPU"
AC.device!(::ROCGPU, i) = AMDGPU.device_id!(i + 1) # AMD devices are numbered 1..ndevices

AC.architecture(::ROCArray) = ROCGPU()
AC.architecture(::Type{ROCArray}) = ROCGPU()
AC.architecture(::ROCDeviceArray) = ROCGPU()
AC.architecture(::Type{ROCDeviceArray}) = ROCGPU()
AC.architecture(::ROCSparseMatrixCSC) = ROCGPU()
AC.array_type(::AC.GPU{ROCBackend}) = ROCArray

AC.on_architecture(::ROCGPU, a::Number) = a
AC.on_architecture(::AC.CPU, a::ROCArray) = Array(a)
AC.on_architecture(::ROCGPU, a::Array) = ROCArray(a)
AC.on_architecture(::ROCGPU, a::ROCArray) = a
AC.on_architecture(::ROCGPU, a::BitArray) = ROCArray(a)
AC.on_architecture(::ROCGPU, a::StepRangeLen) = a
AC.on_architecture(arch::Distributed, a::ROCArray) = AC.on_architecture(AC.child_architecture(arch), a)

DC.host_mapped_zeros(::ROCGPU, FT, dims...) = fill!(ROCArray{FT, length(dims), AMDGPU.Mem.HostBuffer}(undef, dims), zero(FT))

@inline AC.sparse_matrix_constructors(::AC.GPU{ROCBackend}, A::SparseMatrixCSC) = (ROCArray(A.colptr), ROCArray(A.rowval), ROCArray(A.nzval),  (A.m, A.n))
@inline AC.sparse_matrix_constructors(::AC.CPU, A::ROCSparseMatrixCSC) = (A.dims[1], A.dims[2], Int64.(Array(A.colPtr)), Int64.(Array(A.rowVal)), Array(A.nzVal))
@inline AC.sparse_matrix_constructors(::AC.GPU{ROCBackend}, A::ROCSparseMatrixCSC) = (A.colPtr, A.rowVal, A.nzVal,  A.dims)

@inline AC.sparse_matrix(::AC.GPU{ROCBackend}, constr::Tuple) = ROCSparseMatrixCSC(constr...)

@inline AC.on_architecture(::AC.CPU, A::ROCSparseMatrixCSC)     = SparseMatrixCSC(AC.sparse_matrix_constructors(AC.CPU(), A)...)
@inline AC.on_architecture(::AC.GPU{ROCBackend}, A::SparseMatrixCSC) = ROCSparseMatrixCSC(AC.sparse_matrix_constructors(AC.GPU(), A)...)
@inline AC.on_architecture(::AC.GPU{ROCBackend}, A::ROCSparseMatrixCSC) = A

function AC.unified_array(::ROCGPU, a::AbstractArray)
    error("unified_array is not implemented for ROCGPU.")
end

## GPU to GPU copy of contiguous data
@inline function AC.device_copy_to!(dst::ROCArray, src::ROCArray; async::Bool = false)
    if async == true
        @warn "Asynchronous copy is not supported for ROCArray. Falling back to synchronous copy."
    end
    copyto!(dst, src)
    return dst
end

# Converting for a stream records that the stream uses the arrays, so that reading them on the host waits for it
@inline AC.convert_to_device(::ROCGPU, args) = AMDGPU.rocconvert(args, AMDGPU.stream())

BC.validate_boundary_condition_architecture(::ROCArray, ::AC.GPU, bc, side) = nothing

BC.validate_boundary_condition_architecture(::ROCArray, ::AC.CPU, bc, side) =
    throw(ArgumentError("$side $bc must use `Array` rather than `ROCArray` on CPU architectures!"))

function SO.plan_forward_transform(A::ROCArray, ::Union{GD.BoundaryTopology, GD.Periodic}, dims, planner_flag)
    length(dims) == 0 && return nothing
    return plan_fft!(A, dims)
end

FD.set!(v::Field, a::ROCArray) = FD.set_to_array!(v, a)
FD.set!(v::DC.DistributedField, a::ROCArray) = FD.set_to_array!(v, a)
FD.set!(v::MR.MultiRegionField, a::ROCArray) = apply_regionally!(FD.set!, v, a)

function SO.plan_backward_transform(A::ROCArray, ::Union{GD.BoundaryTopology, GD.Periodic}, dims, planner_flag)
    length(dims) == 0 && return nothing
    return plan_ifft!(A, dims)
end

@inline UT.sync_device!(::ROCGPU)     = AMDGPU.synchronize()
@inline UT.sync_device!(::ROCBackend) = AMDGPU.synchronize()

#####
##### Static device arrays and field layouts
#####

const KernelAdaptor = AMDGPU.Runtime.Adaptor

function Adapt.adapt_structure(to::KernelAdaptor, a::UT.StaticStridesOffsetArray{T, N, S, O}) where {T, N, S, O}
    p = Adapt.adapt(to, parent(a))
    amd_kernels_enabled[] && p isa ROCDeviceArray{T, N} && isbitstype(T) && return UT.rewrap(a, StaticDeviceArray{T, N, S}(pointer(p)))
    p isa UT.AlignedPitchedParent3DDev{T, S, <:Any, O} && return UT.adapt_parent_dev_to_offset(p)
    p isa UT.ColumnBlockedParent3DDev{T, <:Any, S} && return UT.adapt_colblk_parent_dev_to_offset(p, Val(O))
    return UT.rewrap(a, p)
end

for Layout in (:AlignedPitchedOffsetArray, :AlignedPitchedParent3D, :ColumnBlockedOffsetArray, :ColumnBlockedParent3D,
               :AoSoA32zTupleArray, :AoSoA32zSliceArray, :AoS2ColumnBlockedOffsetArray)
    @eval Adapt.adapt_structure(to::KernelAdaptor, a::UT.$Layout) = UT.device_view(a, pointer(Adapt.adapt(to, a.storage)))
end

# These device arrays hold only a pointer, so converting them again leaves them as they are
for DeviceArray in (:AlignedPitchedDeviceArray, :ColumnBlockedDeviceArray, :AoSoA32zDeviceTupleArray,
                    :AoSoA32zDeviceSliceArray, :AoS2ColumnBlockedDeviceArray)
    @eval Adapt.adapt_structure(::KernelAdaptor, a::UT.$DeviceArray) = a
end

@device_override AC.architecture(::StaticDeviceArray) = ROCGPU()
@device_override @inline UT.static_arrayref(a::StaticDeviceArray{T}, i::Integer) where T = Base.unsafe_load(a.ptr, i, datatype_alignment(T))
@device_override @inline UT.static_arrayset(a::StaticDeviceArray{T}, v::T, i::Integer) where T = (Base.unsafe_store!(a.ptr, v, i, datatype_alignment(T)); a)

@inline UT.table_base(A::ROCDeviceArray{<:UT.CachedTableEntry, <:Any, AMDGPU.Device.AS.Global}, base::Integer) = UT.packed_table_pointer(pointer(A, base))

function GD.allocate_field_data(arch::ROCGPU, ::Type{FT}, Tsz::NTuple{3, Int}, offsets::NTuple{3, Int}) where FT
    context = GD.current_field_layout()
    layout = isnothing(context) || context.layout === :default ? GD.gpu_layout_mode() : context.layout
    return allocate_roc_layout(arch, FT, Tsz, offsets, layout)
end

GD.allocate_column_blocked_data(arch::ROCGPU, ::Type{FT}, Tsz::NTuple{3, Int}, offsets::NTuple{3, Int}; compressed::Bool = false) where FT =
    allocate_roc_layout(arch, FT, Tsz, offsets, :column_blocked)

# Column blocks are as wide as a wavefront
allocate_roc_layout(arch, ::Type{FT}, Tsz, offsets, layout) where FT =
    UT.allocate_layout((T, dims...) -> zeros(arch, T, dims...), FT, Tsz, offsets, amd_kernels_enabled[] ? layout : :legacy; W = KernelInterface.sub_group_size(arch.device))

#####
##### Kernels for wavefronts of 64 work items
#####

# Each wavefront covers 64 consecutive cells along x
@inline UT.workgroup_layout(::ROCBackend, grid_size) =
    StaticSize(amd_kernels_enabled[] ? wavefront_workgroup(grid_size...) : UT.heuristic_workgroup(grid_size...))

wavefront_workgroup(Wx) = UT.heuristic_workgroup(Wx)
wavefront_workgroup(Wx, Wy, Wz...) = Wx >= 64 && Wy > 1 ? (64, min(4, Wy)) : UT.heuristic_workgroup(Wx, Wy, Wz...)

# A wavefront of 64 lanes holds two groups of 32 lanes, and each lane gets the mask of its own group
@inline lane_group_mask(wavefront_mask::UInt64, lane) = (wavefront_mask >> (lane & 0x20)) % UInt32

@device_override @inline UT.warp_ballot(predicate::Bool) = lane_group_mask(AMDGPU.Device.ballot(predicate), AMDGPU.Device.activelane())
UT.supports_warp_compaction(::ROCGPU) = true

# The division of `BackendOptimizedDivision` without a method for the backend
struct GenericFastDivision <: UT.NewtonDivConfig end
@inline UT.newton_div(::Type{GenericFastDivision}, a, b) = Base.FastMath.div_fast(a, b)

AD.default_weno_weight_computation(::ROCGPU) = amd_kernels_enabled[] ? UT.BackendOptimizedDivision : GenericFastDivision

@device_override @inline UT.newton_div(::Type{UT.BackendOptimizedDivision}, a, b) = a * fast_inv_amdgpu(b)
@device_override @inline UT.fast_rcp_f32(x::Float32) = fast_inv_amdgpu(x)

# `v_rcp_f64` has a relative error of about 2^-24, which a single cubic iteration reduces to rounding errors
@inline function fast_inv_amdgpu(a::Float64)
    inv_a = ccall("llvm.amdgcn.rcp.f64", llvmcall, Float64, (Float64,), a)
    e = fma(inv_a, -a, one(a))
    e = fma(e, e, e)
    return fma(e, inv_a, inv_a)
end

# `v_rcp_f32` is accurate to 1 ULP
@inline fast_inv_amdgpu(a::Float32) = ccall("llvm.amdgcn.rcp.f32", llvmcall, Float32, (Float32,), a)

# Other number types have no approximate reciprocal instruction
@inline fast_inv_amdgpu(a) = inv(a)

#####
##### HIP graph capture
#####

UT.supports_graphs(::ROCGPU) = amd_kernels_enabled[]
UT.is_capturing_graph(::ROCGPU) = AMDGPU.is_capturing()
UT.graph_handle_type(::ROCGPU) = HIP.HIPGraphExec

const HIP_CAPTURE_ERROR_CODES = (HIP.hipErrorStreamCaptureUnsupported,
                                 HIP.hipErrorStreamCaptureInvalidated,
                                 HIP.hipErrorStreamCaptureImplicit,
                                 HIP.hipErrorCapturedEvent)

is_hip_capture_error(err) = err isa HIP.HIPError && err.code in HIP_CAPTURE_ERROR_CODES

record_hip_graph(f) =
    UT.record_graph(f, body -> HIP.capture(body; flags = HIP.hipStreamCaptureModeThreadLocal, throw_error = false), is_hip_capture_error)

function UT.capture_graph(::ROCGPU, f)
    graph = record_hip_graph(f)
    return isnothing(graph) ? nothing : HIP.instantiate(graph)
end

function UT.update_graph(::ROCGPU, exec::HIP.HIPGraphExec, f)
    graph = record_hip_graph(f)
    isnothing(graph) && return nothing
    updated = try
        HIP.update(exec, graph; throw_error = false)
    catch err
        # AMDGPU.jl checks the status of `hipGraphExecUpdate`, which throws even when `throw_error = false`
        err isa HIP.HIPError && err.code == HIP.hipErrorGraphExecUpdateFailure ? false : rethrow()
    end
    return updated ? exec : HIP.instantiate(graph)
end

UT.launch_graph(::ROCGPU, exec::HIP.HIPGraphExec) = (HIP.launch(exec); nothing)

end # module
