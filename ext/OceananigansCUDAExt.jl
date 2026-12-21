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
using SparseArrays: SparseMatrixCSC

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
using Oceananigans.Utils: Utils as UT, apply_regionally!, launch!, linear_expand, __linear_ndrange, MappedCompilerMetadata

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

@inline function load_chunk_scalar_async!(tile, parent_array, tile_column, destination_index,
                                          parent_column, parent_row, parent_columns, plane_stride_offset,
                                          row_in_bounds, ::Val{tile_width}, ::Val{vector_length}) where {tile_width, vector_length}
    FT = eltype(tile)
    element_bytes = Val(sizeof(FT))
    @inbounds for offset in 0:(vector_length - 1)
        column = tile_column + offset
        if column ≤ tile_width
            source_column = parent_column + offset
            if row_in_bounds & (1 ≤ source_column) & (source_column ≤ parent_columns)
                source_index = source_column + (parent_row - 1) * parent_columns + plane_stride_offset
                cp_async_ca_shared_global(pointer(tile, destination_index + offset), pointer(parent_array, source_index), element_bytes)
            else
                tile[destination_index + offset] = zero(FT)
            end
        end
    end
    return nothing
end

@inline function load_tile_async!(tile, field_data::UT.StaticStridesOffsetArray{FT, 3, S, O},
                                  origin_column, origin_row, vertical_index, thread_linear_index, buffer_offset,
                                  ::Val{thread_count}, ::Val{tile_width}, ::Val{tile_height}, ::Val{tile_stride},
                                  ::Val{halo_x}, ::Val{halo_y}) where {FT, S, O, thread_count, tile_width, tile_height, tile_stride, halo_x, halo_y}
    parent_columns, parent_rows, _ = S
    column_offset, row_offset, plane_offset = O
    parent_array = parent(field_data)
    parent_plane = vertical_index - plane_offset
    plane_stride_offset = (parent_plane - 1) * parent_columns * parent_rows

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
            source_index = parent_column + (parent_row - 1) * parent_columns + plane_stride_offset
            destination_pointer = pointer(tile, destination_index)
            source_pointer = pointer(parent_array, source_index)
            sixteen_byte_aligned = ((reinterpret(UInt64, destination_pointer) | reinterpret(UInt64, source_pointer)) & UInt64(15)) == UInt64(0)
            if sixteen_byte_aligned
                cp_async_ca_shared_global(destination_pointer, source_pointer, Val(16))
                used_vector = true
            end
        end

        if !used_vector
            load_chunk_scalar_async!(tile, parent_array, tile_column, destination_index,
                                     parent_column, parent_row, parent_columns, plane_stride_offset,
                                     row_in_bounds, Val(tile_width), Val(vector_length))
        end

        chunk_index += thread_count
    end

    return nothing
end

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

function _cuda_async_horizontal_weno5_flux_divergence!(divergence, grid, scheme, u, v, c::UT.StaticStridesOffsetArray{FT, 3},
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
    return field.data isa UT.StaticStridesOffsetArray{<:Union{Float32, Float64}, 3, <:Any, <:Any, <:CuArray}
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
            divergence, grid, scheme, u, v, c, accumulate)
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

@inline momentum_async_vertical_transport(i, j, k, start_x, grid, ::FD.ZeroField, direction, previous, tx, in_bounds, ::Type{FT}) where FT = zero(FT), previous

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
                                                     ϕ::UT.StaticStridesOffsetArray{FT, 3},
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
        divergence, grid, scheme, direction, U, V, W, vertical_velocity, ϕ, offsets, include_vertical, accumulate)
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

end # module OceananigansCUDAExt
