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
using Oceananigans.Operators: Axᶠᶜᶜ, Ayᶜᶠᶜ, V⁻¹ᶜᶜᶜ
using Oceananigans.Solvers: Solvers as SO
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

@inline function cp_async_wait_group()
    Base.llvmcall(
        """
        call void asm sideeffect "cp.async.wait_group 0;", "~{memory}"()
        ret void
        """,
        Cvoid, Tuple{})
    return nothing
end

@inline function load_chunk_scalar_async!(tile, parent_array, tile_column, tile_row, destination_index,
                                          parent_column, parent_row, parent_columns, plane_stride_offset,
                                          row_in_bounds, ::Val{vector_length}) where vector_length
    FT = eltype(tile)
    element_bytes = Val(sizeof(FT))
    @inbounds for offset in 0:(vector_length - 1)
        column = tile_column + offset
        if column ≤ ASYNC_TILE_WIDTH
            source_column = parent_column + offset
            if row_in_bounds & (1 ≤ source_column) & (source_column ≤ parent_columns)
                source_index = source_column + (parent_row - 1) * parent_columns + plane_stride_offset
                cp_async_ca_shared_global(pointer(tile, destination_index + offset), pointer(parent_array, source_index), element_bytes)
            else
                tile[column, tile_row] = zero(FT)
            end
        end
    end
    return nothing
end

@inline function load_horizontal_tile_async!(tile, field_data::UT.StaticStridesOffsetArray{FT, 3, S, O},
                                             origin_column, origin_row, vertical_index, thread_linear_index) where {FT, S, O}
    parent_columns, parent_rows, _ = S
    column_offset, row_offset, plane_offset = O
    parent_array = parent(field_data)
    parent_plane = vertical_index - plane_offset
    plane_stride_offset = (parent_plane - 1) * parent_columns * parent_rows

    vector_length = 16 ÷ sizeof(FT)
    chunks_per_row = cld(ASYNC_TILE_WIDTH, vector_length)
    total_chunks = chunks_per_row * ASYNC_TILE_HEIGHT
    thread_count = ASYNC_BLOCK_WIDTH * ASYNC_BLOCK_HEIGHT

    chunk_index = thread_linear_index
    while chunk_index < total_chunks
        tile_row = chunk_index ÷ chunks_per_row + 1
        chunk_column = chunk_index % chunks_per_row
        tile_column = chunk_column * vector_length + 1
        global_column = origin_column + tile_column - WENO5_HALO_WIDTH
        global_row = origin_row + tile_row - WENO5_HALO_WIDTH
        parent_column = global_column - column_offset
        parent_row = global_row - row_offset
        destination_index = tile_column + (tile_row - 1) * ASYNC_TILE_STRIDE
        row_in_bounds = (1 ≤ parent_row) & (parent_row ≤ parent_rows)
        vector_in_bounds = row_in_bounds & (tile_column + vector_length - 1 ≤ ASYNC_TILE_WIDTH) &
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
            load_chunk_scalar_async!(tile, parent_array, tile_column, tile_row, destination_index,
                                     parent_column, parent_row, parent_columns, plane_stride_offset,
                                     row_in_bounds, Val(vector_length))
        end

        chunk_index += thread_count
    end

    return nothing
end

@inline tile_direction_stencil(tile, cx, cy, ::Val{1}) = @inbounds (tile[cx - 3, cy], tile[cx - 2, cy], tile[cx - 1, cy], tile[cx, cy], tile[cx + 1, cy], tile[cx + 2, cy], tile[cx + 3, cy])
@inline tile_direction_stencil(tile, cx, cy, ::Val{2}) = @inbounds (tile[cx, cy - 3], tile[cx, cy - 2], tile[cx, cy - 1], tile[cx, cy], tile[cx, cy + 1], tile[cx, cy + 2], tile[cx, cy + 3])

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

    load_horizontal_tile_async!(tile, c, i₀, j₀, k, (ty - 1) * ASYNC_BLOCK_WIDTH + (tx - 1))

    # All threads in the CTA execute commit, wait, and barrier unconditionally
    cp_async_commit_group()
    cp_async_wait_group()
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

function async_horizontal_tile_supported(grid, scheme, c)
    grid isa GD.AbstractUnderlyingGrid || return false
    (grid isa AD.XFG || grid isa AD.YFG) && return false
    c isa FD.Field{GD.Center, GD.Center, GD.Center} || return false
    c.indices === (Colon(), Colon(), Colon()) || return false
    (c.grid === grid || (GD.halo_size(c.grid) == GD.halo_size(grid) && c.grid == grid)) || return false
    Hx, Hy, _ = GD.halo_size(grid)
    Hx ≥ GD.required_halo_size_x(scheme) && Hy ≥ GD.required_halo_size_y(scheme) || return false
    return c.data isa UT.StaticStridesOffsetArray{<:Union{Float32, Float64}, 3, <:Any, <:Any, <:CuArray}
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

end # module OceananigansCUDAExt
