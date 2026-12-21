const TMA_BLOCK_WIDTH          = 32
const TMA_BLOCK_HEIGHT         = 8
const TMA_TILE_WIDTH           = TMA_BLOCK_WIDTH + 2 * WENO5_HALO_WIDTH
const TMA_TILE_HEIGHT          = TMA_BLOCK_HEIGHT + 2 * WENO5_HALO_WIDTH
const TMA_BOX_WIDTH            = 40
const TMA_CLUSTER_BOX_WIDTH    = 72
const TMA_SMEM_HEIGHT          = 16
const TMA_DESCRIPTOR_CACHE_MAX = 256

use_tma_weno5()         = get(ENV, "OCEANANIGANS_WENO5_TMA", "0") == "1"
use_tma_cluster_weno5() = get(ENV, "OCEANANIGANS_WENO5_TMA_CLUSTER", "0") == "1"

const HAS_CUDA_TMA = isdefined(CUDA, :CuTensorMap3D) &&
                     isdefined(CUDA, :tma_load_3d!) &&
                     isdefined(CUDA, :mbarrier_expect_tx!) &&
                     isdefined(CUDA, :mbarrier_init!) &&
                     isdefined(CUDA, :mbarrier_wait!) &&
                     isdefined(CUDA, :grid_constant_pointer) &&
                     isdefined(CUDA, :shared_u32_ptr)

const HAS_CUDA_TMA_CLUSTER = HAS_CUDA_TMA &&
                             isdefined(CUDA, :tma_load_3d_multicast!) &&
                             isdefined(CUDA, :mbarrier_init_cluster_fence) &&
                             isdefined(CUDA, :cluster_arrive) &&
                             isdefined(CUDA, :cluster_wait) &&
                             isdefined(CUDA, :blockIdxInCluster) &&
                             isdefined(CUDA, :clusterIdx)

@static if HAS_CUDA_TMA

const TMA_DESCRIPTOR_CACHE_LOCK = ReentrantLock()
const TMA_DESCRIPTOR_CACHE = Dict{Tuple{Int, UInt64, NTuple{3, Int}, NTuple{3, Int}}, Any}()

function cached_tma_descriptor(field, box_dims::NTuple{3, Int})
    storage = parent(field.data)
    dims = size(storage)
    key = (CUDA.deviceid(CUDA.device()), UInt64(pointer(storage)), dims, box_dims)
    entry = lock(TMA_DESCRIPTOR_CACHE_LOCK) do
        cached = get(TMA_DESCRIPTOR_CACHE, key, nothing)
        isnothing(cached) || return cached
        length(TMA_DESCRIPTOR_CACHE) >= TMA_DESCRIPTOR_CACHE_MAX && empty!(TMA_DESCRIPTOR_CACHE)
        descriptor = CUDA.CuTensorMap3D(storage; box_dims)
        raw = (; descriptor.desc, descriptor.global_dims, descriptor.global_strides,
                 descriptor.box_dims, descriptor.swizzle, descriptor.l2_promotion, descriptor.oob_fill)
        TMA_DESCRIPTOR_CACHE[key] = raw
        return raw
    end
    return CUDA.CuTensorMap3D{Float32, typeof(storage)}(entry.desc, storage, entry.global_dims, entry.global_strides,
                                                        entry.box_dims, entry.swizzle, entry.l2_promotion, entry.oob_fill)
end

function tma_field_supported(grid, scheme, field)
    eltype(scheme) === Float32 || return false
    Hx, Hy, Hz = GD.halo_size(grid)
    Hx ≥ GD.required_halo_size_x(scheme) && Hy ≥ GD.required_halo_size_y(scheme) && Hz ≥ GD.required_halo_size_z(scheme) || return false
    field isa FD.Field{GD.Center, GD.Center, GD.Center} || return false
    field.indices === (Colon(), Colon(), Colon()) || return false
    (field.grid === grid || (GD.halo_size(field.grid) == GD.halo_size(grid) && field.grid == grid)) || return false
    field.data isa UT.StaticStridesOffsetArray{Float32, 3, <:Any, <:Any, <:CuArray{Float32, 3}} || return false
    storage = parent(field.data)
    row_bytes = size(storage, 1) * sizeof(Float32)
    return (row_bytes % 16 == 0) && (UInt64(pointer(storage)) % UInt64(16) == UInt64(0))
end

function tma_zstream_supported(grid, schemes::NTuple{K, AD.WENO{3}}, fields::NTuple{K, Any}) where K
    (1 ≤ K ≤ 4) || return false
    grid isa GD.AbstractUnderlyingGrid || return false
    (grid isa AD.XFG || grid isa AD.YFG || grid isa AD.ZFG) && return false
    eltype(grid) === Float32 || return false
    UT.worksize(grid) == size(grid) || return false
    for m in 1:K
        tma_field_supported(grid, schemes[m], fields[m]) || return false
    end
    return true
end

@inline tma_field_offsets(::UT.StaticStridesOffsetArray{<:Any, 3, <:Any, O}) where O = O

@inline function tma_plane_shared_address(base_address::UInt32, buffer::Int32, slot::Int32, ::Val{box_width}) where box_width
    plane_bytes = Int32(box_width * TMA_SMEM_HEIGHT * sizeof(Float32))
    return base_address + UInt32(((slot - Int32(1)) * Int32(2) + (buffer - Int32(1))) * plane_bytes)
end

@inline issue_tma_loads_step!(base_address::UInt32, ::Tuple{}, ::Tuple{}, origin_x::Int32, origin_y::Int32, k::Int32, buffer::Int32, slot::Int32, barrier_address::UInt32, box_width::Val, cluster_mode::Val, is_issuer::Bool) = nothing

@inline function issue_tma_loads_step!(base_address::UInt32, pointers::Tuple{Any, Vararg}, fields::Tuple{Any, Vararg},
                                       origin_x::Int32, origin_y::Int32, k::Int32, buffer::Int32, slot::Int32,
                                       barrier_address::UInt32, box_width::Val, ::Val{false}, is_issuer::Bool)
    Ox, Oy, Oz = tma_field_offsets(first(fields))
    cx = origin_x - Int32(WENO5_HALO_WIDTH) - Int32(Ox)
    cy = origin_y - Int32(WENO5_HALO_WIDTH) - Int32(Oy)
    cz = k - Int32(1) - Int32(Oz)
    shared_address = tma_plane_shared_address(base_address, buffer, slot, box_width)
    CUDA.tma_load_3d!(shared_address, first(pointers), cx, cy, cz, barrier_address)
    return issue_tma_loads_step!(base_address, Base.tail(pointers), Base.tail(fields),
                                 origin_x, origin_y, k, buffer, slot + Int32(1), barrier_address, box_width, Val(false), is_issuer)
end

@static if HAS_CUDA_TMA_CLUSTER
    @inline function issue_tma_loads_step!(base_address::UInt32, pointers::Tuple{Any, Vararg}, fields::Tuple{Any, Vararg},
                                           origin_x::Int32, origin_y::Int32, k::Int32, buffer::Int32, slot::Int32,
                                           barrier_address::UInt32, box_width::Val, ::Val{true}, is_issuer::Bool)
        if is_issuer
            Ox, Oy, Oz = tma_field_offsets(first(fields))
            cx = origin_x - Int32(WENO5_HALO_WIDTH) - Int32(Ox)
            cy = origin_y - Int32(WENO5_HALO_WIDTH) - Int32(Oy)
            cz = k - Int32(1) - Int32(Oz)
            shared_address = tma_plane_shared_address(base_address, buffer, slot, box_width)
            CUDA.tma_load_3d_multicast!(shared_address, first(pointers), cx, cy, cz, barrier_address, UInt16(0x0003))
        end
        return issue_tma_loads_step!(base_address, Base.tail(pointers), Base.tail(fields),
                                     origin_x, origin_y, k, buffer, slot + Int32(1), barrier_address, box_width, Val(true), is_issuer)
    end
end

@inline function issue_tma_plane_batch!(base_address::UInt32, pointers::Tuple, fields::Tuple,
                                        origin_x::Int32, origin_y::Int32, k::Int32, buffer::Int32, barrier_address::UInt32,
                                        box_width::Val, cluster_mode::Val, is_leader::Bool, is_issuer::Bool, transfer_bytes::Int32)
    if is_leader
        CUDA.mbarrier_expect_tx!(barrier_address, transfer_bytes)
        issue_tma_loads_step!(base_address, pointers, fields, origin_x, origin_y, k, buffer, Int32(1), barrier_address, box_width, cluster_mode, is_issuer)
    end
    return nothing
end

@inline tma_sync_after_init(::Val{false}) = CUDA.sync_threads()
@inline tma_sync_after_read(::Val{false}) = CUDA.sync_threads()
@inline tma_sync_before_exit(::Val{false}) = nothing

@static if HAS_CUDA_TMA_CLUSTER
    @inline function tma_sync_after_init(::Val{true})
        CUDA.mbarrier_init_cluster_fence()
        CUDA.cluster_arrive()
        CUDA.cluster_wait()
        return nothing
    end

    @inline function tma_sync_after_read(::Val{true})
        CUDA.cluster_arrive()
        CUDA.cluster_wait()
        return nothing
    end

    @inline function tma_sync_before_exit(::Val{true})
        CUDA.cluster_arrive()
        CUDA.cluster_wait()
        return nothing
    end
end

@inline tma_tile_direction_stencil(tiles, sx, sy, buffer, slot, ::Val{1}) =
    @inbounds (tiles[sx - 3, sy, buffer, slot], tiles[sx - 2, sy, buffer, slot], tiles[sx - 1, sy, buffer, slot],
               tiles[sx,     sy, buffer, slot], tiles[sx + 1, sy, buffer, slot], tiles[sx + 2, sy, buffer, slot],
               tiles[sx + 3, sy, buffer, slot])

@inline tma_tile_direction_stencil(tiles, sx, sy, buffer, slot, ::Val{2}) =
    @inbounds (tiles[sx, sy - 3, buffer, slot], tiles[sx, sy - 2, buffer, slot], tiles[sx, sy - 1, buffer, slot],
               tiles[sx, sy,     buffer, slot], tiles[sx, sy + 1, buffer, slot], tiles[sx, sy + 2, buffer, slot],
               tiles[sx, sy + 3, buffer, slot])

@inline function tma_tile_face_flux(i, j, k, grid, scheme::AD.WENO{3}, dir, ψ, c, ũ, M, c₀)
    ψₛ = AD.extrapolate_stencil(ψ, i, j, k, grid, scheme, dir, (GD.Center(), GD.Center(), GD.Center()), c)
    return M * AD.weno_reconstruct_stencil(ψₛ, grid, scheme, AD.bias(ũ))
end

@inline function tma_tile_face_flux(i, j, k, grid, scheme::AD.BoundsPreservingWENO5, dir, ψ, c, ũ, M, c₀)
    ψₛ = AD.extrapolate_stencil(ψ, i, j, k, grid, scheme, dir, (GD.Center(), GD.Center(), GD.Center()), c)
    cᴿ = AD.weno_reconstruct_stencil(ψₛ, grid, scheme, AD.bias(ũ))
    θ = scheme.bounds.limiter
    θ₀ = ifelse(ũ > 0, @inbounds(θ[AD.shifted_indices(i, j, k, dir, -1)...]), @inbounds(θ[i, j, k]))
    return M * AD.rescaled_reconstruction(cᴿ, c₀, θ₀)
end

@inline function tma_direction_divergence(i, j, k, sx, sy, buffer, slot, grid, scheme, c, tiles, metrics, dir)
    M⁻, M⁺, u⁻, u⁺ = metrics
    c₁, c₂, c₃, c₄, c₅, c₆, c₇ = tma_tile_direction_stencil(tiles, sx, sy, buffer, slot, dir)
    i⁺, j⁺, k⁺ = AD.shifted_indices(i, j, k, dir, 1)
    F⁺ = tma_tile_face_flux(i⁺, j⁺, k⁺, grid, scheme, dir, (c₂, c₃, c₄, c₅, c₆, c₇), c, u⁺, M⁺, ifelse(u⁺ > 0, c₄, c₅))
    F⁻ = tma_tile_face_flux(i,  j,  k,  grid, scheme, dir, (c₁, c₂, c₃, c₄, c₅, c₆), c, u⁻, M⁻, ifelse(u⁻ > 0, c₃, c₄))
    return F⁺ - F⁻
end

@inline tma_horizontal_flux_div_step(i, j, k, sx, sy, buffer, slot, grid, ::Tuple{}, ::Tuple{}, tiles, x_metrics, y_metrics) = ()

@inline function tma_horizontal_flux_div_step(i, j, k, sx, sy, buffer, slot, grid, schemes::Tuple, fields::Tuple, tiles, x_metrics, y_metrics)
    scheme = first(schemes)
    c = first(fields)
    dx = tma_direction_divergence(i, j, k, sx, sy, buffer, slot, grid, scheme, c, tiles, x_metrics, Val(1))
    dy = tma_direction_divergence(i, j, k, sx, sy, buffer, slot, grid, scheme, c, tiles, y_metrics, Val(2))
    return (dx + dy,
            tma_horizontal_flux_div_step(i, j, k, sx, sy, buffer, slot + 1, grid, Base.tail(schemes), Base.tail(fields), tiles, x_metrics, y_metrics)...)
end

@inline tma_load_origin_x(block_origin_x::Int32, ::Val{false}) = block_origin_x
@inline tma_tile_x(tx::Int, ::Val{false}) = tx + WENO5_HALO_WIDTH
@inline tma_is_issuer(is_leader::Bool, ::Val{false}) = is_leader

@static if HAS_CUDA_TMA_CLUSTER
    @inline tma_load_origin_x(block_origin_x::Int32, ::Val{true}) = (Int32(CUDA.clusterIdx().x) - Int32(1)) * Int32(2 * TMA_BLOCK_WIDTH)
    @inline tma_tile_x(tx::Int, ::Val{true}) = (Int(CUDA.blockIdxInCluster().x) - 1) * TMA_BLOCK_WIDTH + tx + WENO5_HALO_WIDTH
    @inline tma_is_issuer(is_leader::Bool, ::Val{true}) = is_leader && (CUDA.blockIdxInCluster().x == Int32(1))
end

@inline function tma_zstream_batched_weno5_body!(Gs::NTuple{K, Any}, grid, schemes::NTuple{K, Any},
                                                 ρ, u, v, w, offset, fields::NTuple{K, Any},
                                                 sign::Val, accumulate::Val,
                                                 box_width::Val{BW}, cluster_mode::Val{CM},
                                                 pointers::NTuple{K, UInt64}) where {K, BW, CM}
    tiles = CUDA.CuStaticSharedArray(Float32, (BW, TMA_SMEM_HEIGHT, 2, K), Val(128))
    barriers = CUDA.CuStaticSharedArray(UInt64, 2, Val(8))

    base_address = CUDA.shared_u32_ptr(pointer(tiles))
    first_barrier = CUDA.shared_u32_ptr(pointer(barriers))
    second_barrier = first_barrier + UInt32(sizeof(UInt64))
    transfer_bytes = Int32(K * BW * TMA_TILE_HEIGHT * sizeof(Float32))

    tx = Int(CUDA.threadIdx().x)
    ty = Int(CUDA.threadIdx().y)
    is_leader = (tx == 1) & (ty == 1)
    is_issuer = tma_is_issuer(is_leader, cluster_mode)

    block_origin_x = (Int32(CUDA.blockIdx().x) - Int32(1)) * Int32(TMA_BLOCK_WIDTH)
    block_origin_y = (Int32(CUDA.blockIdx().y) - Int32(1)) * Int32(TMA_BLOCK_HEIGHT)
    load_origin_x = tma_load_origin_x(block_origin_x, cluster_mode)

    i = Int(block_origin_x) + tx
    j = Int(block_origin_y) + ty
    Nx, Ny, Nz = size(grid)
    in_bounds = (i ≤ Nx) & (j ≤ Ny)
    clamped_i = min(i, Nx)
    clamped_j = min(j, Ny)
    sx = tma_tile_x(tx, cluster_mode)
    sy = ty + WENO5_HALO_WIDTH

    if is_leader
        CUDA.mbarrier_init!(first_barrier, Int32(1))
        CUDA.mbarrier_init!(second_barrier, Int32(1))
    end
    tma_sync_after_init(cluster_mode)

    # Prologue: prefetch k = 1 into buffer 1 while priming vertical z-stencils
    issue_tma_plane_batch!(base_address, pointers, fields, load_origin_x, block_origin_y, Int32(1), Int32(1), first_barrier,
                           box_width, cluster_mode, is_leader, is_issuer, transfer_bytes)

    stencils = AD.init_z6_stencils(clamped_i, clamped_j, fields)
    θ⁻ = AD.load_z_limiters(clamped_i, clamped_j, 0, schemes)
    θ⁰ = AD.load_z_limiters(clamped_i, clamped_j, 1, schemes)
    F⁻ = AD.face_streaming_z_fluxes(clamped_i, clamped_j, 1, grid, schemes, ρ, w, offset, fields, stencils, θ⁻, θ⁰)

    first_parity = Int32(0)
    second_parity = Int32(0)
    current_buffer = Int32(1)

    for k in 1:Nz
        next_buffer = Int32(3) - current_buffer
        current_barrier = ifelse(current_buffer == Int32(1), first_barrier, second_barrier)
        next_barrier = ifelse(current_buffer == Int32(1), second_barrier, first_barrier)

        if k < Nz
            issue_tma_plane_batch!(base_address, pointers, fields, load_origin_x, block_origin_y, Int32(k + 1), next_buffer, next_barrier,
                                   box_width, cluster_mode, is_leader, is_issuer, transfer_bytes)
        end

        current_parity = ifelse(current_buffer == Int32(1), first_parity, second_parity)
        CUDA.mbarrier_wait!(current_barrier, current_parity)
        if current_buffer == Int32(1)
            first_parity = first_parity ⊻ Int32(1)
        else
            second_parity = second_parity ⊻ Int32(1)
        end

        if in_bounds
            x_metrics = AD.load_x_face_metrics(i, j, k, grid, ρ, u)
            y_metrics = AD.load_y_face_metrics(i, j, k, grid, ρ, v)
            totals = tma_horizontal_flux_div_step(i, j, k, sx, sy, Int(current_buffer), 1, grid, schemes, fields, tiles, x_metrics, y_metrics)

            stencils = AD.advance_z6_stencils(i, j, k, stencils, fields)
            θ⁺ = AD.load_z_limiters(i, j, k + 1, schemes)
            F⁺ = AD.face_streaming_z_fluxes(i, j, k + 1, grid, schemes, ρ, w, offset, fields, stencils, θ⁰, θ⁺)

            V⁻¹ = V⁻¹ᶜᶜᶜ(i, j, k, grid)
            AD.batch_store_zstream!(i, j, k, V⁻¹, Gs, totals, F⁻, F⁺, sign, accumulate)
            F⁻ = F⁺
            θ⁰ = θ⁺
        end

        if k < Nz
            tma_sync_after_read(cluster_mode)
        end
        current_buffer = next_buffer
    end

    tma_sync_before_exit(cluster_mode)
    return nothing
end

# Explicit positional CGridConstant parameters so GPUCompiler traces each descriptor directly
function _cuda_tma_zstream_batched_weno5!(Gs::NTuple{1, Any}, grid, schemes::NTuple{1, Any}, ρ, u, v, w, offset, fields::NTuple{1, Any},
                                          sign::Val, accumulate::Val, box_width::Val, cluster_mode::Val, tmap₁)
    tma_zstream_batched_weno5_body!(Gs, grid, schemes, ρ, u, v, w, offset, fields, sign, accumulate, box_width, cluster_mode,
                                    (CUDA.grid_constant_pointer(tmap₁),))
    return nothing
end

function _cuda_tma_zstream_batched_weno5!(Gs::NTuple{2, Any}, grid, schemes::NTuple{2, Any}, ρ, u, v, w, offset, fields::NTuple{2, Any},
                                          sign::Val, accumulate::Val, box_width::Val, cluster_mode::Val, tmap₁, tmap₂)
    tma_zstream_batched_weno5_body!(Gs, grid, schemes, ρ, u, v, w, offset, fields, sign, accumulate, box_width, cluster_mode,
                                    (CUDA.grid_constant_pointer(tmap₁), CUDA.grid_constant_pointer(tmap₂)))
    return nothing
end

function _cuda_tma_zstream_batched_weno5!(Gs::NTuple{3, Any}, grid, schemes::NTuple{3, Any}, ρ, u, v, w, offset, fields::NTuple{3, Any},
                                          sign::Val, accumulate::Val, box_width::Val, cluster_mode::Val, tmap₁, tmap₂, tmap₃)
    tma_zstream_batched_weno5_body!(Gs, grid, schemes, ρ, u, v, w, offset, fields, sign, accumulate, box_width, cluster_mode,
                                    (CUDA.grid_constant_pointer(tmap₁), CUDA.grid_constant_pointer(tmap₂), CUDA.grid_constant_pointer(tmap₃)))
    return nothing
end

function _cuda_tma_zstream_batched_weno5!(Gs::NTuple{4, Any}, grid, schemes::NTuple{4, Any}, ρ, u, v, w, offset, fields::NTuple{4, Any},
                                          sign::Val, accumulate::Val, box_width::Val, cluster_mode::Val, tmap₁, tmap₂, tmap₃, tmap₄)
    tma_zstream_batched_weno5_body!(Gs, grid, schemes, ρ, u, v, w, offset, fields, sign, accumulate, box_width, cluster_mode,
                                    (CUDA.grid_constant_pointer(tmap₁), CUDA.grid_constant_pointer(tmap₂),
                                     CUDA.grid_constant_pointer(tmap₃), CUDA.grid_constant_pointer(tmap₄)))
    return nothing
end

function AD.launch_zstream_batched_weno5!(arch::CUDAGPU, Gs::NTuple{K, Any}, grid, schemes::NTuple{K, AD.WENO{3}},
                                          ρ, u, v, w, offset, fields::NTuple{K, Any},
                                          sign::Val, accumulate::Val; workgroup = AD.advection_workgroup(arch)) where K
    capability = CUDA.capability(CUDA.device())
    if use_tma_weno5() && capability ≥ v"9.0" && tma_zstream_supported(grid, schemes, fields)
        Nx, Ny, _ = size(grid)
        threads = (TMA_BLOCK_WIDTH, TMA_BLOCK_HEIGHT)
        blocks = (cld(Nx, TMA_BLOCK_WIDTH), cld(Ny, TMA_BLOCK_HEIGHT))
        @static if HAS_CUDA_TMA_CLUSTER
            if use_tma_cluster_weno5() && (capability == v"9.0" || (v"10.0" ≤ capability < v"12.0")) && (blocks[1] % 2 == 0)
                box_dims = (TMA_CLUSTER_BOX_WIDTH, TMA_TILE_HEIGHT, 1)
                tmaps = map(field -> cached_tma_descriptor(field, box_dims), fields)
                GC.@preserve fields tmaps begin
                    CUDA.@cuda threads=threads blocks=blocks clustersize=(2, 1, 1) always_inline=true _cuda_tma_zstream_batched_weno5!(
                        Gs, grid, schemes, ρ, u, v, w, offset, fields, sign, accumulate,
                        Val(TMA_CLUSTER_BOX_WIDTH), Val(true), tmaps...)
                end
                return nothing
            end
        end

        box_dims = (TMA_BOX_WIDTH, TMA_TILE_HEIGHT, 1)
        tmaps = map(field -> cached_tma_descriptor(field, box_dims), fields)
        GC.@preserve fields tmaps begin
            CUDA.@cuda threads=threads blocks=blocks always_inline=true _cuda_tma_zstream_batched_weno5!(
                Gs, grid, schemes, ρ, u, v, w, offset, fields, sign, accumulate,
                Val(TMA_BOX_WIDTH), Val(false), tmaps...)
        end
        return nothing
    end

    launch!(arch, grid, :xy, AD._zstream_batched_flux_divergence!,
            Gs, grid, schemes, ρ, u, v, w, offset, fields, sign, accumulate; workgroup)
    return nothing
end

end # @static if HAS_CUDA_TMA
