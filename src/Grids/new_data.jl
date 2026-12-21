#####
##### Creating offset arrays for field data by dispatching on architecture.
#####

"""
Return a range of indices for a field located at either cell `Center`s or `Face`s along a
grid dimension which is `Periodic`, or cell `Center`s for a grid dimension
that has an extended topology.
The dimension has length `N` and `H` halo points.
"""
offset_indices(loc, topo, N, H=0) = 1 - H : N + H

"""
Return a range of indices for a field located at cell `Face`s along a grid dimension which
has an extended topology and has length `N` and with halo points `H`.
"""
offset_indices(::Face, ::FaceExtendedTopology, N, H=0) = 1 - H : N + H + 1

"""
Return a range of indices for a field along a 'reduced' dimension.
"""
offset_indices(::Nothing, topo, N, H=0) = 1:1

offset_indices(ℓ,         topo, N, H, ::Colon) = offset_indices(ℓ, topo, N, H)
offset_indices(ℓ,         topo, N, H, r::AbstractUnitRange) = r
offset_indices(::Nothing, topo, N, H, ::AbstractUnitRange) = 1:1

instantiate(T::Type) = T()
instantiate(t) = t

# The type parameter for indices helps / encourages the compiler to fully type infer `offset_data`
function offset_data(underlying_data::A, loc, topo, N, H, indices::T=default_indices(length(loc))) where {A<:AbstractArray, T}

    ii = ntuple(Val(length(N))) do i
        Base.@_inline_meta
        @inbounds offset_indices(instantiate(loc[i]), instantiate(topo[i]), N[i], H[i], indices[i])
    end

    # Add extra indices for arrays of higher dimension than loc, topo, etc.
    # Use the "`ntuple` trick" so the compiler can infer the type of `extra_ii`
    extra_ii = ntuple(Val(ndims(underlying_data)-length(ii))) do i
        Base.@_inline_meta
        @inbounds axes(underlying_data, i+length(ii))
    end

    return StaticStridesOffsetArray(underlying_data, map(r -> first(r) - 1, (ii..., extra_ii...))...)
end

"""
$(SIGNATURES)

Return a `StaticStridesOffsetArray` that maps to `underlying_data` in memory, with offset indices
appropriate for the `data` of a field on a `grid` of `size(grid)` and located at `loc`.
"""
offset_data(underlying_data::AbstractArray, grid::AbstractGrid, loc, indices=default_indices(length(loc))) =
    offset_data(underlying_data, loc, topology(grid), size(grid), halo_size(grid), indices)

const FIELD_LAYOUT_KEY = :oceananigans_field_layout
const GPU_LAYOUT_MODE = Ref{Symbol}(:legacy)
const VMM_COMPRESS_MODE = Ref{Symbol}(:off)

gpu_layout_mode() = GPU_LAYOUT_MODE[]
vmm_compress_mode() = VMM_COMPRESS_MODE[]

function set_gpu_layout_mode!(mode::Symbol)
    mode in (:legacy, :aligned_pitched, :column_blocked) ||
        throw(ArgumentError("GPU layout mode must be :legacy, :aligned_pitched, or :column_blocked; got $(repr(mode))"))
    GPU_LAYOUT_MODE[] = mode
    return mode
end

function set_vmm_compress_mode!(mode::Symbol)
    mode in (:off, :sel48, :sel72, :all) ||
        throw(ArgumentError("VMM compression mode must be :off, :sel48, :sel72, or :all; got $(repr(mode))"))
    VMM_COMPRESS_MODE[] = mode
    return mode
end

function init_field_layout_modes!()
    layout_env = lowercase(strip(get(ENV, "OCEANANIGANS_GPU_LAYOUT", "legacy")))
    GPU_LAYOUT_MODE[] = if layout_env in ("aligned_pitched", "aligned", "l1_aligned")
        :aligned_pitched
    elseif layout_env in ("column_blocked", "colblk32z")
        :column_blocked
    else
        :legacy
    end

    vmm_env = lowercase(strip(get(ENV, "OCEANANIGANS_VMM_COMPRESS", "off")))
    VMM_COMPRESS_MODE[] = if vmm_env == "sel48"
        :sel48
    elseif vmm_env == "sel72"
        :sel72
    elseif vmm_env in ("all", "on", "true", "1")
        :all
    else
        :off
    end
    return nothing
end

@inline current_field_layout() = get(task_local_storage(), FIELD_LAYOUT_KEY, nothing)

"""
$(TYPEDSIGNATURES)

Execute `f()` with a scoped field storage layout (`:default`, `:legacy`, `:aligned_pitched`,
or `:column_blocked`) and optional VMM hardware compression hint for fields allocated inside `f`.
"""
function with_field_layout(f::F, layout::Symbol; compressed::Bool = false) where F
    layout in (:default, :legacy, :aligned_pitched, :column_blocked) ||
        throw(ArgumentError("Field layout must be :default, :legacy, :aligned_pitched, or :column_blocked; got $(repr(layout))"))
    tls = task_local_storage()
    had_previous = haskey(tls, FIELD_LAYOUT_KEY)
    previous = had_previous ? tls[FIELD_LAYOUT_KEY] : nothing
    tls[FIELD_LAYOUT_KEY] = (; layout, compressed)
    try
        return f()
    finally
        if had_previous
            tls[FIELD_LAYOUT_KEY] = previous
        else
            delete!(tls, FIELD_LAYOUT_KEY)
        end
    end
end

@inline function field_data_offsets(loc, topo, N, H, indices)
    return ntuple(Val(length(N))) do i
        Base.@_inline_meta
        @inbounds first(offset_indices(instantiate(loc[i]), instantiate(topo[i]), N[i], H[i], indices[i])) - 1
    end
end

allocate_field_data(arch, ::Type{FT}, Tsz, offsets) where FT =
    StaticStridesOffsetArray(zeros(arch, FT, Tsz...), offsets...)

allocate_column_blocked_data(arch, ::Type{FT}, Tsz, offsets; compressed::Bool = false) where FT =
    StaticStridesOffsetArray(zeros(arch, FT, Tsz...), offsets...)

allocate_vmm_field_data(arch, ::Type{FT}, Tsz, offsets; layout::Symbol = :default) where FT =
    StaticStridesOffsetArray(zeros(arch, FT, Tsz...), offsets...)

function allocate_column_blocked_data(grid::AbstractGrid, loc, indices = default_indices(length(loc));
                                      compressed::Bool = false)
    topo = topology(grid)
    sz = size(grid)
    halo_sz = halo_size(grid)
    validated = validate_indices(indices, loc, topo, sz, halo_sz)
    Tsz = total_size(loc, topo, sz, halo_sz, validated)
    offsets = field_data_offsets(loc, topo, sz, halo_sz, validated)
    return allocate_column_blocked_data(architecture(grid), eltype(grid), Tsz, offsets; compressed)
end

function allocate_vmm_field_data(grid::AbstractGrid, loc, indices = default_indices(length(loc));
                                 layout::Symbol = :default)
    topo = topology(grid)
    sz = size(grid)
    halo_sz = halo_size(grid)
    validated = validate_indices(indices, loc, topo, sz, halo_sz)
    Tsz = total_size(loc, topo, sz, halo_sz, validated)
    offsets = field_data_offsets(loc, topo, sz, halo_sz, validated)
    return allocate_vmm_field_data(architecture(grid), eltype(grid), Tsz, offsets; layout)
end

"""
$(TYPEDSIGNATURES)

Return an offset array of zeros of float type `FT` on `arch`itecture,
with indices corresponding to a field on a `grid` of `size(grid)` and located at `loc`.
"""
function new_data(::Type{FT}, arch, loc, topo, sz, halo_sz, indices=default_indices(length(loc))) where FT
    indices = validate_indices(indices, loc, topo, sz, halo_sz)
    Tsz = total_size(loc, topo, sz, halo_sz, indices)
    offsets = field_data_offsets(loc, topo, sz, halo_sz, indices)
    return allocate_field_data(arch, FT, Tsz, offsets)
end

new_data(::Type{FT}, grid::AbstractGrid, loc, indices=default_indices(length(loc))) where FT =
    new_data(FT, architecture(grid), loc, topology(grid), size(grid), halo_size(grid), indices)

new_data(grid::AbstractGrid, loc, indices=default_indices) = new_data(eltype(grid), grid, loc, indices)
