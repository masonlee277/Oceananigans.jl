using Oceananigans.Utils: configure_kernel

"""
$(TYPEDSIGNATURES)

Construct preconfigured boundary condition kernels for a given `data` array, `grid`,
and the provided `bcs` (a FieldBoundaryConditions` object).
Return a new `FieldBoundaryConditions` object with the preconfigured kernels and
ordered boundary conditions.
"""
Base.@constprop :aggressive function construct_boundary_conditions_kernels(bcs::FieldBoundaryConditions,
                                                                           data::AbstractOffsetArray,
                                                                           grid::AbstractGrid,
                                                                           loc, indices)

    kernels!, ordered_bcs = fill_halo_kernels(bcs, data, grid, loc, indices)
    regularized_bcs = FieldBoundaryConditions(bcs.west, bcs.east, bcs.south, bcs.north,
                                              bcs.bottom, bcs.top, bcs.immersed,
                                              kernels!, ordered_bcs)
    return regularized_bcs
end

# If the bcs are nothing or missing... they remain nothing or missing
construct_boundary_conditions_kernels(::Nothing, data, grid, loc, indices) = nothing
construct_boundary_conditions_kernels(::Missing, data, grid, loc, indices) = missing

# Select the valid BC out of a tuple to configure the kernel
@inline select_bc(bcs::Tuple) = @inbounds bcs[1]
@inline select_bc(bcs::Tuple{<:Nothing, <:BoundaryCondition}) = @inbounds bcs[2]
@inline select_bc(bcs::Tuple{<:BoundaryCondition, <:Nothing}) = @inbounds bcs[1]
@inline select_bc(bcs::BoundaryCondition) = bcs

@inline function fill_halo_kernels(bcs::FieldBoundaryConditions, data::AbstractOffsetArray, grid::AbstractGrid, loc, indices)
    sides, ordered_bcs = permute_boundary_conditions(bcs)
    reduced_dims = reduced_dimensions(loc)
    names = map(side_name, sides)

    kernels! = map(sides, ordered_bcs) do side, side_bcs
        bc      = select_bc(side_bcs)
        size    = fill_halo_size(data, side, indices, bc, loc, grid)
        offset  = fill_halo_offset(size, side, indices)
        size, offset = connected_fill_extent(side, bc, size, offset, indices, loc, grid)
        if side isa SouthAndNorth && bc isa PBC && overwrites_corners(last(sides), last(ordered_bcs), indices)
            periodic_south_and_north_fill_without_corners(grid, size, data)
        else
            fill_halo_kernel(side, bc, grid, size, offset, data, reduced_dims)
        end
    end

    ordered_halo_bcs = map(side_bcs -> map(halo_fill_bc, side_bcs), ordered_bcs)
    return NamedTuple{names}(kernels!), NamedTuple{names}(ordered_halo_bcs)
end

# Whether the fill of `side` with `bcs` writes all cells of the west and east halos, corners included
@inline overwrites_corners(side, bcs, indices) = false
@inline overwrites_corners(::WestAndEast, ::Tuple{PBC, PBC}, ::Tuple{Colon, Colon, Colon}) = skip_overwritten_corners()

"""
    skip_overwritten_corners()

Whether periodic south and north fills leave out the corners that a later west and east fill overwrites.
Listing `F107` in the environment variable `AEOLUS_INFRA_DISABLE` when Julia starts turns it off.
"""
skip_overwritten_corners() = true

# Flux halo filling reflects the boundary cell and never reads the flux condition
@inline halo_fill_bc(bc) = bc
@inline halo_fill_bc(::FBC) = NoFluxBoundaryCondition()

# Direction spanned by the first index of a lateral fill kernel
@inline tangential_dimension(::WEB) = 2
@inline tangential_dimension(::SNB) = 1

connected_fill_extent(side, bc, size, offset, indices, loc, grid) = size, offset
connected_fill_extent(side::Union{WEB, SNB}, ::PBC, size, offset, indices, loc, grid) = size, offset

# Extent for lateral fills that also cover the Connected halo along the boundary. Only needed for horizontal boundaries
connected_fill_extent(side::Union{WEB, SNB}, bc, size, offset, indices, loc, grid) = tangential_extent(connected_range, side, size, offset, indices, loc, grid)

function tangential_extent(tangential_range, side, size, offset, indices, loc, grid)
    d = tangential_dimension(side)

    if !(indices[d] isa Colon) # Windowed fields... we bypass
        return size, offset
    end

    tangential_size, vertical_size = size # The vertical direction is always the last
    _, vertical_offset = offset

    range = tangential_range(loc[d], topology(grid, d), tangential_size, halo_size(grid, d))
    new_size   = (length(range),    vertical_size)
    new_offset = (first(range) - 1, vertical_offset)

    return new_size, new_offset
end

@inline reduced_dimension(::Nothing, dim) = (dim,)
@inline reduced_dimension(loc, dim) = ()
@inline reduced_dimensions(loc) = (reduced_dimension(loc[1], 1)..., reduced_dimension(loc[2], 2)..., reduced_dimension(loc[3], 3)...)

@inline get_boundary_kernels(bcs::NoKernelFBC, data, grid, loc, indices) = fill_halo_kernels(bcs, data, grid, loc, indices)
@inline get_boundary_kernels(bcs, args...) = bcs.kernels, bcs.ordered_bcs

@inline periodic_size(c, dim1, dim2, size) = size

@inline function periodic_size(c, dim1, dim2, ::Symbol)
    parent_size = size(parent(c))
    return (parent_size[dim1], parent_size[dim2])
end

# Windowed fields (from `view(field, indices...)`) have offsets equal to the kernel
# launch offset in windowed dimensions, and negative ones elsewhere; subtracting the positive part
# avoids double-counting the launch offset and leaves only windows starting at a non-positive index.
@inline periodic_offset(c, dim1, dim2, kernel_offset) = (min(kernel_offset[1], 0), min(kernel_offset[2], 0))

@inline periodic_offset(c, dim1, dim2, ::Symbol) = (0, 0)

####
#### Fill halo configured kernels
####

const NoBC = Union{Nothing, Missing}

@inline fill_halo_kernel(value, bc::NoBC, args...) = nothing

@inline kernel_parameters(size, offset) = KernelParameters(size, offset)
@inline kernel_parameters(size::Symbol, offset) = size

#####
##### Two-sided fill halo kernels
#####

@inline fill_halo_kernel(::WestAndEast, bc::BoundaryCondition, grid, size, offset, data, reduced_dimensions) =
    configure_kernel(architecture(grid), grid, kernel_parameters(size, offset), _fill_west_and_east_halo!; reduced_dimensions)[1]

@inline fill_halo_kernel(::SouthAndNorth, bc::BoundaryCondition, grid, size, offset, data, reduced_dimensions) =
    configure_kernel(architecture(grid), grid, kernel_parameters(size, offset), _fill_south_and_north_halo!; reduced_dimensions)[1]

@inline fill_halo_kernel(::BottomAndTop, bc::BoundaryCondition, grid, size, offset, data, reduced_dimensions) =
    configure_kernel(architecture(grid), grid, kernel_parameters(size, offset), _fill_bottom_and_top_halo!; reduced_dimensions)[1]

#####
##### One-sided fill halo kernels
#####

@inline fill_halo_kernel(::West, bc::BoundaryCondition, grid, size, offset, data, reduced_dimensions) =
    configure_kernel(architecture(grid), grid, kernel_parameters(size, offset), _fill_only_west_halo!; reduced_dimensions)[1]

@inline fill_halo_kernel(::East, bc::BoundaryCondition, grid, size, offset, data, reduced_dimensions) =
    configure_kernel(architecture(grid), grid, kernel_parameters(size, offset), _fill_only_east_halo!; reduced_dimensions)[1]

@inline fill_halo_kernel(::South, bc::BoundaryCondition, grid, size, offset, data, reduced_dimensions) =
    configure_kernel(architecture(grid), grid, kernel_parameters(size, offset), _fill_only_south_halo!; reduced_dimensions)[1]

@inline fill_halo_kernel(::North, bc::BoundaryCondition, grid, size, offset, data, reduced_dimensions) =
    configure_kernel(architecture(grid), grid, kernel_parameters(size, offset), _fill_only_north_halo!; reduced_dimensions)[1]

@inline fill_halo_kernel(::Bottom, bc::BoundaryCondition, grid, size, offset, data, reduced_dimensions) =
    configure_kernel(architecture(grid), grid, kernel_parameters(size, offset), _fill_only_bottom_halo!; reduced_dimensions)[1]

@inline fill_halo_kernel(::Top, bc::BoundaryCondition, grid, size, offset, data, reduced_dimensions) =
    configure_kernel(architecture(grid), grid, kernel_parameters(size, offset), _fill_only_top_halo!; reduced_dimensions)[1]

#####
##### Periodic fill halo kernels (Always two-sided)
#####

# `data` is an array or a tuple of arrays that don't know their shape on the device. This is its own parent: `(1, 1, 1)`
# is the first element in memory. `Ny` is the size in `y`, the only one that a kernel asks for.
struct ParentIndices{Ny, C, O}
    data :: C
    offsets :: O
    ParentIndices(data, offsets, ::Val{Ny}) where Ny = new{Ny, typeof(data), typeof(offsets)}(data, offsets)
end

Adapt.adapt_structure(to, c::ParentIndices{Ny}) where Ny = ParentIndices(adapt(to, c.data), c.offsets, Val(Ny))

@inline Base.parent(c::ParentIndices) = c
@inline periodic_array_size(::ParentIndices{Ny}, dim) where Ny = Ny

Base.@propagate_inbounds Base.getindex(c::ParentIndices, i, j, k) = c.data[((i, j, k) .+ c.offsets)...]
Base.@propagate_inbounds Base.setindex!(c::ParentIndices, value, i, j, k) = c.data[((i, j, k) .+ c.offsets)...] = value

# Data whose kernel also writes to the padding next to the halos
struct PaddedRows{C}
    data :: C
end

Adapt.adapt_structure(to, c::PaddedRows) = without_shape(adapt(to, c.data))

"""
    periodic_fill_width(arch, data, N, H)

How many cells on either side of the `N` interior ones a periodic fill in `x` writes on `arch`: the halo `H`, or more if
they complete the sectors of the memory and lie in padding that belongs to the same row of `data`.
"""
@inline periodic_fill_width(arch, data, N, H) = H

# `shape` holds the offsets of the filled cells, the size of the data in `y` and whether the fill writes to padding, or is
# `nothing` if the `kernel` gets the shape from the data.
# `worksize` is `nothing` if it is part of the type of the `kernel`.
struct PeriodicFillHalo{K, S, W, N, H}
    kernel :: K
    shape :: S
    worksize :: W
    PeriodicFillHalo(kernel, shape, worksize, ::Val{N}, ::Val{H}) where {N, H} =
        new{typeof(kernel), typeof(shape), typeof(worksize), N, H}(kernel, shape, worksize)
end

@inline with_shape(c, ::Nothing) = c
@inline with_shape(c, (offsets, Ny, writes_padding)::Tuple) = ParentIndices(with_padding(c, writes_padding), offsets, Ny)

@inline with_padding(c, ::Val{false}) = c
@inline with_padding(c, ::Val{true}) = PaddedRows(c)
@inline with_padding(c::Tuple, ::Val{true}) = map(PaddedRows, c)

@inline fill_periodic_halos!(c, pfh::PeriodicFillHalo{K, S, W, N, H}) where {K, S, W, N, H} =
    pfh.kernel(with_shape(c, pfh.shape), Val(N), Val(H); ndrange = pfh.worksize)

@inline function fill_halo_kernel(side::WestAndEast, bc::PBC, grid, size, offset, data, reduced_dimensions)
    yz_size = periodic_size(data, 2, 3, size)
    yz_offset = periodic_offset(data, 2, 3, offset)
    arch, N, H = architecture(grid), Base.size(grid, 1), halo_size(grid, 1)
    width = yz_offset == (0, 0) ? periodic_fill_width(child_architecture(arch), data, N, H) : H
    offsets = OffsetArrays.offsets(data) .- (width - H, 0, 0)
    return periodic_fill_halo(side, arch, grid, data, offsets, yz_size, yz_offset, N, width,
                              _fill_periodic_west_and_east_halo!, _fill_periodic_west_and_east_halo_linear!)
end

@inline function fill_halo_kernel(side::SouthAndNorth, bc::PBC, grid, size, offset, data, reduced_dimensions)
    xz_size = periodic_size(data, 1, 3, size)
    xz_offset = periodic_offset(data, 1, 3, offset)
    return periodic_fill_halo(side, architecture(grid), grid, data, OffsetArrays.offsets(data), xz_size, xz_offset,
                              Base.size(grid, 2), halo_size(grid, 2),
                              _fill_periodic_south_and_north_halo!, _fill_periodic_south_and_north_halo_expanded!)
end

@inline function periodic_south_and_north_fill_without_corners(grid, size, data)
    offsets = (0, Base.tail(OffsetArrays.offsets(data))...)
    return periodic_fill_halo(SouthAndNorth(), architecture(grid), grid, data, offsets, (Base.size(grid, 1), size[2]), (0, 0),
                              Base.size(grid, 2), halo_size(grid, 2),
                              _fill_periodic_south_and_north_halo!, _fill_periodic_south_and_north_halo_expanded!)
end

@inline function fill_halo_kernel(side::BottomAndTop, bc::PBC, grid, size, offset, data, reduced_dimensions)
    xy_size = periodic_size(data, 1, 2, size)
    xy_offset = periodic_offset(data, 1, 2, offset)
    return periodic_fill_halo(side, architecture(grid), grid, data, OffsetArrays.offsets(data), xy_size, xy_offset,
                              Base.size(grid, 3), halo_size(grid, 3),
                              _fill_periodic_bottom_and_top_halo!, _fill_periodic_bottom_and_top_halo_expanded!)
end

@inline function periodic_fill_halo(side, arch, grid, data, offsets, plane_size, plane_offset, N, H, plane_kernel!, gpu_kernel!)
    on_gpu = child_architecture(arch) isa GPU
    other_cells = offsets != OffsetArrays.offsets(data)
    writes_padding = first(offsets) < first(OffsetArrays.offsets(data))
    shape = other_cells || on_gpu && canonical_arrays_enabled() ? (offsets, Val(size(data, 2)), Val(writes_padding)) : nothing
    if on_gpu && plane_offset == (0, 0) && H <= N
        # H <= N keeps interior reads disjoint from halo writes across parallel halo threads
        worksize = side isa WestAndEast ? (H * plane_size[1] * plane_size[2],) : (plane_size[1], H * plane_size[2])
        kernel = configure_kernel(arch, grid, worksize, gpu_kernel!)[1]
        if canonical_dispatch_enabled() # one compiled kernel for fields of any height
            kernel = gpu_kernel!(kernel.backend, workgroupsize(kernel)(), DynamicSize())
            return PeriodicFillHalo(kernel, shape, worksize, Val(N), Val(H))
        end
    else
        kernel = configure_kernel(arch, grid, kernel_parameters(plane_size, plane_offset), plane_kernel!)[1]
    end
    return PeriodicFillHalo(kernel, shape, nothing, Val(N), Val(H))
end

#####
##### Distributed Boundary Conditions
#####

# A struct to hold the side of the fill_halo kernel
# These are defined in `src/DistributedComputations/halo_communication.jl`
struct DistributedFillHalo{S}
    side :: S
end

for Side in (:WestAndEast, :SouthAndNorth, :BottomAndTop, :West, :East, :South, :North, :Bottom, :Top)
    @eval fill_halo_kernel(::$Side, bc::DCBC, grid, size, offset, data, reduced_dimensions) = DistributedFillHalo($Side())
end

#####
##### MultiRegion Boundary Conditions
#####

# A struct to hold the side of the fill_halo kernel
# These are defined in `src/MultiRegion/multi_region_boundary_conditions.jl`
struct MultiRegionFillHalo{S}
    side :: S
end

for Side in (:WestAndEast, :SouthAndNorth, :BottomAndTop, :West, :East, :South, :North, :Bottom, :Top)
    @eval fill_halo_kernel(::$Side, bc::MCBC, grid, size, offset, data, reduced_dimensions) =  MultiRegionFillHalo($Side())
end

#####
##### PeriodicFillHalo dispatch
#####

@inline fill_halo_event!(c, pfh::PeriodicFillHalo, bcs::Tuple{Any, Any}, loc, grid, args...; kwargs...) = fill_periodic_halos!(c, pfh)
@inline fill_halo_event!(c, pfh::PeriodicFillHalo, bcs::Tuple{Any}, loc, grid, args...; kwargs...) = fill_periodic_halos!(c, pfh)
