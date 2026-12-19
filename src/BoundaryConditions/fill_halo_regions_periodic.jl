#####
##### Periodic boundary condition kernels
#####

@kernel function _fill_periodic_west_and_east_halo!(c, ::Val{N}, ::Val{H}) where {N, H}
    j, k = @index(Global, NTuple)
    fill_periodic_west_and_east_halo!(j, k, c, Val(N), Val(H))
end

@inline periodic_array_size(c, dim) = size(c, dim)
@inline periodic_array_size(c::Tuple, dim) = size(first(c), dim)

@kernel function _fill_periodic_west_and_east_halo_linear!(c, ::Val{N}, ::Val{H}) where {N, H}
    n  = @index(Global, Linear)
    n₀ = n - 1
    i  = rem(n₀, H) + 1
    jk = fld(n₀, H)
    Cy = periodic_array_size(c, 2)
    j  = rem(jk, Cy) + 1
    k  = fld(jk, Cy) + 1
    fill_periodic_west_and_east_halo!(i, j, k, c, Val(N), Val(H))
end

@kernel function _fill_periodic_south_and_north_halo!(c, ::Val{N}, ::Val{H}) where {N, H}
    i, k = @index(Global, NTuple)
    fill_periodic_south_and_north_halo!(i, k, c, Val(N), Val(H))
end

@kernel function _fill_periodic_south_and_north_halo_expanded!(c, ::Val{N}, ::Val{H}) where {N, H}
    i, jk = @index(Global, NTuple)
    j = rem(jk - 1, H) + 1
    k = fld(jk - 1, H) + 1
    fill_periodic_south_and_north_halo!(i, j, k, c, Val(N), Val(H))
end

@kernel function _fill_periodic_bottom_and_top_halo!(c, ::Val{N}, ::Val{H}) where {N, H}
    i, j = @index(Global, NTuple)
    fill_periodic_bottom_and_top_halo!(i, j, c, Val(N), Val(H))
end

@kernel function _fill_periodic_bottom_and_top_halo_expanded!(c, ::Val{N}, ::Val{H}) where {N, H}
    i, jk = @index(Global, NTuple)
    k = rem(jk - 1, H) + 1
    j = fld(jk - 1, H) + 1
    fill_periodic_bottom_and_top_halo!(i, j, k, c, Val(N), Val(H))
end

@inline function fill_periodic_west_and_east_halo!(i, j, k, c, ::Val{N}, ::Val{H}) where {N, H}
    @inbounds begin
        parent(c)[i, j, k]     = parent(c)[N+i, j, k] # west
        parent(c)[N+H+i, j, k] = parent(c)[H+i, j, k] # east
    end
    return nothing
end

@inline function fill_periodic_south_and_north_halo!(i, j, k, c, ::Val{N}, ::Val{H}) where {N, H}
    @inbounds begin
        parent(c)[i, j, k]     = parent(c)[i, N+j, k] # south
        parent(c)[i, N+H+j, k] = parent(c)[i, H+j, k] # north
    end
    return nothing
end

@inline function fill_periodic_bottom_and_top_halo!(i, j, k, c, ::Val{N}, ::Val{H}) where {N, H}
    @inbounds begin
        parent(c)[i, j, k]     = parent(c)[i, j, N+k] # bottom
        parent(c)[i, j, N+H+k] = parent(c)[i, j, H+k] # top
    end
    return nothing
end

@inline function fill_periodic_west_and_east_halo!(j, k, c, ::Val{N}, ::Val{H}) where {N, H}
    for i = 1:H
        fill_periodic_west_and_east_halo!(i, j, k, c, Val(N), Val(H))
    end
    return nothing
end

@inline function fill_periodic_south_and_north_halo!(i, k, c, ::Val{N}, ::Val{H}) where {N, H}
    for j = 1:H
        fill_periodic_south_and_north_halo!(i, j, k, c, Val(N), Val(H))
    end
    return nothing
end

@inline function fill_periodic_bottom_and_top_halo!(i, j, c, ::Val{N}, ::Val{H}) where {N, H}
    for k = 1:H
        fill_periodic_bottom_and_top_halo!(i, j, k, c, Val(N), Val(H))
    end
    return nothing
end
