#####
##### Periodic boundary condition kernels
#####
##### The kernels count indices from the first element of the parent of `c`. Adding the `offsets` of `c`
##### gives the indices of `c`.
#####

@kernel function _fill_periodic_west_and_east_halo!(c, offsets, ::Val{N}, ::Val{H}) where {N, H}
    j, k = @index(Global, NTuple)
    fill_periodic_west_and_east_halo!(j, k, c, offsets, Val(N), Val(H))
end

# `Cy` is the size of `c` in `y`
@kernel function _fill_periodic_west_and_east_halo_linear!(c, offsets, ::Val{Cy}, ::Val{N}, ::Val{H}) where {Cy, N, H}
    n  = @index(Global, Linear)
    n₀ = n - 1
    i  = rem(n₀, H) + 1
    jk = fld(n₀, H)
    j  = rem(jk, Cy) + 1
    k  = fld(jk, Cy) + 1
    fill_periodic_west_and_east_halo!(i, j, k, c, offsets, Val(N), Val(H))
end

@kernel function _fill_periodic_south_and_north_halo!(c, offsets, ::Val{N}, ::Val{H}) where {N, H}
    i, k = @index(Global, NTuple)
    fill_periodic_south_and_north_halo!(i, k, c, offsets, Val(N), Val(H))
end

@kernel function _fill_periodic_south_and_north_halo_expanded!(c, offsets, ::Val{N}, ::Val{H}) where {N, H}
    i, jk = @index(Global, NTuple)
    j = rem(jk - 1, H) + 1
    k = fld(jk - 1, H) + 1
    fill_periodic_south_and_north_halo!(i, j, k, c, offsets, Val(N), Val(H))
end

@kernel function _fill_periodic_bottom_and_top_halo!(c, offsets, ::Val{N}, ::Val{H}) where {N, H}
    i, j = @index(Global, NTuple)
    fill_periodic_bottom_and_top_halo!(i, j, c, offsets, Val(N), Val(H))
end

@kernel function _fill_periodic_bottom_and_top_halo_expanded!(c, offsets, ::Val{N}, ::Val{H}) where {N, H}
    i, jk = @index(Global, NTuple)
    k = rem(jk - 1, H) + 1
    j = fld(jk - 1, H) + 1
    fill_periodic_bottom_and_top_halo!(i, j, k, c, offsets, Val(N), Val(H))
end

@inline function fill_periodic_west_and_east_halo!(i, j, k, c, offsets, ::Val{N}, ::Val{H}) where {N, H}
    i, j, k = (i, j, k) .+ offsets
    @inbounds begin
        c[i, j, k]     = c[N+i, j, k] # west
        c[N+H+i, j, k] = c[H+i, j, k] # east
    end
    return nothing
end

@inline function fill_periodic_south_and_north_halo!(i, j, k, c, offsets, ::Val{N}, ::Val{H}) where {N, H}
    i, j, k = (i, j, k) .+ offsets
    @inbounds begin
        c[i, j, k]     = c[i, N+j, k] # south
        c[i, N+H+j, k] = c[i, H+j, k] # north
    end
    return nothing
end

@inline function fill_periodic_bottom_and_top_halo!(i, j, k, c, offsets, ::Val{N}, ::Val{H}) where {N, H}
    i, j, k = (i, j, k) .+ offsets
    @inbounds begin
        c[i, j, k]     = c[i, j, N+k] # bottom
        c[i, j, N+H+k] = c[i, j, H+k] # top
    end
    return nothing
end

@inline function fill_periodic_west_and_east_halo!(j, k, c, offsets, ::Val{N}, ::Val{H}) where {N, H}
    for i = 1:H
        fill_periodic_west_and_east_halo!(i, j, k, c, offsets, Val(N), Val(H))
    end
    return nothing
end

@inline function fill_periodic_south_and_north_halo!(i, k, c, offsets, ::Val{N}, ::Val{H}) where {N, H}
    for j = 1:H
        fill_periodic_south_and_north_halo!(i, j, k, c, offsets, Val(N), Val(H))
    end
    return nothing
end

@inline function fill_periodic_bottom_and_top_halo!(i, j, c, offsets, ::Val{N}, ::Val{H}) where {N, H}
    for k = 1:H
        fill_periodic_bottom_and_top_halo!(i, j, k, c, offsets, Val(N), Val(H))
    end
    return nothing
end
