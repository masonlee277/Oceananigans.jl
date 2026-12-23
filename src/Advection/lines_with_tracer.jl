#####
##### Leave out the lines of cells that hold none of a tracer
#####
##### Cloud, rain, dye or plankton are zero in most of a domain. A line is 32 cells along x, which one warp of a GPU
##### computes together. Before the limiters of a stage are computed, each line is asked whether it holds anything of a
##### tracer, and the answer is one bit. Limiters and fluxes read these bits before they load anything, and visit only
##### the lines where something can happen.
#####
##### Which lines can be left out follows from the limiter of a scheme whose lower bound is zero:
#####
#####   * in a cell with c = 0 the limiter is θ = |(0 - c) / (m - c - ε)| = 0, whatever the neighbors hold;
#####   * so the value at a face whose upwind cell has c = 0 is θ (ĉ - c) + c = 0, whatever the reconstruction ĉ is;
#####   * so the flux divergence is zero in a line if the line itself, the lines beside it in y and z, and the cells next
#####     to its two ends are zero. The rest of the stencil doesn't matter. (A halo cell
#####     below or above counts, too.)
#####
##### "Zero" are the bits of +0. The bits of a tracer are found when its limiter is computed and belong to the same
##### values as the limiter, which the fluxes need to be up to date anyway.
#####

using KernelAbstractions: @atomic

const LINE_LENGTH = 32
const OCCUPIED, REACHED = 1, 2        # places in the counts of `TracerLines`

@inline line_index(i) = (i - 1) >> 5 + 1
@inline holds_something(c) = reinterpret(Base.uinttype(typeof(c)), c) != 0

"""
    TracerLines(grid)

Which lines of $LINE_LENGTH cells along x hold something of a tracer (`occupied`), and which ones its advection can
reach (`reached`). Bit `k` of the 64-bit words of a line stands for level `k`. `counts` has the number of lines of
each kind.
"""
struct TracerLines{M, B, C}
    marks :: M     # (level, line, row): 1 if the line holds something, 2 if its first cell does, 4 if its last cell does
    occupied :: B  # (word, line, row)
    reached :: B
    counts :: C
end

function TracerLines(grid)
    Nx, Ny, Nz = size(grid)
    arch = architecture(grid)
    bits() = on_architecture(arch, zeros(UInt64, cld(Nz, 64), Nx ÷ LINE_LENGTH, Ny))
    marks = on_architecture(arch, zeros(UInt8, Nz, Nx ÷ LINE_LENGTH, Ny))
    return TracerLines(marks, bits(), bits(), on_architecture(arch, zeros(UInt32, 2)))
end

Adapt.adapt_structure(to, lines::TracerLines) =
    TracerLines(Adapt.adapt(to, lines.marks), Adapt.adapt(to, lines.occupied),
                Adapt.adapt(to, lines.reached), Adapt.adapt(to, lines.counts))

#####
##### Find the lines
#####

@inline store_mark!(lines, i, j, k, mark) = (@inbounds lines.marks[k, line_index(i), j] = mark; nothing)

# The threads of a warp have the cells of one line
@inline mark_lines!(i, j, k, ::Tuple{}, ::Tuple{}) = nothing
@inline function mark_lines!(i, j, k, lines::Tuple, fields::Tuple)
    cells = Utils.warp_ballot(holds_something(@inbounds first(fields)[i, j, k]))
    mark = UInt8(cells != 0) | UInt8(cells & 1) << 1 | UInt8(cells >> 31) << 2
    (i - 1) % LINE_LENGTH == 0 && store_mark!(first(lines), i, j, k, mark)
    return mark_lines!(i, j, k, Base.tail(lines), Base.tail(fields))
end

@kernel function _mark_lines!(lines, fields)
    i, j, k = @index(Global, NTuple)
    mark_lines!(i, j, k, lines, fields)
end

# Without warps, one thread for each line
@kernel function _mark_lines_one_by_one!(lines, c)
    line, j, k = @index(Global, NTuple)
    i₁ = LINE_LENGTH * (line - 1) + 1
    something = false
    for i in i₁:i₁+LINE_LENGTH-1
        something |= holds_something(@inbounds c[i, j, k])
    end
    first_cell = holds_something(@inbounds c[i₁, j, k])
    last_cell = holds_something(@inbounds c[i₁ + LINE_LENGTH - 1, j, k])
    store_mark!(lines, i₁, j, k, UInt8(something) | UInt8(first_cell) << 1 | UInt8(last_cell) << 2)
end

function mark_lines!(arch, grid, lines, fields)
    if supports_warp_compaction(arch)
        launch!(arch, grid, :xyz, _mark_lines!, lines, fields; workgroup = Val((LINE_LENGTH, 4)))
    else
        parameters = KernelParameters((size(grid, 1) ÷ LINE_LENGTH, size(grid, 2), size(grid, 3)), (0, 0, 0))
        foreach((l, c) -> launch!(arch, grid, parameters, _mark_lines_one_by_one!, l, c), lines, fields)
    end
    return nothing
end

# Levels `k₁` to `k₂` of a line, one bit each: `bit` of its marks
@inline function level_bits(marks, k₁, k₂, line, row, bit)
    word = zero(UInt64)
    for k in k₁:k₂
        word |= UInt64((@inbounds(marks[k, line, row]) >> bit) & 0x01) << (k - k₁)
    end
    return word
end

# Beyond a periodic boundary comes the line at the other end. What is beyond any other boundary isn't known, so
# something may come from there
@inline beside(n, N, ::Type{Periodic}) = (n < 1 ? n + N : n > N ? n - N : n), true
@inline beside(n, N, T) = clamp(n, 1, N), 1 <= n <= N

@inline bits_beside(marks, k₁, k₂, line, row, bit, known) =
    known ? level_bits(marks, k₁, k₂, line, row, bit) : ~zero(UInt64) >> (63 - (k₂ - k₁))

# Something can also come in through the bottom and the top, where a halo cell holds it
@inline function halo_holds_something(c, line, j, k)
    something = false
    for i in LINE_LENGTH*(line-1)+1:LINE_LENGTH*line
        something |= holds_something(@inbounds c[i, j, k])
    end
    return something
end

@inline find_reached_lines!(word, line, row, grid, ::Tuple{}, ::Tuple{}) = nothing
@inline function find_reached_lines!(word, line, row, grid, lines::Tuple, fields::Tuple)
    find_reached_lines!(word, line, row, grid, first(lines), first(fields))
    return find_reached_lines!(word, line, row, grid, Base.tail(lines), Base.tail(fields))
end

@inline function find_reached_lines!(word, line, row, grid::AbstractGrid{FT, TX, TY}, lines::TracerLines, c) where {FT, TX, TY}
    marks = lines.marks
    Nx, Ny, Nz = size(grid)
    k₁ = 64 * (word - 1) + 1
    k₂ = min(k₁ + 63, Nz)

    west,  west_known  = beside(line - 1, Nx ÷ LINE_LENGTH, TX)
    east,  east_known  = beside(line + 1, Nx ÷ LINE_LENGTH, TX)
    south, south_known = beside(row - 1, Ny, TY)
    north, north_known = beside(row + 1, Ny, TY)

    own = level_bits(marks, k₁, k₂, line, row, 0)
    below = UInt64(k₁ > 1  ? @inbounds(marks[k₁ - 1, line, row]) & 0x01 != 0 : halo_holds_something(c, line, row, 0))
    above = UInt64(k₂ < Nz ? @inbounds(marks[k₂ + 1, line, row]) & 0x01 != 0 : halo_holds_something(c, line, row, Nz + 1)) << (k₂ - k₁)
    inside = ~zero(UInt64) >> (63 - (k₂ - k₁))
    vertical = (own << 1 | below | own >> 1 | above) & inside

    @inbounds lines.occupied[word, line, row] = own
    @inbounds lines.reached[word, line, row] = own | vertical |
        bits_beside(marks, k₁, k₂, west, row, 2, west_known) | bits_beside(marks, k₁, k₂, east, row, 1, east_known) |
        bits_beside(marks, k₁, k₂, line, south, 0, south_known) | bits_beside(marks, k₁, k₂, line, north, 0, north_known)
    return nothing
end

@inline for_each_tracer(f::F, ::Tuple{}, args...) where F = nothing
@inline function for_each_tracer(f::F, lines::Tuple, args...) where F
    f(first(lines), args...)
    return for_each_tracer(f, Base.tail(lines), args...)
end

@inline reset_counts!(lines) = (@inbounds lines.counts[1] = lines.counts[2] = zero(UInt32); nothing)

@kernel function _find_reached_lines!(lines, fields, grid)
    word, line, row = @index(Global, NTuple)
    find_reached_lines!(word, line, row, grid, lines, fields)
    (word == 1) & (line == 1) & (row == 1) && for_each_tracer(reset_counts!, lines)
end

@inline function count_lines!(lines, row)
    occupied = reached = zero(UInt32)
    for line in axes(lines.occupied, 2), word in axes(lines.occupied, 1)
        occupied += count_ones(@inbounds lines.occupied[word, line, row]) % UInt32
        reached += count_ones(@inbounds lines.reached[word, line, row]) % UInt32
    end
    @inbounds @atomic lines.counts[1] += occupied
    @inbounds @atomic lines.counts[2] += reached
    return nothing
end

@kernel function _count_lines!(lines)
    row = @index(Global)
    for_each_tracer(count_lines!, lines, row)
end

"""
$(TYPEDSIGNATURES)

Find out which lines hold something of each of the `fields`, and which ones their advection can reach.
"""
function find_lines_with_tracer!(lines::Tuple, grid, fields::Tuple)
    arch = architecture(grid)
    mark_lines!(arch, grid, lines, fields)
    launch!(arch, grid, KernelParameters(size(first(lines).occupied), (0, 0, 0)), _find_reached_lines!, lines, fields, grid)
    launch!(arch, grid, KernelParameters((size(grid, 2),), (0,)), _count_lines!, lines)
    return nothing
end

#####
##### Is it worth it? A tracer alone takes longer than its share of a batch, because each has to load the velocities.
##### A kernel asks when it starts, so the choice also works in a graph that was recorded once.
#####

# Of each launch, one form runs and the other one returns at once. Visiting takes less time as long as no more than this
# share of the lines has something to do
@inline most_lines(::Val{OCCUPIED}) = 60        # percent
@inline most_lines(::Val{REACHED}) = 75
@inline total_count(::Tuple{}, ::Val) = 0
@inline total_count(counts::Tuple, ::Val{kind}) where kind = Int(@inbounds first(counts)[kind]) + total_count(Base.tail(counts), Val(kind))
@inline visit_lines(counts::NTuple{K, Any}, kind::Val, grid) where K =
    100 * total_count(counts, kind) <= most_lines(kind) * K * (prod(size(grid)) ÷ LINE_LENGTH)

#####
##### Visit the levels of a line whose bit is set
#####

@inline is_set(bits, k, line, row) = (@inbounds(bits[(k - 1) >> 6 + 1, line, row]) >> ((k - 1) & 63)) & 1 != 0

# `f(k, state)` for each level `k` of the line with a set bit, from the bottom to the top
@inline function visit_levels(f::F, state, bits, line, row) where F
    for word in axes(bits, 1)
        left = @inbounds bits[word, line, row]
        while left != 0
            state = f(64 * (word - 1) + trailing_zeros(left) + 1, state)
            left &= left - 1
        end
    end
    return state
end

@inline function lower_tracer_flux(i, j, k, grid, scheme, ρ, w, offset, c)
    wᵀ = add_vertical_offset(@inbounds(w[i, j, k]), offset, i, j, k)
    w̃ = explicit_velocity_scale_scalar(wᵀ, Δz⁻¹ᶜᶜᶠ(i, j, k, grid), time_discretization(scheme)) * wᵀ
    M = ℑzᵃᵃᶠ(i, j, k, grid, ρ) * Azᶜᶜᶠ(i, j, k, grid) * w̃
    return mask_vertical_tracer_flux(i, j, k, grid, M * upwind_reconstructed_tracer_z(i, j, k, grid, scheme, w̃, c))
end

@inline store_nothing_reached!(G, i, j, k, grid, sign, ::Val{true}) = nothing
@inline store_nothing_reached!(G, i, j, k, grid, sign, ::Val{false}) =
    store_flux_divergence!(G, i, j, k, zero(grid), sign, Val(false))

@kernel function _visit_flux_divergence!(G, grid, scheme, ρ, u, v, w, offset, c, reached, counts, sign::Val, accumulate::Val)
    i, j = @index(Global, NTuple)
    if visit_lines(counts, Val(REACHED), grid)
        line = line_index(i)
        for k in 1:size(grid, 3)
            is_set(reached, k, line, j) || store_nothing_reached!(G, i, j, k, grid, sign, accumulate)
        end
        # The flux through the top of a level is the one through the bottom of the next, if that is visited, too
        visit_levels((0, zero(grid)), reached, line, j) do k, (below, F)
            @inline
            F⁻ = below == k - 1 && k > 1 ? F : lower_tracer_flux(i, j, k, grid, scheme, ρ, w, offset, c)
            F⁺ = lower_tracer_flux(i, j, k + 1, grid, scheme, ρ, w, offset, c)
            # Both faces, and none from the thread beside this one (`SharedXFaces`): values that are computed for several
            # levels at the first level of a block would be missing where that level isn't visited
            dx = batch_flux_div_x(i, j, k, grid, (scheme,), ρ, u, (c,))
            total = only(batch_add_flux_div_y(i, j, k, grid, dx, (scheme,), ρ, v, (c,)))
            store_flux_divergence!(G, i, j, k, V⁻¹ᶜᶜᶜ(i, j, k, grid) * (total + (F⁺ - F⁻)), sign, accumulate)
            (k, F⁺)
        end
    end
end

# The limiter is computed in the first halo cells, too. Those of a periodic direction hold what the other end holds
@kernel function _visit_limiter!(θ, grid::AbstractGrid{FT, TX, TY}, scheme, c, occupied, counts) where {FT, TX, TY}
    shifted, row = @index(Global, NTuple)
    i, j = shifted - LINE_LENGTH, row - 1        # from a whole line of halo cells on, so that a warp has one line
    Nx, Ny, Nz = size(grid)
    if visit_lines(counts, Val(OCCUPIED), grid)
        line, line_known = beside(line_index(i), Nx ÷ LINE_LENGTH, TX)
        j′, row_known = beside(j, Ny, TY)
        has_limiter = (0 <= i) & (i <= Nx + 1) & (j <= Ny + 1)
        for k in 1:Nz
            visited = !(line_known & row_known) || is_set(occupied, k, line, j′)
            if has_limiter
                @inbounds θ[i, j, k] = visited ? bounds_preserving_limiter(i, j, k, grid, scheme, c) : zero(FT)
            end
        end
    end
end

#####
##### Launches
#####

@inline Utils.kernel_backend(arch, grid, ::typeof(_visit_flux_divergence!)) =
    Utils.with_kernel_hints(device(arch); Utils.division_hints()..., dual_scalar_slp = true, maxregs = 64)

@inline Utils.kernel_backend(arch, grid, ::typeof(_visit_limiter!)) =
    Utils.with_kernel_hints(device(arch); Utils.math_hints()...)

"""
    with_tracer_lines(scheme, grid)

The materialized `scheme` for a tracer that is zero in most of the domain, such as cloud, rain or dye: its limiter and
its fluxes leave out the lines of cells where they are zero, with the same result. A scheme that this isn't possible
for, see [`leaves_out_lines`](@ref), comes back as it is.
"""
with_tracer_lines(scheme, grid) = scheme

function with_tracer_lines(scheme::WENO{3, FT, WCT, <:Any, <:BoundsPreservation}, grid) where {FT, WCT}
    b = scheme.bounds
    leaves_out_lines(b, grid) || return scheme
    bounds = BoundsPreservation(b.minimum_value, b.maximum_value, b.maximum_courant_number, b.limiter, TracerLines(grid))
    return WENO{3, FT, WCT}(bounds, scheme.boundary_extrapolation, scheme.advecting_velocity_scheme, scheme.time_discretization)
end

"""
$(TYPEDSIGNATURES)

Whether the limiter and the fluxes of a tracer with these `bounds` can leave out the lines where it is zero: on GPUs whose
warps can vote, for grids that the column kernels are for and whose rows are made of whole lines. (With fewer than
four rows, `launch!` wouldn't give a warp one line.) The proof needs a
lower bound of zero. `F119` in `AEOLUS_INFRA_DISABLE` switches it off.
"""
function leaves_out_lines(bounds, grid)
    arch = architecture(grid)
    return !switched_off("F119") && supports_warp_compaction(child_architecture(arch)) && iszero(bounds.minimum_value) &&
           use_zstream_advection(grid, ()) && topology(grid, 3) === Bounded &&
           size(grid, 1) % LINE_LENGTH == 0 && size(grid, 2) >= 4
end

@inline tracer_lines(scheme) = nothing
@inline tracer_lines(scheme::BoundsPreservingWENO) = scheme.bounds.lines

# The members of the `tuples` that belong to a scheme with lines, and those that don't
@inline split_by_lines(::Tuple{}, tuples...) = (map(_ -> (), tuples), map(_ -> (), tuples))
@inline function split_by_lines(schemes::Tuple, tuples...)
    with, without = split_by_lines(Base.tail(schemes), map(Base.tail, tuples)...)
    heads = map(first, tuples)
    isnothing(tracer_lines(first(schemes))) && return with, map((x, rest) -> (x, rest...), heads, without)
    return map((x, rest) -> (x, rest...), heads, with), without
end

function find_lines_of_schemes!(schemes, grid, fields)
    (schemes, fields), _ = split_by_lines(schemes, schemes, fields)
    lines = map(tracer_lines, schemes)
    isempty(lines) || find_lines_with_tracer!(lines, grid, fields)
    return nothing
end

@inline line_counts(lines) = map(l -> l.counts, lines)
@inline offset_of(n, offset) = offset
@inline offset_of(n, offsets::Tuple) = offsets[n]

function launch_visits_or_batch!(arch, grid, Gs::NTuple{K, Any}, schemes, U, fields, density, offsets, lines, sign, accumulate;
                                 x_faces = nothing, maxregs = zstream_registers(Val(K))) where K
    workgroup = advection_workgroup(arch)
    counts = line_counts(lines)
    ntuple(Val(K)) do n
        launch!(arch, grid, :xy, _visit_flux_divergence!, Gs[n], grid, schemes[n], density, U.u, U.v, U.w,
                offset_of(n, offsets), fields[n], lines[n].reached, counts, sign, accumulate; workgroup)
    end
    launch!(arch, grid, :xy, _zstream_unless_lines_are_visited!, Gs, grid, schemes, density, U.u, U.v, U.w,
            offsets, fields, counts, sign, accumulate, x_faces; workgroup, maxregs)
    return nothing
end

column_parameters(::KernelParameters{S, O}) where {S, O} = KernelParameters(S[1:2], O[1:2])

function launch_limiter_visits_or_batch!(parameters, limiters::NTuple{K, Any}, grid, schemes, fields, lines) where K
    arch = architecture(grid)
    counts = line_counts(lines)
    # one line of halo cells on each side in x, and rows in groups of four
    columns = KernelParameters((size(grid, 1) + 2LINE_LENGTH, 4cld(size(grid, 2) + 2, 4)), (0, 0))
    workgroup = Val((LINE_LENGTH, 4))
    ntuple(Val(K)) do n
        launch!(arch, grid, columns, _visit_limiter!, limiters[n], grid, schemes[n], fields[n], lines[n].occupied, counts; workgroup)
    end
    launch!(arch, grid, column_parameters(parameters), _compute_limiter_unless_lines_are_visited!, limiters, grid, schemes, fields, counts)
    return nothing
end
