#####
##### Leave out the lines of cells that hold none of a tracer
#####
##### Cloud, rain, dye or plankton are zero in most of a domain. A line is 32 cells along x, which one warp of a GPU
##### computes together. While the limiter of a tracer is computed, each warp notes whether its line holds anything of it.
##### The fluxes read these notes, as one bit per line, before they load anything, and visit only the lines where
##### something can happen.
#####
##### Which lines can be left out follows from the limiter of a scheme whose lower bound is zero:
#####
#####   * in a cell with c = 0 the limiter is θ = |(0 - c) / (m - c - ε)| = 0, whatever the neighbors hold;
#####   * so the value at a face whose upwind cell has c = 0 is θ (ĉ - c) + c = 0, whatever the reconstruction ĉ is;
#####   * so the flux divergence is zero in a line if the line itself, the lines beside it in y and z, and the cells next
#####     to its two ends are zero. The rest of the stencil doesn't matter. (A halo cell
#####     below or above counts, too.)
#####
##### "Zero" are the bits of +0. The notes come from the values that the limiter was computed from, so they are as up to date
##### as the limiter, on which the fluxes rely.
#####

using KernelAbstractions: @atomic

const LINE_LENGTH = 32
const LevelBits = UInt32
const LEVELS_PER_WORD = 8sizeof(LevelBits)
const ANYTHING, IN_FIRST_CELL, IN_LAST_CELL = 0x01, 0x02, 0x04       # bits of a note

@inline line_index(i) = (i - 1) >> 5 + 1
@inline holds_something(c) = reinterpret(Base.uinttype(typeof(c)), c) != 0

"""
    TracerLines(grid)

Which lines of $LINE_LENGTH cells along x hold something of a tracer (`occupied`), and which ones its advection can
reach (`reached`). Bit `k` of the $LEVELS_PER_WORD-bit words of a line stands for level `k`. `counts` has the number
of lines that can be reached.
"""
struct TracerLines{N, B, H, C, S}
    notes :: N         # (level + 1, line, row), from the level below the first one to that above the last one
    occupied :: B      # (word, line, row): does the line hold something?
    first_cells :: B   # does its first cell?
    last_cells :: B    # does its last cell?
    beyond :: H        # (line, row): bit 1, does the halo below the first level hold something? Bit 2, the one above the last?
    reached :: B
    counts :: C
    owner :: S         # on the host: what the bits are of, see below
end

# Lines are only left out if the launches before this one have found them for the same limiter of the same field. The launch
# that notes the occupied lines makes them NOTED, `find_reached_lines!` makes those CURRENT, and once the fluxes have used
# them they are OLD. A limiter that is computed without notes makes them OLD, too. With OLD ones the fluxes go in batches
# and read no bits, so that costs time, and no tracer. This also holds for a recorded graph, because the host decides
# about its launches when it is recorded. (The values must not change between limiter and fluxes, with or without lines.)
@enum LinesState OLD NOTED CURRENT

# It keeps the field and not its `objectid`, which another field could get once this one is collected. As a `DeviceRuntimeObject`
# it is left out when a model is searched for time series. Otherwise one could hide behind `Any`, and no step would be recorded.
mutable struct LinesOwner <: Utils.DeviceRuntimeObject
    state :: LinesState
    field :: Any
end

@inline forget_lines!(::Nothing) = nothing
@inline forget_lines!(lines) = (lines.owner.state = OLD; lines.owner.field = nothing)
@inline are_current(::Nothing, field) = false
@inline are_current(lines, field) = lines.owner.state === CURRENT && lines.owner.field === field

function TracerLines(grid)
    Nx, Ny, Nz = size(grid)
    zeros_like(size...) = on_architecture(architecture(grid), zeros(LevelBits, size...))
    bits() = zeros_like(cld(Nz, LEVELS_PER_WORD), Nx ÷ LINE_LENGTH, Ny)
    notes = on_architecture(architecture(grid), zeros(UInt8, Nz + 2, Nx ÷ LINE_LENGTH, Ny))
    return TracerLines(notes, bits(), bits(), bits(), zeros_like(Nx ÷ LINE_LENGTH, Ny), bits(), zeros_like(1), LinesOwner(OLD, nothing))
end

Adapt.adapt_structure(to, lines::TracerLines) =
    TracerLines(map(name -> Adapt.adapt(to, getfield(lines, name)), Base.front(fieldnames(TracerLines)))..., nothing)

#####
##### Which lines hold something
#####

# A warp can only take notes if it has the cells of one line: its first thread the first cell, and its last thread the last one.
# In groups of another shape no thread might write for some lines, and a tracer that is only there would stand still
@inline function has_one_line(i, ::Val{true})
    cell = (i - 1) % LINE_LENGTH
    return (Utils.warp_ballot(cell == 0) == 1) & (Utils.warp_ballot(cell == LINE_LENGTH - 1) == one(UInt32) << (LINE_LENGTH - 1))
end

# Without warps each thread only knows its own cell, and `_note_lines_without_warps!` asks the lines
@inline has_one_line(i, ::Val{false}) = nothing
@inline note_line!(notes, value, i, j, k, ::Nothing) = nothing

@inline function note_line!(notes, value, i, j, k, one_line::Bool)
    cells = Utils.warp_ballot(holds_something(value))
    note = ifelse(cells != 0, ANYTHING, 0x00) | ifelse(cells & 1 != 0, IN_FIRST_CELL, 0x00) | ifelse(cells >> 31 != 0, IN_LAST_CELL, 0x00)
    if !one_line                   # then each thread writes that something is everywhere in its line
        @inbounds notes[k + 1, line_index(i), j] = ANYTHING | IN_FIRST_CELL | IN_LAST_CELL
    elseif (i - 1) % LINE_LENGTH == 0
        @inbounds notes[k + 1, line_index(i), j] = note
    end
    return nothing
end

@kernel function _note_lines_without_warps!(notes, c)
    n, line, j = @index(Global, NTuple)
    k, i₁, i₂ = n - 1, LINE_LENGTH * (line - 1) + 1, LINE_LENGTH * line
    anything = any(@inline(i -> holds_something(@inbounds c[i, j, k])), i₁:i₂)
    @inbounds notes[n, line, j] = ifelse(anything, ANYTHING, 0x00) | ifelse(holds_something(c[i₁, j, k]), IN_FIRST_CELL, 0x00) |
                                  ifelse(holds_something(c[i₂, j, k]), IN_LAST_CELL, 0x00)
end

@inline first_and_last_level(word, Nz) = LEVELS_PER_WORD * (word - 1) + 1, min(LEVELS_PER_WORD * word, Nz)
@inline noted(note, what) = LevelBits(note & what != 0)

# The notes of many levels as the bits of a word, because all that follows are operations on whole words
@inline function collect_notes!(word, line, row, Nz, lines)
    k₁, k₂ = first_and_last_level(word, Nz)
    occupied = first_cell = last_cell = zero(LevelBits)
    for k in k₁:k₂
        note = @inbounds lines.notes[k + 1, line, row]
        occupied   |= noted(note, ANYTHING) << (k - k₁)
        first_cell |= noted(note, IN_FIRST_CELL) << (k - k₁)
        last_cell  |= noted(note, IN_LAST_CELL) << (k - k₁)
    end
    @inbounds lines.occupied[word, line, row] = occupied
    @inbounds lines.first_cells[word, line, row] = first_cell
    @inbounds lines.last_cells[word, line, row] = last_cell
    # Something can also come in through the bottom and the top, where a halo cell holds it
    if word == 1
        @inbounds lines.beyond[line, row] = noted(lines.notes[1, line, row], ANYTHING) | noted(lines.notes[Nz + 2, line, row], ANYTHING) << 1
    end
    return nothing
end

@kernel function _collect_notes!(lines, Nz)
    word, line, row = @index(Global, NTuple)
    for_each_tracer(collect_notes!, lines, word, line, row, Nz)
end

#####
##### Which lines the advection can reach
#####

# Beyond a periodic boundary comes the line at the other end. What is beyond any other boundary isn't known, so
# something may come from there
@inline beside(n, N, ::Type{Periodic}) = (n < 1 ? n + N : n > N ? n - N : n), true
@inline beside(n, N, T) = clamp(n, 1, N), 1 <= n <= N

@inline word_beside(bits, word, line, row, known) = known ? @inbounds(bits[word, line, row]) : ~zero(LevelBits)

@inline function find_reached_lines!(word, line, row, grid::AbstractGrid{FT, TX, TY}, lines::TracerLines) where {FT, TX, TY}
    Nx, Ny, Nz = size(grid)
    k₁, k₂ = first_and_last_level(word, Nz)
    west,  west_known  = beside(line - 1, Nx ÷ LINE_LENGTH, TX)
    east,  east_known  = beside(line + 1, Nx ÷ LINE_LENGTH, TX)
    south, south_known = beside(row - 1, Ny, TY)
    north, north_known = beside(row + 1, Ny, TY)

    own, beyond = @inbounds lines.occupied[word, line, row], lines.beyond[line, row]
    below = k₁ > 1  ? @inbounds(lines.occupied[word - 1, line, row]) >> (LEVELS_PER_WORD - 1) : beyond & 1
    above = k₂ < Nz ? @inbounds(lines.occupied[word + 1, line, row]) & 1 : beyond >> 1
    reached = own | own << 1 | below | own >> 1 | above << (k₂ - k₁) |
              word_beside(lines.last_cells, word, west, row, west_known) | word_beside(lines.first_cells, word, east, row, east_known) |
              word_beside(lines.occupied, word, line, south, south_known) | word_beside(lines.occupied, word, line, north, north_known)
    @inbounds lines.reached[word, line, row] = reached & (~zero(LevelBits) >> (LEVELS_PER_WORD - 1 - (k₂ - k₁)))
    return nothing
end

@inline for_each_tracer(f::F, ::Tuple{}, args...) where F = nothing
@inline function for_each_tracer(f::F, lines::Tuple, args...) where F
    f(args..., first(lines))
    return for_each_tracer(f, Base.tail(lines), args...)
end

@inline reset_counts!(lines) = (@inbounds lines.counts[1] = zero(LevelBits); nothing)

@kernel function _find_reached_lines!(lines, grid)
    word, line, row = @index(Global, NTuple)
    for_each_tracer(find_reached_lines!, lines, word, line, row, grid)
    (word == 1) & (line == 1) & (row == 1) && for_each_tracer(reset_counts!, lines)
end

# The counts choose between two forms with the same result, so a sample is enough
counted_rows(grid) = size(grid, 2) < 256 ? 1 : 8
counted_lines(grid) = cld(size(grid, 2), counted_rows(grid)) * (size(grid, 1) ÷ LINE_LENGTH) * size(grid, 3)

@inline function count_lines!(row, lines)
    reached = zero(LevelBits)
    for line in axes(lines.reached, 2), word in axes(lines.reached, 1)
        reached += count_ones(@inbounds lines.reached[word, line, row]) % LevelBits
    end
    @inbounds @atomic lines.counts[1] += reached
    return nothing
end

@kernel function _count_lines!(lines, stride)
    n = @index(Global)
    for_each_tracer(count_lines!, lines, stride * (n - 1) + 1)
end

"""
$(TYPEDSIGNATURES)

Find out which lines the advection of each tracer can reach, from the notes about the ones that hold something of it.
"""
function find_reached_lines!(lines::Tuple, grid)
    isempty(lines) && return nothing
    all(l -> l.owner.state === NOTED, lines) || return foreach(forget_lines!, lines)
    arch = architecture(grid)
    words = KernelParameters(size(first(lines).occupied), (0, 0, 0))
    launch!(arch, grid, words, _collect_notes!, lines, size(grid, 3))
    launch!(arch, grid, words, _find_reached_lines!, lines, grid)
    stride = counted_rows(grid)
    launch!(arch, grid, KernelParameters((cld(size(grid, 2), stride),), (0,)), _count_lines!, lines, stride)
    foreach(l -> l.owner.state = CURRENT, lines)
    return nothing
end

#####
##### Is it worth it? A tracer alone takes longer than its share of a batch, because each has to load the velocities.
##### A kernel asks when it starts, so the choice also works in a graph that was recorded once.
#####

# Of each launch, one form runs and the other one returns at once. Visiting takes less time as long as no more than this
# share of the lines can be reached
const MOST_LINES = 75        # percent
@inline total_count(::Tuple{}) = 0
@inline total_count(counts::Tuple) = Int(@inbounds first(counts)[1]) + total_count(Base.tail(counts))
@inline visit_lines(counts::NTuple{K, Any}, grid) where K = 100 * total_count(counts) <= MOST_LINES * K * counted_lines(grid)

#####
##### Visit the levels of a line whose bit is set
#####

@inline is_set(bits, k, line, row) =
    (@inbounds(bits[(k - 1) ÷ LEVELS_PER_WORD + 1, line, row]) >> ((k - 1) % LEVELS_PER_WORD)) & 1 != 0

# `f(k, state)` for each level `k` of the line with a set bit, from the bottom to the top
@inline function visit_levels(f::F, state, bits, line, row) where F
    for word in axes(bits, 1)
        left = @inbounds bits[word, line, row]
        while left != 0
            state = f(LEVELS_PER_WORD * (word - 1) + trailing_zeros(left) + 1, state)
            left &= left - 1
        end
    end
    return state
end

# All values of a level are loaded before anything is computed, so that a warp waits for them once. From here on, `c` is
# only asked for what an extrapolation at a wall needs.
@inline values_along(c, i, j, k, dir, c₀) =
    @inbounds (c[shifted_indices(i, j, k, dir, -3)...], c[shifted_indices(i, j, k, dir, -2)...], c[shifted_indices(i, j, k, dir, -1)...], c₀,
               c[shifted_indices(i, j, k, dir, 1)...], c[shifted_indices(i, j, k, dir, 2)...], c[shifted_indices(i, j, k, dir, 3)...])

@inline limiters_along(θ, i, j, k, dir, θ₀) = @inbounds (θ[shifted_indices(i, j, k, dir, -1)...], θ₀, θ[shifted_indices(i, j, k, dir, 1)...])

# The value at the lower face of (i, j, k) along `dir`, from the three cells on each side
@inline function limited_face_value(i, j, k, grid, scheme, dir, velocity, ψ::NTuple{6, Any}, θ⁻, θ⁺, c)
    ψₛ = extrapolate_stencil(ψ, i, j, k, grid, scheme, dir, (Center(), Center(), Center()), c)
    ĉ = weno_reconstruct_stencil(ψₛ, grid, scheme, bias(velocity))
    return @inbounds rescaled_upwind_reconstruction(ĉ, velocity, θ⁻, θ⁺, ψ[3], ψ[4])
end

@inline lower_face(ψ::NTuple{7, Any}) = Base.front(ψ)
@inline upper_face(ψ::NTuple{7, Any}) = Base.tail(ψ)

@inline function flux_difference(i, j, k, grid, scheme, dir, M⁻, M⁺, u⁻, u⁺, ψ, θ, c)
    c⁻ = @inbounds limited_face_value(i, j, k, grid, scheme, dir, u⁻, lower_face(ψ), θ[1], θ[2], c)
    c⁺ = @inbounds limited_face_value(shifted_indices(i, j, k, dir, 1)..., grid, scheme, dir, u⁺, upper_face(ψ), θ[2], θ[3], c)
    return M⁺ * c⁺ - M⁻ * c⁻
end

@inline function vertical_tracer_flux(i, j, k, grid, scheme, ρAz, wᵀ, ψ, θ⁻, θ⁺, c)
    w̃ = explicit_velocity_scale_scalar(wᵀ, Δz⁻¹ᶜᶜᶠ(i, j, k, grid), time_discretization(scheme)) * wᵀ
    M = ρAz * w̃
    return mask_vertical_tracer_flux(i, j, k, grid, M * limited_face_value(i, j, k, grid, scheme, Val(3), w̃, ψ, θ⁻, θ⁺, c))
end

@inline store_nothing_reached!(G, i, j, k, grid, sign, ::Val{true}) = nothing
@inline store_nothing_reached!(G, i, j, k, grid, sign, ::Val{false}) =
    store_flux_divergence!(G, i, j, k, zero(grid), sign, Val(false))

# The flux divergence of one level. `F⁻` is the flux through its lower face if the level below was visited, and is
# computed here if this level is a `fresh` start. Returns the flux through the upper face
@inline function visit_flux_divergence!(i, j, k, G, grid, scheme, ρ, u, v, w, offset, c, sign, accumulate, F⁻, fresh)
    θ = scheme.bounds.limiter
    x, y, z = Val(1), Val(2), Val(3)
    c₀, θ₀ = @inbounds c[i, j, k], θ[i, j, k]
    ψx, θx = values_along(c, i, j, k, x, c₀), limiters_along(θ, i, j, k, x, θ₀)
    ψy, θy = values_along(c, i, j, k, y, c₀), limiters_along(θ, i, j, k, y, θ₀)
    ψz, θz = values_along(c, i, j, k, z, c₀), limiters_along(θ, i, j, k, z, θ₀)
    u⁻, u⁺, v⁻, v⁺ = @inbounds u[i, j, k], u[i+1, j, k], v[i, j, k], v[i, j+1, k]
    w⁻ = add_vertical_offset(@inbounds(w[i, j, k]),   offset, i, j, k)
    w⁺ = add_vertical_offset(@inbounds(w[i, j, k+1]), offset, i, j, k + 1)
    ρAz⁻ = ℑzᵃᵃᶠ(i, j, k,   grid, ρ) * Azᶜᶜᶠ(i, j, k,   grid)
    ρAz⁺ = ℑzᵃᵃᶠ(i, j, k+1, grid, ρ) * Azᶜᶜᶠ(i, j, k+1, grid)

    # Both faces in x, and none from the thread beside this one (`SharedXFaces`): values that are computed for
    # several levels at the first level of a block would be missing where that level isn't visited
    M⁺ = ℑxᶠᵃᵃ(i+1, j, k, grid, ρ) * Axᶠᶜᶜ(i+1, j, k, grid) * u⁺
    M⁻ = ℑxᶠᵃᵃ(i,   j, k, grid, ρ) * Axᶠᶜᶜ(i,   j, k, grid) * u⁻
    N⁺ = ℑyᵃᶠᵃ(i, j+1, k, grid, ρ) * Ayᶜᶠᶜ(i, j+1, k, grid) * v⁺
    N⁻ = ℑyᵃᶠᵃ(i, j,   k, grid, ρ) * Ayᶜᶠᶜ(i, j,   k, grid) * v⁻

    if fresh
        F⁻ = @inbounds vertical_tracer_flux(i, j, k, grid, scheme, ρAz⁻, w⁻, lower_face(ψz), θz[1], θz[2], c)
    end
    dx = flux_difference(i, j, k, grid, scheme, x, M⁻, M⁺, u⁻, u⁺, ψx, θx, c)
    dy = flux_difference(i, j, k, grid, scheme, y, N⁻, N⁺, v⁻, v⁺, ψy, θy, c)
    F⁺ = @inbounds vertical_tracer_flux(i, j, k + 1, grid, scheme, ρAz⁺, w⁺, upper_face(ψz), θz[2], θz[3], c)
    store_flux_divergence!(G, i, j, k, V⁻¹ᶜᶜᶜ(i, j, k, grid) * ((dx + dy) + (F⁺ - F⁻)), sign, accumulate)
    return F⁺
end

@kernel function _visit_flux_divergence!(G, grid, scheme, ρ, u, v, w, offset, c, reached, counts, sign::Val, accumulate::Val)
    i, j = @index(Global, NTuple)
    if visit_lines(counts, grid)
        line = line_index(i)
        for k in 1:size(grid, 3)
            is_set(reached, k, line, j) || store_nothing_reached!(G, i, j, k, grid, sign, accumulate)
        end
        # The flux through the top of a level is the one through the bottom of the next, if that is visited, too
        visit_levels((-1, zero(grid)), reached, line, j) do k, (below, F)
            @inline
            (k, visit_flux_divergence!(i, j, k, G, grid, scheme, ρ, u, v, w, offset, c, sign, accumulate, F, below != k - 1))
        end
    end
end

#####
##### The limiter, which also takes the notes
#####
##### It goes level by level as for all tracers, but its groups begin at the first cell, so that each warp has one line.
##### In the levels below the first and above the last one it only takes the note.
#####

@inline limit_and_note!(i, j, k, grid, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, one_line) = nothing
@inline function limit_and_note!(i, j, k, grid, limiters::Tuple, schemes::Tuple, fields::Tuple, notes::Tuple, one_line)
    c = first(fields)
    note_line!(first(notes), @inbounds(c[i, j, k]), i, j, k, one_line)
    if 1 <= k <= size(grid, 3)
        @inbounds first(limiters)[i, j, k] = bounds_preserving_limiter(i, j, k, grid, first(schemes), c)
    end
    return limit_and_note!(i, j, k, grid, Base.tail(limiters), Base.tail(schemes), Base.tail(fields), Base.tail(notes), one_line)
end

@kernel function _limit_and_note!(limiters, grid, schemes, fields, notes, warps)
    i, j, k = @index(Global, NTuple)
    limit_and_note!(i, j, k, grid, limiters, schemes, fields, notes, has_one_line(i, warps))
end

# The limiter of the first halo cells beside the interior: on each of two sides a row with its corners, and then a column
@inline function rim_column(n, side, grid)
    Nx, Ny = size(grid, 1), size(grid, 2)
    return n <= Nx + 2 ? (n - 1, ifelse(side == 1, 0, Ny + 1)) : (ifelse(side == 1, 0, Nx + 1), n - Nx - 2)
end

@inline limit_halo_cell!(i, j, k, grid, ::Tuple{}, ::Tuple{}, ::Tuple{}) = nothing
@inline function limit_halo_cell!(i, j, k, grid, limiters::Tuple, schemes::Tuple, fields::Tuple)
    @inbounds first(limiters)[i, j, k] = bounds_preserving_limiter(i, j, k, grid, first(schemes), first(fields), Val(true))
    return limit_halo_cell!(i, j, k, grid, Base.tail(limiters), Base.tail(schemes), Base.tail(fields))
end

@kernel function _limit_halo_cells!(limiters, grid, schemes, fields)
    n, side, k = @index(Global, NTuple)
    i, j = rim_column(n, side, grid)
    limit_halo_cell!(i, j, k, grid, limiters, schemes, fields)
end

#####
##### Launches
#####

@inline Utils.kernel_backend(arch, grid, ::typeof(_visit_flux_divergence!)) =
    Utils.with_kernel_hints(device(arch); Utils.division_hints()..., dual_scalar_slp = true, maxregs = 64)

@inline Utils.kernel_backend(arch, grid, ::Union{typeof(_limit_and_note!), typeof(_limit_halo_cells!)}) =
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
eight rows, `launch!` wouldn't give a warp one line.) The proof needs a
lower bound of zero. `F119` in `AEOLUS_INFRA_DISABLE` switches it off.
"""
function leaves_out_lines(bounds, grid)
    arch = architecture(grid)
    return !switched_off("F119") && supports_warp_compaction(child_architecture(arch)) && iszero(bounds.minimum_value) &&
           use_zstream_advection(grid, ()) && topology(grid, 3) === Bounded &&
           size(grid, 1) % LINE_LENGTH == 0 && size(grid, 2) >= 8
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
    foreach(forget_lines!, lines)
    return nothing
end

const GROUP_OF_LINES = Val((LINE_LENGTH, 8, 1))

function limit_and_note_lines!(limiters::NTuple{K, Any}, grid, schemes, fields, lines; workgroup = GROUP_OF_LINES) where K
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    warps = supports_warp_compaction(child_architecture(arch))
    notes = map(l -> l.notes, lines)
    # The shape of the group gives each warp the cells of one line
    launch!(arch, grid, KernelParameters((Nx, Ny, Nz + 2), (0, 0, -1)), _limit_and_note!, limiters, grid, schemes, fields, notes, Val(warps);
            workgroup)
    launch!(arch, grid, KernelParameters((Nx + 2 + Ny, 2, Nz), (0, 0, 0)), _limit_halo_cells!, limiters, grid, schemes, fields)
    ntuple(Val(K)) do n
        warps || launch!(arch, grid, KernelParameters(size(notes[n]), (0, 0, 0)), _note_lines_without_warps!, notes[n], fields[n])
        lines[n].owner.state, lines[n].owner.field = NOTED, fields[n]
    end
    return nothing
end
