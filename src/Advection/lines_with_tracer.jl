#####
##### Leave out the lines of cells that hold none of a tracer
#####
##### Cloud, rain, dye or plankton are zero in most of a domain. A line is 32 cells along x, which one warp of a GPU
##### computes together. The kernel that computes the limiter of a tracer learns from the values that it loads anyway which
##### lines are empty, and leaves their neighbors alone. The fluxes read what it found, one bit per line, before they load
##### anything, and visit only the lines where something can happen.
#####
##### Which lines can be left out follows from the limiter of a scheme whose lower bound is zero:
#####
#####   * in a cell with c = 0 the limiter is θ = |(0 - c) / (m - c - ε)| = 0, whatever the neighbors hold;
#####   * so the value at a face whose upwind cell has c = 0 is θ (ĉ - c) + c = 0, whatever the reconstruction ĉ is;
#####   * so the flux divergence is zero in a line if the line itself, the lines beside it in y and z, and the cells next
#####     to its two ends are zero. The rest of the stencil doesn't matter. (A halo cell
#####     below or above counts, too.)
#####
##### "Zero" are the bits of +0. The bits of a line come from the values that the limiter was computed from, so they are as up
##### to date as the limiter, on which the fluxes rely.
#####

using KernelAbstractions: @atomic

const LINE_LENGTH = 32
const LevelBits = UInt32
const LEVELS_PER_WORD = 8sizeof(LevelBits)
const LOADED_AHEAD = 8      # levels
# With another number a dry block would store zeros beyond a word of bits, and hand the wrong levels on to the next block
LEVELS_PER_WORD % LOADED_AHEAD == 0 || error("LOADED_AHEAD is $LOADED_AHEAD, which doesn't divide $LEVELS_PER_WORD")

@inline line_index(i) = (i - 1) >> 5 + 1
@inline holds_something(c) = reinterpret(Base.uinttype(typeof(c)), c) != 0

"""
    TracerLines(grid)

Which lines of $LINE_LENGTH cells along x hold something of a tracer (`occupied`), and which ones its advection can
reach (`reached`). Bit `k` of the $LEVELS_PER_WORD-bit words of a line stands for level `k`. `counts` has the number
of lines that can be reached.
"""
struct TracerLines{B, H, C, S}
    occupied :: B      # (word, line, row): does the line hold something?
    first_cells :: B   # does its first cell?
    last_cells :: B    # does its last cell?
    beyond :: H        # (line, row): bit 1, does the halo below the first level hold something? Bit 2, the one above the last?
    reached :: B
    counts :: C
    owner :: S         # on the host: what the bits are of, see below
end

Utils.follows_the_fields(::TracerLines) = true

# Lines are only left out if the launches before this one have found them for the same limiter of the same field. The launch
# that marks the occupied lines makes them MARKED, `find_reached_lines!` makes those CURRENT, and once the fluxes have used
# them they are USED if a tendency holds nothing but these fluxes, see `lines_reached_by_any!`, and otherwise OLD. A limiter that is
# computed without marks makes them OLD, too. With OLD or USED ones the fluxes go in batches
# and read no bits, so that costs time, and no tracer. This also holds for a recorded graph, because the host decides
# about its launches when it is recorded. (The values must not change between limiter and fluxes, with or without lines.)
@enum LinesState OLD MARKED CURRENT USED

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
@inline are_used(::Nothing, field) = false
@inline are_used(lines, field) = lines.owner.state === USED && lines.owner.field === field
# (Only if `F164` is on, for which somebody asks for used lines. Otherwise they would hold on to their field for nothing)
use_lines!(lines, ::Val{false}) = Utils.switched_on("F164") ? (lines.owner.state = USED; nothing) : forget_lines!(lines)
use_lines!(lines, ::Val{true}) = forget_lines!(lines)

function TracerLines(grid)
    Nx, Ny, Nz = size(grid)
    zeros_like(size...) = on_architecture(architecture(grid), zeros(LevelBits, size...))
    bits() = zeros_like(cld(Nz, LEVELS_PER_WORD), Nx ÷ LINE_LENGTH, Ny)
    return TracerLines(bits(), bits(), bits(), zeros_like(Nx ÷ LINE_LENGTH, Ny), bits(), zeros_like(1), LinesOwner(OLD, nothing))
end

Adapt.adapt_structure(to, lines::TracerLines) =
    TracerLines(map(name -> Adapt.adapt(to, getfield(lines, name)), Base.front(fieldnames(TracerLines)))..., nothing)

#####
##### What the cells of a line hold, as bits
#####

# What the threads of a warp have found in the cells of their line: is there anything, is there in the first cell, in the last?
@inline function ask_line(value, ::Val{true})
    cells = Utils.warp_ballot(holds_something(value))
    return cells != 0, cells & 1 != 0, cells >> 31 != 0
end

# Without warps each thread only knows its own cell. `_mark_lines_without_warps!` asks the lines then
@inline ask_line(value, ::Val{false}) = (holds_something(value), false, false)

# That is only true if a warp has the cells of one line: its first thread the first cell, and its last thread the last one
@inline function has_one_line(i, ::Val{true})
    cell = (i - 1) % LINE_LENGTH
    return (Utils.warp_ballot(cell == 0) == 1) & (Utils.warp_ballot(cell == LINE_LENGTH - 1) == one(UInt32) << (LINE_LENGTH - 1))
end
@inline has_one_line(i, ::Val{false}) = true

const NO_BITS = (zero(LevelBits), zero(LevelBits), zero(LevelBits))
@inline set_bits(words, answers, n) = map(@inline((word, yes) -> word | LevelBits(yes) << n), words, answers)

@inline first_and_last_level(word, Nz) = LEVELS_PER_WORD * (word - 1) + 1, min(LEVELS_PER_WORD * word, Nz)

@inline function store_words!(lines, (occupied, first_cell, last_cell), word, line, row)
    @inbounds lines.occupied[word, line, row] = occupied
    @inbounds lines.first_cells[word, line, row] = first_cell
    @inbounds lines.last_cells[word, line, row] = last_cell
    return nothing
end

# Something can also come in through the bottom and the top, where a halo cell holds it
@inline store_beyond!(lines, below, above, line, row) = (@inbounds lines.beyond[line, row] = LevelBits(below) | LevelBits(above) << 1; nothing)

@kernel function _mark_lines_without_warps!(lines, c, Nz)
    line, j = @index(Global, NTuple)
    i₁ = LINE_LENGTH * (line - 1) + 1
    anything(k) = any(@inline(n -> holds_something(@inbounds c[i₁ + n - 1, j, k])), 1:LINE_LENGTH)
    for word in 1:cld(Nz, LEVELS_PER_WORD)
        k₁, k₂ = first_and_last_level(word, Nz)
        words = NO_BITS
        for k in k₁:k₂
            ends = holds_something(@inbounds c[i₁, j, k]), holds_something(@inbounds c[i₁ + LINE_LENGTH - 1, j, k])
            words = set_bits(words, (anything(k), ends...), k - k₁)
        end
        store_words!(lines, words, word, line, j)
    end
    store_beyond!(lines, anything(0), anything(Nz + 1), line, j)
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

@inline function count_lines!(some_lines, row, lines)
    reached = zero(LevelBits)
    for line in some_lines, word in axes(lines.reached, 1)
        reached += count_ones(@inbounds lines.reached[word, line, row]) % LevelBits
    end
    @inbounds @atomic lines.counts[1] += reached
    return nothing
end

# Each thread counts in `width` lines of a row
@kernel function _count_lines!(lines, width, stride)
    m, n = @index(Global, NTuple)
    for_each_tracer(count_lines!, lines, width * (m - 1) + 1:width * m, stride * (n - 1) + 1)
end

# A thread for each line, because one for a whole row waits for memory once a word, and nothing else runs meanwhile. Listing `F159`
# in the environment variable `AEOLUS_INFRA_DISABLE` brings the whole rows back
lines_per_counting_thread(lines) = switched_off("F159") ? size(lines.reached, 2) : 1

"""
$(TYPEDSIGNATURES)

Find out which lines the advection of each tracer can reach, from the ones that hold something of it.
"""
function find_reached_lines!(lines::Tuple, grid)
    isempty(lines) && return nothing
    all(l -> l.owner.state === MARKED, lines) || return foreach(forget_lines!, lines)
    arch = architecture(grid)
    launch!(arch, grid, KernelParameters(size(first(lines).occupied), (0, 0, 0)), _find_reached_lines!, lines, grid)
    stride = counted_rows(grid)
    width = lines_per_counting_thread(first(lines))
    range = (size(first(lines).reached, 2) ÷ width, cld(size(grid, 2), stride))
    launch!(arch, grid, KernelParameters(range, (0, 0)), _count_lines!, lines, width, stride)
    foreach(l -> l.owner.state = CURRENT, lines)
    return nothing
end

@kernel function _unite_reached_lines!(united, others)
    word, line, row = @index(Global, NTuple)
    @inbounds united[word, line, row] = reduce(|, map(@inline(bits -> @inbounds(bits[word, line, row])), others); init = united[word, line, row])
end

"""
$(TYPEDSIGNATURES)

The words of the lines that the advection of any of the tracers `fields` can reach, for the kernel that comes behind their
fluxes, see [`is_set`](@ref). In all other lines the tracers are zero, and so are the tendencies that the fluxes have
stored. `nothing` if that isn't known: a tracer has no `lines`, or something else than its fluxes is in its tendency.

The words are in the memory of the first tracer's lines, so they are gone when its limiter is computed again. Until then,
who reads the lines of this tracer gets those of all of them.
"""
function lines_reached_by_any!(lines::Tuple, fields::Tuple, grid)
    known = all(map(are_used, lines, fields))
    foreach(forget_lines!, lines)
    known || return nothing
    united, others... = map(l -> l.reached, lines)
    launch!(architecture(grid), grid, KernelParameters(size(united), (0, 0, 0)), _unite_reached_lines!, united, others)
    return united
end

#####
##### Is it worth it? A tracer alone takes longer than its share of a batch, because each has to load the velocities.
##### A kernel asks when it starts, so the choice also works in a graph that was recorded once.
#####

# Of each launch, one form runs and the other one returns at once. Visiting takes less time as long as no more than this
# share of the lines can be reached. (On an H100 a batch of 2 to 4 costs 2.6 to 2.9 per tracer, a batch of one 3.5, and a
# visit 0.4 + 2.8 times the share.) So a tracer that is alone always visits its lines
const MOST_LINES = 75        # percent
@inline total_count(::Tuple{}) = 0
@inline total_count(counts::Tuple) = Int(@inbounds first(counts)[1]) + total_count(Base.tail(counts))
@inline visit_lines(counts::NTuple{1, Any}, grid) = true
@inline visit_lines(counts::NTuple{K, Any}, grid) where K = 100 * total_count(counts) <= MOST_LINES * K * counted_lines(grid)

#####
##### Visit the levels of a line whose bit is set
#####
##### There are two kernels, with the same bits. `_visit_flux_divergence!` asks for the bit of each level. `_visit_words_of_lines!` loads a
##### word once, and it says everything about its levels: the ones that are left out get their zeros first, and then the others are visited.
##### There levels are counted in 32 bits.
#####

# (other packages ask it, too: does the advection of any water reach this cell's line?)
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

# The same for bits that somebody has made from a few levels, the lowest bit for the one above `k₀`. (`f` must not capture a variable that
# is assigned again, or it can't be compiled for a GPU.)
@inline function visit_set_levels(f::F, state, bits, k₀) where F
    while bits != 0
        state = f(k₀ + trailing_zeros(bits) % Int32 + Int32(1), state)
        bits &= bits - one(bits)
    end
    return state
end

# All values of a level are loaded before anything is computed, so that a warp waits for them once. From here on, `c` is
# only asked for what an extrapolation at a wall needs.
@inline values_along(c, i, j, k, dir, c₀) =
    @inbounds (c[shifted_indices(i, j, k, dir, -3)...], c[shifted_indices(i, j, k, dir, -2)...], c[shifted_indices(i, j, k, dir, -1)...], c₀,
               c[shifted_indices(i, j, k, dir, 1)...], c[shifted_indices(i, j, k, dir, 2)...], c[shifted_indices(i, j, k, dir, 3)...])

@inline limiters_along(θ, i, j, k, dir, θ₀) = @inbounds (θ[shifted_indices(i, j, k, dir, -1)...], θ₀, θ[shifted_indices(i, j, k, dir, 1)...])

# The value at the lower face of (i, j, k) along `dir`, from the three cells on each side. (`at_walls` says how the stencil is extrapolated there)
@inline function limited_face_value(i, j, k, grid, scheme, dir, velocity, ψ::NTuple{6, Any}, θ⁻, θ⁺, c, at_walls = scheme)
    ψₛ = extrapolate_stencil(ψ, i, j, k, grid, at_walls, dir, (Center(), Center(), Center()), c)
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

@inline function vertical_tracer_flux(i, j, k, grid, scheme, ρAz, wᵀ, ψ, θ⁻, θ⁺, c, at_walls)
    w̃ = explicit_velocity_scale_scalar(wᵀ, Δz⁻¹ᶜᶜᶠ(i, j, k, grid), time_discretization(scheme)) * wᵀ
    M = ρAz * w̃
    return mask_vertical_tracer_flux(i, j, k, grid, M * limited_face_value(i, j, k, grid, scheme, Val(3), w̃, ψ, θ⁻, θ⁺, c, at_walls))
end

@inline store_nothing_reached!(G, i, j, k, grid, sign, ::Val{true}) = nothing
@inline store_nothing_reached!(G, i, j, k, grid, sign, ::Val{false}) =
    store_flux_divergence!(G, i, j, k, zero(grid), sign, Val(false))

# The bits of the first `n` levels of a word, with `n` ≥ 1. (The compiler doesn't see by itself that the shift is smaller than a word)
@inline first_bits(n::Int32) = ~zero(LevelBits) >> ((Int32(LEVELS_PER_WORD) - min(n, Int32(LEVELS_PER_WORD))) & Int32(LEVELS_PER_WORD - 1))

@inline store_zero_if!(G, i, j, k, yes, grid, sign) = (yes && store_flux_divergence!(G, i, j, k, zero(grid), sign, Val(false)); nothing)

@inline store_block_of_zeros!(G, i, j, k₀, missing_levels, grid, sign, ::Val{N}) where N =
    (ntuple(@inline(n -> store_zero_if!(G, i, j, Int(k₀) + n, missing_levels & (one(LevelBits) << (n - 1)) != 0, grid, sign)), Val(N)); nothing)

# Zeros on the levels above `k₀` whose bit is set in `missing_levels`, unless there is something to add to
@inline store_zeros_of_word!(G, i, j, k₀, missing_levels, grid, sign, ::Val{true}) = nothing
@inline function store_zeros_of_word!(G, i, j, k₀, missing_levels, grid, sign, ::Val{false})
    while missing_levels != 0
        store_block_of_zeros!(G, i, j, k₀, missing_levels, grid, sign, Val(LOADED_AHEAD))
        missing_levels >>= LOADED_AHEAD
        k₀ += Int32(LOADED_AHEAD)
    end
    return nothing
end

# The flux divergence of one level. `F⁻` is the flux through its lower face if the level below was visited, and is
# computed here if this level is a `fresh` start. Returns the flux through the upper face
@inline function visit_flux_divergence!(i, j, k, G, grid, scheme, ρ, u, v, w, offset, c, sign, accumulate, F⁻, fresh, at_walls = scheme)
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
        F⁻ = @inbounds vertical_tracer_flux(i, j, k, grid, scheme, ρAz⁻, w⁻, lower_face(ψz), θz[1], θz[2], c, at_walls)
    end
    dx = flux_difference(i, j, k, grid, scheme, x, M⁻, M⁺, u⁻, u⁺, ψx, θx, c)
    dy = flux_difference(i, j, k, grid, scheme, y, N⁻, N⁺, v⁻, v⁺, ψy, θy, c)
    F⁺ = @inbounds vertical_tracer_flux(i, j, k + 1, grid, scheme, ρAz⁺, w⁺, upper_face(ψz), θz[2], θz[3], c, at_walls)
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

# The levels above `k₀` whose bit is set, from the bottom to the top. `below` is the last level that was visited, and `F` the flux through
# its upper face: it is the one through the lower face of the next level, if that is visited, too
@inline function visit_word!(below, F, bits, k₀, i, j, G, grid, scheme, ρ, u, v, w, offset, c, sign, accumulate)
    while bits != 0
        k = k₀ + trailing_zeros(bits) % Int32 + Int32(1)
        F = visit_flux_divergence!(i, j, Int(k), G, grid, scheme, ρ, u, v, w, offset, c, sign, accumulate, F, below != k - Int32(1), ExtrapolationBetweenWalls(scheme))
        below = k
        bits &= bits - one(LevelBits)
    end
    return below, F
end

@kernel function _visit_words_of_lines!(G, grid, scheme, ρ, u, v, w, offset, c, reached, counts, sign::Val, accumulate::Val)
    i, j = @index(Global, NTuple)
    if visit_lines(counts, grid)
        line, last = line_index(i), size(grid, 3) % Int32
        below, F = Int32(-1), zero(grid)
        for word in Int32(1):(size(reached, 1) % Int32)
            bits = @inbounds reached[word, line, j]
            k₀ = Int32(LEVELS_PER_WORD) * (word - Int32(1))
            store_zeros_of_word!(G, i, j, k₀, ~bits & first_bits(last - k₀), grid, sign, accumulate)
            below, F = visit_word!(below, F, bits, k₀, i, j, G, grid, scheme, ρ, u, v, w, offset, c, sign, accumulate)
        end
    end
end

#####
##### The limiter, which finds the empty lines
#####
##### A warp goes up its line of columns. It loads the values of `LOADED_AHEAD` levels at once, waits for them once, and learns
##### from one vote whether all of these lines are empty. There the limiter is zero, and no neighbor is loaded. Only if they
##### aren't, it asks each of them. The bits of a line's first and last cell are known to the threads that have these cells.
#####

@inline bit(yes, n) = ifelse(yes, one(LevelBits) << n, zero(LevelBits))

# What the levels of a block hold in the cell of this thread, and in any cell of its line. (`values` begin two levels lower)
@inline bits_of_cell(values, ::Val{N}) where N = reduce(|, ntuple(@inline(n -> bit(holds_something(@inbounds(values[n + 2])), n - 1)), Val(N)))
@inline bits_of_line(own, ::Val{N}) where N = Utils.warp_ballot(own != 0) == 0 ? zero(LevelBits) :
    reduce(|, ntuple(@inline(n -> bit(Utils.warp_ballot(own & bit(true, n - 1) != 0) != 0, n - 1)), Val(N)))

# Only the last blocks of a column can reach beyond the `last` level that there is
@inline load_levels(c, i, j, k, last, ::Val{N}) where N = k + oftype(k, N - 1) <= last ?
    ntuple(@inline(n -> @inbounds(c[i, j, k + oftype(k, n - 1)])), Val(N)) :
    ntuple(@inline(n -> @inbounds(c[i, j, min(k + oftype(k, n - 1), last)])), Val(N))

@inline values_from(values, first, ::Val{N}) where N = ntuple(@inline(n -> @inbounds(values[first + n - 1])), Val(N))
@inline store_zeros!(θ, i, j, k, grid, ::Val{N}) where N = (ntuple(@inline(n -> (@inbounds θ[i, j, k + oftype(k, n - 1)] = zero(grid); nothing)), Val(N)); nothing)

@kernel function _limit_and_mark!(θ, grid, scheme, c, lines, warps, ::Val{ahead}) where ahead
    i, j = @index(Global, NTuple)
    # (levels and blocks are counted in 32 bits, which takes half of the instructions)
    Nz, W, N = Int32(size(grid, 3)), Int32(LEVELS_PER_WORD), Int32(ahead)
    line, cell = line_index(i), (i - 1) % LINE_LENGTH

    # In groups of another shape no thread might store bits for some lines. Then each one says that something is everywhere.
    # Without warps `_mark_lines_without_warps!` stores them
    one_line = has_one_line(i, warps)
    everywhere = ifelse(one_line, zero(LevelBits), ~zero(LevelBits))
    has_first_cell = warps === Val(true) && ((cell == 0) | !one_line)
    has_last_cell = warps === Val(true) && ((cell == LINE_LENGTH - 1) | !one_line)

    ψ = @inbounds (c[i, j, -1], c[i, j, 0], c[i, j, 1], c[i, j, 2])       # two levels below the next block, and its first two
    below = first(ask_line(ψ[2], warps))

    for word in Int32(1):cld(Nz, W)
        k₁, k₂ = W * (word - Int32(1)) + Int32(1), min(W * word, Nz)
        occupied = own = zero(LevelBits)

        for block in Int32(0):(k₂ - k₁) ÷ N
            k₀ = k₁ + N * block
            values = (ψ..., load_levels(c, i, j, k₀ + Int32(2), Nz + Int32(3), Val(ahead))...)      # of the levels k₀ - 2 to k₀ + ahead + 1
            own_here = bits_of_cell(values, Val(ahead))
            here = bits_of_line(own_here, Val(ahead))
            shift = (N * block) & Int32(LEVELS_PER_WORD - 1)      # (which it is anyway, but the compiler doesn't know)
            occupied |= here << shift
            own |= own_here << shift

            if here == 0 && k₀ + N - Int32(1) <= Nz
                store_zeros!(θ, i, j, k₀, grid, Val(ahead))
                ψ = values_from(values, ahead + 1, Val(4))
            else
                for k in k₀:min(k₀ + N - Int32(1), k₂)
                    @inbounds θ[i, j, k] = here & 1 != 0 ? bounds_preserving_limiter(i, j, Int(k), grid, scheme, c, values_from(values, 1, Val(5))) : zero(grid)
                    here >>= 1
                    values = (Base.tail(values)..., zero(grid))
                end
                ψ = values_from(values, 1, Val(4))
            end
        end

        inside = ~zero(LevelBits) >> ((W - Int32(1) - (k₂ - k₁)) & Int32(LEVELS_PER_WORD - 1))      # the last block can end above the last level
        if has_first_cell
            @inbounds lines.occupied[word, line, j] = (occupied | everywhere) & inside
            @inbounds lines.first_cells[word, line, j] = (own | everywhere) & inside
        end
        if has_last_cell
            @inbounds lines.last_cells[word, line, j] = (own | everywhere) & inside
        end
    end

    above = first(ask_line(ψ[3], warps))
    has_first_cell && store_beyond!(lines, below | !one_line, above | !one_line, line, j)
end

#####
##### The same limiter, in which a level that holds something loads its whole stencil by address
#####
##### The kernel above hands the values of a block on from level to level, so that each is loaded once. That takes 14 registers and moves
##### all of them at each level. The values of the block were loaded just before, so they are near: a level can load them again. Then a block
##### only has to know which of its levels hold something. Its eight addresses are one address with eight constants.
#####
##### The last block loads halo cells where it ends above the last level, see `reads_whole_blocks`.
#####

@inline raw_bits(c) = reinterpret(Base.uinttype(typeof(c)), c)
@inline line_has(yes) = Utils.warp_ballot(yes) != 0

# (`k` is an `Int`, and nothing is clamped, so that all levels have one address)
@inline values_of_levels(c, i, j, k, ::Val{N}) where N = ntuple(@inline(n -> @inbounds(c[i, j, k + n - 1])), Val(N))
@inline levels_of_cell(values::NTuple{N, Any}) where N = reduce(|, ntuple(@inline(n -> bit(holds_something(@inbounds(values[n])), n - 1)), Val(N)))
@inline levels_of_line(values::NTuple{N, Any}) where N = reduce(|, ntuple(@inline(n -> bit(line_has(holds_something(@inbounds(values[n]))), n - 1)), Val(N)))

@inline store_zero_there!(θ, i, j, k, there, grid) = (there && (@inbounds θ[i, j, k] = zero(grid)); nothing)
@inline store_zeros_where!(θ, i, j, k, levels, grid, ::Val{N}) where N =
    (ntuple(@inline(n -> store_zero_there!(θ, i, j, k + n - 1, levels & (one(LevelBits) << (n - 1)) != 0, grid)), Val(N)); nothing)

# The limiter on the levels from `k₀` on whose bits are set
@inline function limit_levels!(θ, i, j, k₀, bits, grid, scheme, c)
    while bits != 0
        k = Int(k₀ + trailing_zeros(bits) % Int32)
        @inbounds θ[i, j, k] = bounds_preserving_limiter(i, j, k, grid, scheme, c, Val(true))
        bits &= bits - one(LevelBits)
    end
    return nothing
end

@kernel function _limit_and_mark_by_address!(θ, grid, scheme, c, lines, warps, ::Val{ahead}) where ahead
    i, j = @index(Global, NTuple)
    Nz, W, N = Int32(size(grid, 3)), Int32(LEVELS_PER_WORD), Int32(ahead)
    line, cell = line_index(i), (i - 1) % LINE_LENGTH
    one_line = has_one_line(i, warps)      # (see above)
    everywhere = ifelse(one_line, zero(LevelBits), ~zero(LevelBits))
    has_first_cell = warps === Val(true) && ((cell == 0) | !one_line)
    has_last_cell = warps === Val(true) && ((cell == LINE_LENGTH - 1) | !one_line)

    for word in Int32(1):cld(Nz, W)
        k₁, k₂ = W * (word - Int32(1)) + Int32(1), min(W * word, Nz)
        inside = ~zero(LevelBits) >> ((W - Int32(1) - (k₂ - k₁)) & Int32(LEVELS_PER_WORD - 1))      # the last block can end above the last level
        occupied = own = zero(LevelBits)

        for block in Int32(0):(k₂ - k₁) ÷ N
            k₀ = k₁ + N * block
            values = values_of_levels(c, i, j, Int(k₀), Val(ahead))
            if !line_has(reduce(|, map(raw_bits, values)) != 0) && k₀ + N - Int32(1) <= Nz
                store_zeros!(θ, i, j, Int(k₀), grid, Val(ahead))
            else
                shift = (N * block) & Int32(LEVELS_PER_WORD - 1)
                here = levels_of_line(values) & (inside >> shift)
                occupied |= here << shift
                own |= levels_of_cell(values) << shift
                store_zeros_where!(θ, i, j, Int(k₀), ~here & (inside >> shift), grid, Val(ahead))
                limit_levels!(θ, i, j, k₀, here, grid, scheme, c)
            end
        end

        if has_first_cell
            @inbounds lines.occupied[word, line, j] = (occupied | everywhere) & inside
            @inbounds lines.first_cells[word, line, j] = (own | everywhere) & inside
        end
        if has_last_cell
            @inbounds lines.last_cells[word, line, j] = (own | everywhere) & inside
        end
    end

    below = line_has(holds_something(@inbounds c[i, j, 0]))
    above = line_has(holds_something(@inbounds c[i, j, Int(Nz) + 1]))
    has_first_cell && store_beyond!(lines, below | !one_line, above | !one_line, line, j)
end

# Is there memory up to the end of the last block?
reads_whole_blocks(grid) = LOADED_AHEAD * cld(size(grid, 3), LOADED_AHEAD) <= size(grid, 3) + Grids.halo_size(grid, 3)

# Listing `F228` in the environment variable `AEOLUS_INFRA_ENABLE` turns it on
limits_by_address(grid) = Utils.switched_on("F228") && reads_whole_blocks(grid)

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

# In periodic directions the limiter of a halo cell is that of the cell at the other end, whose stencil has the same values
@inline copy_halo_cell!(i, j, i′, j′, k, ::Tuple{}) = nothing
@inline function copy_halo_cell!(i, j, i′, j′, k, limiters::Tuple)
    @inbounds first(limiters)[i, j, k] = first(limiters)[i′, j′, k]
    return copy_halo_cell!(i, j, i′, j′, k, Base.tail(limiters))
end

@kernel function _copy_limiter_to_halo_cells!(limiters, grid)
    n, side, k = @index(Global, NTuple)
    i, j = rim_column(n, side, grid)
    copy_halo_cell!(i, j, first(beside(i, size(grid, 1), Periodic)), first(beside(j, size(grid, 2), Periodic)), k, limiters)
end

# (what a cell on an immersed boundary extrapolates from depends on the boundary, too)
is_periodic_horizontally(grid) = false
is_periodic_horizontally(::AbstractUnderlyingGrid{FT, Periodic, Periodic}) where FT = true

#####
##### Launches
#####

# Listing `F224` in the environment variable `AEOLUS_INFRA_ENABLE` turns the second kernel on
visits_words() = Utils.switched_on("F224")

@inline Utils.kernel_backend(arch, grid, ::Union{typeof(_visit_flux_divergence!), typeof(_visit_words_of_lines!)}) =
    Utils.with_kernel_hints(device(arch); Utils.division_hints()..., dual_scalar_slp = true, maxregs = 64)

@inline Utils.kernel_backend(arch, grid, ::Union{typeof(_limit_and_mark!), typeof(_limit_halo_cells!)}) =
    Utils.with_kernel_hints(device(arch); Utils.math_hints()...)

# (It takes 55 registers, so 32 warps fit beside each other. With a limit of 48 there would be 40, and nothing would be spilled, but on an
# H100 that was 2 % slower in a young storm and no faster in an old one)
@inline Utils.kernel_backend(arch, grid, ::typeof(_limit_and_mark_by_address!)) =
    Utils.with_kernel_hints(device(arch); Utils.math_hints()..., maxregs = 64)

"""
    with_tracer_lines(scheme, grid)

The materialized `scheme` for a tracer that is zero in most of the domain, such as cloud, rain or dye: its limiter and
its fluxes leave out the lines of cells where they are zero, with the same result. A scheme that this isn't possible
for, see [`leaves_out_lines`](@ref), comes back as it is.

The tracer's halos have to belong to its values when the limiter is computed. If something changes the tracer after its halos
were filled, a callback for example, the first halo cells get another limiter than without the lines: it is copied from the
cell at the other end of a periodic domain, and not computed from the old halo. (Neither of the two is consistent then.)
"""
with_tracer_lines(scheme, grid) = scheme

function with_tracer_lines(scheme::WENO{3, FT, WCT, <:Any, <:BoundsPreservation}, grid) where {FT, WCT}
    b = scheme.bounds
    leaves_out_lines(b, grid) || return scheme
    bounds = BoundsPreservation(b.minimum_value, b.maximum_value, b.maximum_courant_number; b.limiter, lines=TracerLines(grid))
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
    visit!(kernel!, n) = launch!(arch, grid, :xy, kernel!, Gs[n], grid, schemes[n], density, U.u, U.v, U.w,
                                 offset_of(n, offsets), fields[n], lines[n].reached, counts, sign, accumulate; workgroup)
    words = visits_words()
    ntuple(@inline(n -> words ? visit!(_visit_words_of_lines!, n) : visit!(_visit_flux_divergence!, n)), Val(K))
    K > 1 && launch!(arch, grid, :xy, _zstream_unless_lines_are_visited!, Gs, grid, schemes, density, U.u, U.v, U.w,
                     offsets, fields, counts, sign, accumulate, x_faces; workgroup, maxregs)
    foreach(l -> use_lines!(l, accumulate), lines)
    return nothing
end

const GROUP_OF_LINES = Val((LINE_LENGTH, 8))      # a warp has the cells of one line

function limit_and_mark_lines!(limiters::NTuple{K, Any}, grid, schemes, fields, lines; workgroup = GROUP_OF_LINES) where K
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    warps = supports_warp_compaction(child_architecture(arch))
    by_address = limits_by_address(grid)
    ntuple(Val(K)) do n
        if by_address
            launch!(arch, grid, :xy, _limit_and_mark_by_address!, limiters[n], grid, without_infinite_maximum(schemes[n]), fields[n], lines[n], Val(warps), Val(LOADED_AHEAD); workgroup)
        else
            launch!(arch, grid, :xy, _limit_and_mark!, limiters[n], grid, schemes[n], fields[n], lines[n], Val(warps), Val(LOADED_AHEAD); workgroup)
        end
        warps || launch!(arch, grid, KernelParameters((Nx ÷ LINE_LENGTH, Ny), (0, 0)), _mark_lines_without_warps!, lines[n], fields[n], Nz)
        lines[n].owner.state, lines[n].owner.field = MARKED, fields[n]
    end
    return nothing
end

# (one launch for all tracers, because there are few cells)
limit_halo_cells!(::Tuple{}, grid, schemes, fields) = nothing
function limit_halo_cells!(limiters::Tuple, grid, schemes, fields)
    Nx, Ny, Nz = size(grid)
    halo_cells = KernelParameters((Nx + 2 + Ny, 2, Nz), (0, 0, 0))
    if is_periodic_horizontally(grid)
        launch!(architecture(grid), grid, halo_cells, _copy_limiter_to_halo_cells!, limiters, grid)
    else
        launch!(architecture(grid), grid, halo_cells, _limit_halo_cells!, limiters, grid, schemes, fields)
    end
    return nothing
end
