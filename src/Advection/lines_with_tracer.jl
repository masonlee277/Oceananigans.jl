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
const LevelBits = UInt32
const LEVELS_PER_WORD = 8sizeof(LevelBits)
const OCCUPIED, REACHED = 1, 2        # places in the counts of `TracerLines`

@inline line_index(i) = (i - 1) >> 5 + 1
@inline holds_something(c) = reinterpret(Base.uinttype(typeof(c)), c) != 0

"""
    TracerLines(grid)

Which lines of $LINE_LENGTH cells along x hold something of a tracer (`occupied`), and which ones its advection can
reach (`reached`). Bit `k` of the $LEVELS_PER_WORD-bit words of a line stands for level `k`. `counts` has the number
of lines of each kind.
"""
struct TracerLines{B, H, C}
    occupied :: B      # (word, line, row): does the line hold something?
    first_cells :: B   # does its first cell?
    last_cells :: B    # does its last cell?
    beyond :: H        # (line, row): bit 1, does the halo below the first level hold something? Bit 2, the one above the last?
    reached :: B
    counts :: C
end

function TracerLines(grid)
    Nx, Ny, Nz = size(grid)
    zeros_like(size...) = on_architecture(architecture(grid), zeros(LevelBits, size...))
    bits() = zeros_like(cld(Nz, LEVELS_PER_WORD), Nx ÷ LINE_LENGTH, Ny)
    return TracerLines(bits(), bits(), bits(), zeros_like(Nx ÷ LINE_LENGTH, Ny), bits(), zeros_like(2))
end

Adapt.adapt_structure(to, lines::TracerLines) =
    TracerLines(map(name -> Adapt.adapt(to, getfield(lines, name)), fieldnames(TracerLines))...)

#####
##### Find the lines
#####
##### A warp goes up its line of columns and asks at each level whether any of its cells holds something. The answers of
##### $LEVELS_PER_WORD levels are the bits of a word, and all that follows are operations on whole words.
#####

# What the threads of a warp find in their cells at a level: is there anything, is there in the first cell, in the last?
@inline function ask_line(c, i, j, k)
    cells = Utils.warp_ballot(holds_something(@inbounds c[i, j, k]))
    return cells != 0, cells & 1 != 0, cells >> 31 != 0
end

# Without warps, a thread asks all cells of a line. (`i` is any of them)
@inline function ask_line_alone(c, i, j, k)
    i₁ = LINE_LENGTH * (line_index(i) - 1) + 1
    something = false
    for n in i₁:i₁+LINE_LENGTH-1
        something |= holds_something(@inbounds c[n, j, k])
    end
    return something, holds_something(@inbounds c[i₁, j, k]), holds_something(@inbounds c[i₁ + LINE_LENGTH - 1, j, k])
end

@inline ask_line(c, i, j, k, ::Val{true}) = ask_line(c, i, j, k)
@inline ask_line(c, i, j, k, ::Val{false}) = ask_line_alone(c, i, j, k)

@inline ask_lines(::Tuple{}, i, j, k, warps) = ()
@inline ask_lines(fields::Tuple, i, j, k, warps) = (ask_line(first(fields), i, j, k, warps), ask_lines(Base.tail(fields), i, j, k, warps)...)

@inline set_bits(::Tuple{}, ::Tuple{}, n) = ()
@inline set_bits(words::Tuple, answers::Tuple, n) =
    (map(@inline((word, yes) -> word | LevelBits(yes) << n), first(words), first(answers)), set_bits(Base.tail(words), Base.tail(answers), n)...)

@inline no_bits(::Tuple{}) = ()
@inline no_bits(fields::Tuple) = ((zero(LevelBits), zero(LevelBits), zero(LevelBits)), no_bits(Base.tail(fields))...)

@inline store_words!(::Tuple{}, ::Tuple{}, word, line, row) = nothing
@inline function store_words!(lines::Tuple, words::Tuple, word, line, row)
    l, (occupied, first_cell, last_cell) = first(lines), first(words)
    @inbounds l.occupied[word, line, row] = occupied
    @inbounds l.first_cells[word, line, row] = first_cell
    @inbounds l.last_cells[word, line, row] = last_cell
    return store_words!(Base.tail(lines), Base.tail(words), word, line, row)
end

@inline store_beyond!(::Tuple{}, ::Tuple{}, line, row) = nothing
@inline function store_beyond!(lines::Tuple, words::Tuple, line, row)
    @inbounds first(lines).beyond[line, row] = first(first(words))
    return store_beyond!(Base.tail(lines), Base.tail(words), line, row)
end

@inline first_and_last_level(word, Nz) = LEVELS_PER_WORD * (word - 1) + 1, min(LEVELS_PER_WORD * word, Nz)

@inline function mark_lines!(i, j, stores, lines, fields, Nz, warps)
    line = line_index(i)
    for word in 1:cld(Nz, LEVELS_PER_WORD)
        k₁, k₂ = first_and_last_level(word, Nz)
        words = no_bits(fields)
        for k in k₁:k₂
            words = set_bits(words, ask_lines(fields, i, j, k, warps), k - k₁)
        end
        stores && store_words!(lines, words, word, line, j)
    end
    # Something can also come in through the bottom and the top, where a halo cell holds it
    words = set_bits(no_bits(fields), ask_lines(fields, i, j, 0, warps), 0)
    words = set_bits(words, ask_lines(fields, i, j, Nz + 1, warps), 1)
    stores && store_beyond!(lines, words, line, j)
    return nothing
end

@kernel function _mark_lines!(lines, fields, Nz)
    i, j = @index(Global, NTuple)
    mark_lines!(i, j, (i - 1) % LINE_LENGTH == 0, lines, fields, Nz, Val(true))
end

@kernel function _mark_lines_without_warps!(lines, fields, Nz)
    line, j = @index(Global, NTuple)
    mark_lines!(LINE_LENGTH * line, j, true, lines, fields, Nz, Val(false))
end

function mark_lines!(arch, grid, lines, fields)
    if supports_warp_compaction(child_architecture(arch))       # each warp has the cells of one line
        launch!(arch, grid, :xy, _mark_lines!, lines, fields, size(grid, 3); workgroup = Val((LINE_LENGTH, 4)))
    else
        parameters = KernelParameters((size(grid, 1) ÷ LINE_LENGTH, size(grid, 2)), (0, 0))
        launch!(arch, grid, parameters, _mark_lines_without_warps!, lines, fields, size(grid, 3))
    end
    return nothing
end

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

@inline reset_counts!(lines) = (@inbounds lines.counts[1] = lines.counts[2] = zero(LevelBits); nothing)

@kernel function _find_reached_lines!(lines, grid)
    word, line, row = @index(Global, NTuple)
    for_each_tracer(find_reached_lines!, lines, word, line, row, grid)
    (word == 1) & (line == 1) & (row == 1) && for_each_tracer(reset_counts!, lines)
end

@inline function count_lines!(row, lines)
    occupied = reached = zero(LevelBits)
    for line in axes(lines.occupied, 2), word in axes(lines.occupied, 1)
        occupied += count_ones(@inbounds lines.occupied[word, line, row]) % LevelBits
        reached += count_ones(@inbounds lines.reached[word, line, row]) % LevelBits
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
    launch!(arch, grid, KernelParameters(size(first(lines).occupied), (0, 0, 0)), _find_reached_lines!, lines, grid)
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
    if visit_lines(counts, Val(REACHED), grid)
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
                @inbounds θ[i, j, k] = visited ? bounds_preserving_limiter(i, j, k, grid, scheme, c, Val(true)) : zero(FT)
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
