#####
##### Vertical systems solved in one march up the columns, without local memory and without a loop back down
#####
##### The way down of a sweep computes `x = h - t x⁺`, with `x⁺` the solution one level higher. This is monotone in `x⁺`, also with
##### rounding. So take an interval that surely holds the solution some levels higher and go down from both of its ends: if both
##### arrive at the same bits, these are the bits of the solution. The columns of a warp do that for level `k - W` as soon as they have
##### eliminated level `k`, with the last levels in registers. Where systems have strong diagonals, a few levels are enough.
#####
##### Where a level doesn't settle, the warp stores `h` and `t`, and goes down once from the next level that does. `open` is the
##### lowest level that isn't finished. The ground, the lid and what never settles take the same path.
#####
##### A column solves its systems again at the end, one after the other and as the ordinary sweep does, if
##### - a solution isn't in the interval. (Both ends can agree on a finite number although the solution above is NaN.)
##### - a quotient may have other bits than a division, see `Utils.exact_quotient`.
##### - the march solves simpler systems than the ones that are meant, and they differ in this column.
##### So the right-hand sides must not be the solutions.
#####

# `h[d + 1]` is the partial solution of level `k - d`, and `t[d + 1]` the ratio between the levels `k - d` and `k - d + 1`
struct LastLevels{H, T}
    h :: H
    t :: T
end

@inline fill_levels(h, t, N) = LastLevels(ntuple(_ -> h, N), ntuple(_ -> t, N))
@inline push_level(last::LastLevels, h, t) = LastLevels((h, Base.front(last.h)...), (t, Base.front(last.t)...))

# The product isn't masked as in `substitute`. That only matters where `x⁺` is infinite or NaN, and then a check fails
@inline substitute_unmasked(h, t, x⁺) = map((h, t, x⁺) -> (Base.@_inline_meta; h - Utils.rounded_product(t, x⁺)), h, t, x⁺)

# The interval `±limit` that the solutions are expected in, and the steps of the quotients. With `ExactOrDoubtful()` a column in doubt is
# solved again, and steps go that a check makes needless (`F216` switches it on)
struct Expectation{S}
    limit :: Float32
    steps :: S
end

# The first step from both ends of the interval. The product of a ratio and a power of two is exact, so the sum can be fused with it
@inline substitute_limits(h, t, e::Expectation) = substitute_unmasked(h, t, map(_ -> -e.limit, h)), substitute_unmasked(h, t, map(_ -> e.limit, h))
@inline substitute_limits(h, t, e::Expectation{Utils.ExactOrDoubtful}) =
    map((h, t) -> (Base.@_inline_meta; fma(-t, -e.limit, h)), h, t), map((h, t) -> (Base.@_inline_meta; fma(-t, e.limit, h)), h, t)

# The solution `W` levels below an unknown one, from both ends of its interval
@generated function substitute_from_both_ends(last, e, ::Val{W}) where W
    steps = [:(x₁ = substitute_unmasked(last.h[$d], last.t[$d], x₁); x₂ = substitute_unmasked(last.h[$d], last.t[$d], x₂)) for d in 2:(W + 1)]
    return :(Base.@_inline_meta; (x₁, x₂) = substitute_limits(last.h[1], last.t[1], e); $(steps...); return x₁, x₂)
end

@inline same_bits(x::T, y::T) where T = reinterpret(Unsigned, x) == reinterpret(Unsigned, y)
@inline same_bits(x::Tuple, y::Tuple) = !any_of(map((x, y) -> (Base.@_inline_meta; !same_bits(x, y)), x, y))
@inline any_of(x::Tuple{}) = false
@inline any_of(x::Tuple) = first(x) | any_of(Base.tail(x))
@inline any_outside(x, limit) = any_of(map(x -> (Base.@_inline_meta; !(abs(x) <= limit)), x))
@inline any_inexact(divisors) = any_of(map(b -> (Base.@_inline_meta; !Utils.reciprocal_is_exact(b)), divisors))

# An ordinary sweep keeps the right-hand side instead of dividing by a pivot below `10eps`
@inline keep_if_tiny(::Utils.AlwaysExact, h, f, β) = ifelse(abs(β) > 10 * eps(typeof(β)), h, f), !Utils.reciprocal_is_exact(β)
@inline keep_if_tiny(::Utils.ExactOrDoubtful, h, f, β) = h, !Utils.reciprocal_is_exact(β, 2f0^-19)      # (larger than that)

# Row `k` of one system: its partial solution, the ratio to the level above, and whether a quotient fails its check
@inline function eliminate_with_reciprocal(steps, b, a, f, h⁻, t⁻, c)
    β = b - Utils.rounded_product(a, t⁻)
    β⁻¹ = Utils.reciprocal(β, steps)
    h, h_fails = Utils.exact_quotient(f - Utils.rounded_product(a, h⁻), β, β⁻¹, steps)
    t, t_fails = Utils.exact_quotient(c, β, β⁻¹, steps)
    h, β_fails = keep_if_tiny(steps, h, f, β)
    return h, t, h_fails | t_fails | β_fails
end

# An entry beside the diagonal can be a zero whose sign comes from what the march leaves out. Its product is a zero, too, and
# subtracting that changes something only if it is subtracted from -0: that stays -0 or becomes +0. From +0 it's +0 with both signs
@inline zero_sign_matters(entry, x) = iszero(entry) & (reinterpret(Unsigned, x) == reinterpret(Unsigned, -zero(x)))

# A matrix without a right-hand side, whose rows are asked for one level ahead of it
struct NoRightHandSide end
@inline get_coefficient(i, j, k, grid, ::NoRightHandSide, p, ::ZDirection, args...) = nothing

"""
    with_right_hand_side(columns, f)

The systems `columns` with the right-hand side `f`. Types of systems that [`march_columns!`](@ref) shall solve have to extend it.
"""
with_right_hand_side(columns::TridiagonalColumns, f) = TridiagonalColumns(columns.a, columns.b, columns.c, f, columns.p, columns.args)

# Beyond the top row a right-hand side is read from the solution's array: whoever has made it only fills the levels of the rows
@inline top_right_hand_side(i, j, N, f, ϕ) = LoadedLevels((@inbounds(f[i, j, N]),), i, j, N, ϕ)

@inline row(rows) = first(first(rows))
@inline function next_row(i, j, k, grid, columns, states, at_top)
    loaded = map(columns -> (Base.@_inline_meta; load_rows(i, j, k, grid, columns, Val(1))), columns)
    return map((loaded, state) -> (Base.@_inline_meta; compute_rows(i, j, k, loaded..., state, Val(1), at_top)), loaded, states)
end

@inline divide_level(steps, ::Tuple{}, x) = (), false
@inline function divide_level(steps, divisors::Tuple, x)
    quotients = map((x, b) -> (Base.@_inline_meta; Utils.exact_quotient(x, b, Utils.reciprocal(b, steps), steps)), x, divisors)
    return map(first, quotients), any_of(map(last, quotients))
end

@inline no_divisors(i, j, k, grid) = ()

# Do the simpler systems of the march differ from the ones that are meant at face `k`?
@inline never_differs(i, j, k, grid) = false
@inline any_zero_sign_matters(::typeof(never_differs), entries, x) = false
@inline any_zero_sign_matters(differs, entries, x) = any_of(map(zero_sign_matters, entries, x))
@inline entries_above(rows) = map(r -> row(r)[1], rows)      # of the row below: `rows` are the ones above it
@inline entries_below(rows) = map(r -> row(r)[3], rows)

# Store a finished level and its quotients, and return whether the solution is outside of the interval or a quotient fails its check
@inline function finish_level!(i, j, k, ϕ, quotients, divisors, x, e)
    store_level!(i, j, k, ϕ, x)
    q, fails = divide_level(e.steps, divisors, x)
    store_level!(i, j, k, quotients, q)
    return any_outside(x, e.limit) | fails
end

@inline function finish_levels_below!(i, j, m, open, grid, ϕ, ratios, quotients, divisors, arguments, x, e)
    failed = false
    for n in 1:(m - open)      # (counting down needs a call in the loop)
        k = m - n
        x = substitute_unmasked(read_level(i, j, k, ϕ), read_level(i, j, k, ratios), x)
        b = divisors(i, j, k, grid, arguments...)
        failed |= finish_level!(i, j, k, ϕ, quotients, b, x, e) | any_inexact(b)
    end
    return failed
end

@inline function finish_or_store_level!(i, j, m, open, grid, ϕ, ratios, quotients, divisors, arguments, b, last, e, ::Val{W}) where W
    x, x₂ = substitute_from_both_ends(last, e, Val(W))
    if iszero(warp_ballot(!same_bits(x, x₂)))
        failed = finish_level!(i, j, m, ϕ, quotients, b, x, e)
        open < m && (failed |= finish_levels_below!(i, j, m, open, grid, ϕ, ratios, quotients, divisors, arguments, x, e))
        return m + 1, failed
    end
    store_level!(i, j, m, ϕ, last.h[W + 1])
    store_level!(i, j, m, ratios, last.t[W + 1])
    return open, false
end

# The rest of the way down, from the top row on
@generated function finish_last_levels!(i, j, N, grid, ϕ, quotients, divisors, arguments, x, last, e, ::Val{W}) where W
    steps = [:(x = substitute_unmasked(last.h[$d], last.t[$d], x); b = divisors(i, j, N - $d, grid, arguments...);
               failed |= finish_level!(i, j, N - $d, ϕ, quotients, b, x, e) | any_inexact(b)) for d in 1:W]
    return :(Base.@_inline_meta; failed = false; $(steps...); return x, failed)
end

@inline eliminate_rows(steps, rows, f, h, t, above) =
    map((r, f, h, t, r⁺) -> (Base.@_inline_meta; eliminate_with_reciprocal(steps, row(r)[2], row(r)[3], f, h, t, row(r⁺)[1])), rows, f, h, t, above)

@inline function march_column!(i, j, grid, ϕ, systems, ratios, quotients, divisors, arguments, differs, question, e, ::Val{W}) where W
    N = size(grid, 3)
    matrices = map(system -> with_right_hand_side(system, NoRightHandSide()), systems)
    rhs = map(system -> system.f, systems)

    starts = map(matrix -> (Base.@_inline_meta; first_row(i, j, grid, matrix)), matrices)
    β = map(start -> first(first(start)), starts)
    next = next_row(i, j, 2, grid, matrices, map(last, starts), Val(false))
    h = map((f, β) -> f / β, read_level(i, j, 1, rhs), β)
    t = map((next, β) -> row(next)[1] / β, next, β)
    levels = fill_levels(h, t, Val(W + 1))
    open = 1
    failed = differs(i, j, 1, grid, question...) | differs(i, j, 2, grid, question...) | any_zero_sign_matters(differs, entries_above(next), h)

    # The row of level `k + 1` is made with level `k`, so that both quotients by a pivot stand beside each other. All loads of a round
    # are in front: what the divisors read, too, because they are checked in every round
    for k in 2:(N - 2)
        f = read_level(i, j, k, rhs)
        b = divisors(i, j, max(k - W, 1), grid, arguments...)
        failed |= differs(i, j, k + 1, grid, question...)
        above = next_row(i, j, k + 1, grid, matrices, map(last, next), Val(false))
        done = eliminate_rows(e.steps, next, f, h, t, above)
        failed |= any_inexact(b) | any_of(map(d -> d[3], done)) | any_zero_sign_matters(differs, entries_below(next), f)
        h, t, next = map(d -> d[1], done), map(d -> d[2], done), above
        failed |= any_zero_sign_matters(differs, entries_above(next), h)
        levels = push_level(levels, h, t)
        if k > W
            open, outside = finish_or_store_level!(i, j, k - W, open, grid, ϕ, ratios, quotients, divisors, arguments, b, levels, e, Val(W))
            failed |= outside
        end
    end

    k = N - 1
    f = read_level(i, j, k, rhs)
    b = divisors(i, j, k - W, grid, arguments...)
    rhs_of_top = read_level(i, j, N, rhs)
    tops = map((system, f, ϕ) -> (Base.@_inline_meta; with_right_hand_side(system, top_right_hand_side(i, j, N, f, ϕ))), systems, rhs, ϕ)
    above = next_row(i, j, N, grid, tops, map(last, next), Val(true))
    done = eliminate_rows(e.steps, next, f, h, t, above)
    failed |= any_inexact(b) | any_of(map(d -> d[3], done)) | any_zero_sign_matters(differs, entries_below(next), f)
    failed |= differs(i, j, N, grid, question...) | differs(i, j, N + 1, grid, question...)
    h, t = map(d -> d[1], done), map(d -> d[2], done)
    failed |= any_zero_sign_matters(differs, entries_above(above), h) | any_zero_sign_matters(differs, entries_below(above), map(r -> row(r)[4], above))
    # (the right-hand side of the top row can hold the product of a zero entry with a value on the lid)
    failed |= any_zero_sign_matters(differs, map(zero, rhs_of_top), rhs_of_top)
    levels = push_level(levels, h, t)
    open, outside = finish_or_store_level!(i, j, k - W, open, grid, ϕ, ratios, quotients, divisors, arguments, b, levels, e, Val(W))
    failed |= outside

    done = map((r, h, t) -> (Base.@_inline_meta; eliminate_with_reciprocal(e.steps, row(r)[2], row(r)[3], row(r)[4], h, t, zero(t))), above, h, t)
    x = map(first, done)
    b = divisors(i, j, N, grid, arguments...)
    failed |= any_inexact(b) | any_of(map(d -> d[3], done)) | finish_level!(i, j, N, ϕ, quotients, b, x, e)
    x, outside = finish_last_levels!(i, j, N, grid, ϕ, quotients, divisors, arguments, x, levels, e, Val(W))
    failed |= outside
    open < N - W && (failed |= finish_levels_below!(i, j, N - W, open, grid, ϕ, ratios, quotients, divisors, arguments, x, e))
    return failed
end

# A column as the ordinary sweep solves it, with the ratios in global memory
@inline function sweep_column!(i, j, grid, ϕ, columns, t)
    N = size(grid, 3)
    (β, f¹), state = first_row(i, j, grid, columns)
    ϕ⁻ = store_level!(i, j, 1, ϕ, divide(f¹, β))
    for k in 2:(N - 1)
        rows, state = next_rows(i, j, k, grid, columns, state, Val(1), Val(false))
        β, ϕ⁻ = eliminate_levels!(i, j, k, t, ϕ, rows, β, ϕ⁻)
    end
    top = with_right_hand_side(columns, top_right_hand_side(i, j, N, columns.f, ϕ))
    rows, _ = next_rows(i, j, N, grid, top, state, Val(1), Val(true))
    _, ϕ⁺ = eliminate_levels!(i, j, N, t, ϕ, rows, β, ϕ⁻)
    sweep_down!(AsksAtEveryLevel(), i, j, N, ϕ, t, ϕ, ϕ⁺, nothing, nothing, nothing)
    return nothing
end

@inline sweep_columns!(i, j, grid, ::Tuple{}, ::Tuple{}, ::Tuple{}) = nothing
@inline function sweep_columns!(i, j, grid, ϕ::Tuple, systems::Tuple, ratios::Tuple)
    sweep_column!(i, j, grid, first(ϕ), first(systems), first(ratios))
    return sweep_columns!(i, j, grid, Base.tail(ϕ), Base.tail(systems), Base.tail(ratios))
end

@inline divide_levels!(i, j, grid, ϕ, ::Tuple{}, divisors, arguments) = nothing
@inline function divide_levels!(i, j, grid, ϕ, quotients, divisors, arguments)
    for k in 1:size(grid, 3)
        store_level!(i, j, k, quotients, map(/, read_level(i, j, k, ϕ), divisors(i, j, k, grid, arguments...)))
    end
    return nothing
end

@kernel function _march_columns!(ϕ, systems, simpler, ratios, quotients, divisors, arguments, differs, question, grid, expectation, window)
    i, j = @index(Global, NTuple)
    columns = tuple_of_systems(systems)
    if march_column!(i, j, grid, ϕ, map(simpler, columns), ratios, quotients, divisors, arguments, differs, question, expectation, window)
        sweep_columns!(i, j, grid, ϕ, columns, ratios)
        divide_levels!(i, j, grid, ϕ, quotients, divisors, arguments)
    end
end

"""
    marches_columns(arch, grid)

Whether [`march_columns!`](@ref) is used on `arch`: only where that has been timed, and where all warps of a launch are whole.
"""
marches_columns(arch, grid) = false

@kernel function _spoil_levels!(arrays)
    i, j, k = @index(Global, NTuple)
    store_level!(i, j, k, arrays, map(a -> convert(eltype(a), NaN), arrays))
end

# With 96 registers 20 warps run beside each other on an H100, with the 128 that the compiler would choose only 16. Then some numbers are spilled,
# but hardly any inside of the loop up a column
const registers_of_march = (; maxregs = 96)

# The interval that the solutions are expected in, `±SOLUTION_INTERVAL[]`. With zero, every column is solved a second time
const SOLUTION_INTERVAL = Ref{Float64}(2^14)

"""
    can_march_columns(ϕ::Tuple, systems, grid; ratios, quotients = (), window = 4)

Whether [`march_columns!`](@ref) can solve these `systems`. Whoever stores right-hand sides elsewhere for its sake has to ask first.
"""
function can_march_columns(ϕ::Tuple, systems, grid; ratios::Tuple, quotients::Tuple = (), window = 4)
    columns = tuple_of_systems(systems)
    right_hand_sides = map(system -> system.f, columns)
    return eltype(grid) === Float32 && size(grid, 3) >= 2window + 4 && all(computes_rows_ahead, columns) &&
           all(f -> f isa AbstractArray{<:Any, 3}, right_hand_sides) &&
           all(a -> has_eltype(a, Float32), (ϕ..., right_hand_sides..., ratios..., quotients...))
end

"""
    march_columns!(ϕ::Tuple, systems, grid; ratios, quotients = (), divisors, arguments = (), simpler = identity, differs, question, limit = SOLUTION_INTERVAL[], window = 4)

Solve the vertical `systems` for the arrays `ϕ` in one march up each column, if [`can_march_columns`](@ref). It has the bits of
[`solve_columns_locally!`](@ref), if that divides exactly. The right-hand sides of the systems are arrays that aren't in `ϕ`. `ratios` are
as many arrays that nobody needs. No system may read what another one solves for. (With `Utils.SPOIL_UNREAD`, all of these arrays are full of
NaN afterwards, to find out who needs them after all.)

- `quotients` are arrays for `ϕ[n] / divisors(i, j, k, grid, arguments...)[n]`, such as velocities for momenta. Nothing that they overwrite may
  be read in the launch.
- `simpler(columns)` leaves something out of a system that is zero in most columns. `differs(i, j, k, grid, question...)` says for each face
  from 1 to `Nz + 1` whether it may be another number than zero there. The columns where it is are solved a second time.

A level is finished `window` levels behind the elimination, if the solution doesn't depend on what is above within `±limit`. `limit` has to be
zero or a power of two from 1 on, and any of these is right: a column with values beyond it is solved a second time.
"""
function march_columns!(ϕ::Tuple, systems, grid; ratios::Tuple, quotients::Tuple = (), divisors = no_divisors, arguments::Tuple = (),
                        simpler = identity, differs = never_differs, question::Tuple = (), limit = SOLUTION_INTERVAL[], window = 4, hints = registers_of_march,
                        steps = Utils.switched_on("F216") ? Utils.ExactOrDoubtful() : Utils.AlwaysExact())
    length(ratios) == length(ϕ) && length(quotients) in (0, length(ϕ)) ||
        throw(ArgumentError("There have to be as many ratios as solutions, and as many quotients or none."))
    (simpler === identity) == (differs === never_differs) ||
        throw(ArgumentError("`simpler` systems need the question `differs`, and the other way round."))
    iszero(limit) || limit >= 1 && ispow2(limit) || throw(ArgumentError("`limit` has to be zero or a power of two from 1 on, and is $limit."))
    can_march_columns(ϕ, systems, grid; ratios, quotients, window) ||
        throw(ArgumentError("These systems can't be solved in one march, see `can_march_columns`."))
    expectation = Expectation(convert(Float32, limit), steps)
    launch!(architecture(grid), grid, :xy, HintedKernel(_march_columns!, hints), ϕ, systems, simpler, ratios, quotients, divisors, arguments,
            differs, question, grid, expectation, Val(window); workgroup = Val((32, 4)))
    Utils.SPOIL_UNREAD[] &&
        launch!(architecture(grid), grid, :xyz, _spoil_levels!, (map(system -> system.f, tuple_of_systems(systems))..., ratios...))
    return nothing
end
