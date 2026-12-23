#####
##### Vertical Thomas sweeps in which the warps of a workgroup share out the levels of its columns
#####
##### With its scratch in local memory, a sweep can only have as many columns on a processor as fit there. If each warp has columns
##### of its own (`solve_columns_locally!`), few warps are left, each of them has few loads on their way, and memory waits for them.
#####
##### Only the elimination has to go from level to level. Here a workgroup takes `W` columns of several systems up and down once.
##### Some of its warps compute the rows, each at levels of its own. One more warp for each system eliminates the rows of the round
##### before meanwhile. So the number of warps doesn't depend on the number of columns that fit, and the arrays that the
##### systems have in common are loaded once.
#####

"""
    processor_storage(arch)

What the workgroups that run on one processor of `arch` at the same time share, `(; local_memory, reserved, registers)`: the bytes of
`@localmem`, the bytes of it that each workgroup needs for other things, and the number of 32-bit registers. `nothing` if column sweeps on
`arch` should not go in round trips.
"""
processor_storage(arch) = nothing

"""
    RoundTrip{W, P, N, E, Nz}()

The shape of a workgroup that solves `E` systems in `W` columns of `Nz` levels: `P` warps compute `N` rows each per round, and one more
warp for each system eliminates them.
"""
struct RoundTrip{W, P, N, E, Nz} end

warps(::RoundTrip{W, P, N, E}) where {W, P, N, E} = P + E

# Two numbers per level and system are kept for the way down: the ratio and the partial solution. Until a row is eliminated, its upper
# coefficient and right-hand side are in their place. Its diagonal and lower coefficient wait elsewhere, for two rounds and the top row.
waiting_rows(::RoundTrip{W, P, N}) where {W, P, N} = 2P * N + 1
numbers_in_local_memory(trip::RoundTrip{W, P, N, E, Nz}) where {W, P, N, E, Nz} = W * 2E * (Nz + waiting_rows(trip))

"""
    round_trip(storage, ::Type{FT}, W, E, Nz)

The shape of the workgroups for `E` systems of `Nz` levels with numbers of type `FT` on a processor with this
[`processor_storage`](@ref), or `nothing` if fewer than two of them fit on it. A single workgroup leaves the processor without work
while its warps wait for each other.

A warp needs about as long for one row of all `E` systems as another one for eliminating two rows of one system, so there are `2E` warps
for the rows. With two rows each they compute only every third one twice.
"""
function round_trip(storage, ::Type{FT}, W, E, Nz) where FT
    trip = RoundTrip{W, 2E, 2, E, Nz}()
    bytes = numbers_in_local_memory(trip) * sizeof(FT) + storage.reserved
    return Nz ≥ 4 && 2 * bytes ≤ storage.local_memory ? trip : nothing
end

round_trip(::Nothing, FT, W, E, Nz) = nothing

# The registers of a work item with which two workgroups fit on a processor
registers_per_item(storage, trip::RoundTrip{W}) where W = 8 * (storage.registers ÷ (2 * W * warps(trip)) ÷ 8)

#####
##### Rows
#####

# Several systems at once. A type that holds systems with arguments in common has a method of its own, which loads those once: if each system
# brought its own copy of a number into the next round, the compiler wouldn't see that they are the same, and compute with each of them.
@inline load_rows(i, j, k, grid, systems::Tuple, N) =
    first(load_rows(i, j, k, grid, first(systems), N)), map(columns -> last(load_rows(i, j, k, grid, columns, N)), systems)

@inline all_rows(i, j, k, (grid, systems), N, at_top) =
    map(columns -> rows_from_below(i, j, k, grid, columns, N, at_top), tuple_of_systems(systems))

# Tell the compiler that `condition` holds
@inline assume(condition::Bool) = Base.llvmcall(("""
    declare void @llvm.assume(i1)
    define void @entry(i8 %x) #0 {
        %condition = trunc i8 %x to i1
        call void @llvm.assume(i1 %condition)
        ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{Bool}, condition)

has_levels(T) = T <: LoadedLevels || any(has_levels, fieldtypes(T))

"""
    take_levels(here, loaded)

Return `here`, which [`load_rows`](@ref) made for some rows, with the numbers of `loaded`, which it made for the same rows in the round
before. The compiler can choose between loaded levels only if it knows how far a level is from the first of them. It doesn't if that one
comes from the round before, but it does for `here`, whose own loads nobody needs then.
"""
@generated function take_levels(here::T, loaded::T) where T
    T <: LoadedLevels && return :($(Expr(:meta, :inline)); LoadedLevels(loaded.levels, here.i, here.j, here.k₀, here.array))
    has_levels(T) || return :($(Expr(:meta, :inline)); here)
    fields = [:(take_levels(getfield(here, $n), getfield(loaded, $n))) for n = 1:fieldcount(T)]
    return :($(Expr(:meta, :inline)); $(T <: Tuple ? Expr(:tuple, fields...) : Expr(:new, T, fields...)))
end

# `adapt(NoLevels(), loaded)` has zeros in place of all loaded numbers
struct NoLevels end

@inline Adapt.adapt(::NoLevels, array::AbstractArray) = array
@inline Adapt.adapt(::NoLevels, loaded::LoadedLevels) = LoadedLevels(map(zero, loaded.levels), loaded.i, loaded.j, loaded.k₀, loaded.array)
@inline Adapt.adapt(to::NoLevels, sum::SumOfArrays{N}) where N = SumOfArrays{N}(map(array -> adapt(to, array), sum.arrays)...)

@inline function rows_from_below(i, j, k, grid, columns, N, at_top)
    rows, _ = next_rows(i, j, k, grid, columns, state_below(i, j, k, grid, columns), N, at_top)
    return rows
end

# Row `k` of system `s` until it is eliminated
@inline function put_row!(scratch, waiting, lane, k, slot, s, (cᵏ⁻¹, bᵏ, aᵏ⁻¹, fᵏ))
    @inbounds begin
        scratch[lane, k, 2s-1] = cᵏ⁻¹
        scratch[lane, k, 2s] = fᵏ
        waiting[lane, slot, 2s-1] = bᵏ
        waiting[lane, slot, 2s] = aᵏ⁻¹
    end
    return nothing
end

@inline put_row_of_all!(scratch, waiting, lane, k, slot, n, rows::NTuple{E, Any}) where E =
    ntuple(s -> (Base.@_inline_meta; put_row!(scratch, waiting, lane, k, slot, s, rows[s][n])), Val(E))

# How many places are before those of a round: the rows of two rounds take turns
@inline places_before(round, ::RoundTrip{W, P, N}) where {W, P, N} = ifelse(isodd(round), 0, P * N)

# Compute the `N` rows from `k⁻ = min(k, top - N)` on, and put down those that this warp owns, from `k` to the last one below the top.
# Row `k` has the place `slot`.
@inline function put_rows_below_top!(scratch, waiting, lane, slot, i, j, k, top, grid, systems, loaded, trip::RoundTrip{W, P, N}) where {W, P, N}
    k⁻ = min(k, top - N)
    # No row here is the first or the last one, so nothing in it has to ask whether its faces are inside
    assume(k⁻ ≥ 2)
    assume(k⁻ + N ≤ size(grid, 3))
    rows = all_rows(i, j, k⁻, take_levels(load_rows(i, j, k⁻, grid, systems, Val(N)), loaded), Val(N), Val(false))
    ntuple(Val(N)) do n
        @inline
        kⁿ = k⁻ + n - 1
        kⁿ ≥ k && put_row_of_all!(scratch, waiting, lane, kⁿ, slot + kⁿ - k, n, rows)
        nothing
    end
    return nothing
end

# (its diagonal in the place of a ratio that the first row doesn't have)
@inline function put_first_row!(scratch, lane, s, (b¹, f¹))
    @inbounds scratch[lane, 1, 2s-1] = b¹
    @inbounds scratch[lane, 1, 2s] = f¹
    return nothing
end

@inline put_first_row_of_all!(scratch, lane, i, j, grid, systems::NTuple{E, Any}) where E =
    ntuple(s -> (Base.@_inline_meta; put_first_row!(scratch, lane, s, first(first_row(i, j, grid, systems[s])))), Val(E))

#####
##### Elimination and substitution
#####

"""
    divide_zeros(a, b)

Return `a / b`, every bit of it, for an `a` that is often zero. An NVIDIA GPU divides exactly by a short way that isn't safe near the limits
of the exponent. It also leaves it if `a` is zero, and all warps of the elimination wait for that. So a zero gets a stand-in, and the
quotient is multiplied by the zero, which gives it its sign. The largest stand-in whose quotient is finite for each `b` but zero is
2^-22 for `Float32`.
"""
@inline function divide_zeros(a::T, b::T) where T <: Base.IEEEFloat
    stand_in = nextfloat(zero(T)) * exp2(T(exponent(floatmax(T))))
    quotient = ifelse(a == 0, stand_in, a) / b
    return ifelse(a == 0, quotient * a, quotient)
end

@inline function eliminate_row!(scratch, waiting, lane, k, slot, s, β, ϕ⁻)
    @inbounds begin
        cᵏ⁻¹, fᵏ = scratch[lane, k, 2s-1], scratch[lane, k, 2s]
        bᵏ, aᵏ⁻¹ = waiting[lane, slot, 2s-1], waiting[lane, slot, 2s]
        tᵏ = divide_zeros(cᵏ⁻¹, β)
        β = bᵏ - masked_multiply(aᵏ⁻¹, tᵏ)
        ϕ⁻ = eliminate(fᵏ, aᵏ⁻¹, ϕ⁻, β, divide_zeros)
        scratch[lane, k, 2s-1] = tᵏ
        scratch[lane, k, 2s] = ϕ⁻
    end
    return β, ϕ⁻
end

# The way down of system `s`, which has the solution `ϕ⁺` at the top. The systems have arrays of different types.
@inline substitute_column!(s, n, i, j, bottom, top, ::Tuple{}, scratch, lane, ϕ⁺, stores) = nothing

@inline function substitute_column!(s, n, i, j, bottom, top, ϕ::Tuple, scratch, lane, ϕ⁺, stores)
    if s == n
        stores && @inbounds first(ϕ)[i, j, top] = ϕ⁺
        for k = (top - 1):-1:bottom
            ϕ⁺ = @inbounds convert(eltype(scratch), substitute(scratch[lane, k, 2s], scratch[lane, k+1, 2s-1], ϕ⁺))
            stores && @inbounds first(ϕ)[i, j, k] = ϕ⁺
        end
    else
        substitute_column!(s, n + 1, i, j, bottom, top, Base.tail(ϕ), scratch, lane, ϕ⁺, stores)
    end
    return nothing
end

@kernel function _solve_columns_in_round_trips!(ϕ, systems, grid, trip::RoundTrip{W, P, N, E, Levels}) where {W, P, N, E, Levels}
    item, m, j = @index(Global, NTuple)
    lane, warp = mod1(item, W), (item - 1) ÷ W + 1

    # (the constant `Levels` only gives the local memory its size, see `solve_column_locally!`)
    @uniform bottom, top = 1, size(grid, 3)
    @uniform rounds = cld(top - bottom - 1, P * N)
    scratch = @localmem eltype(grid) (W, Levels, 2E)
    waiting = @localmem eltype(grid) (W, 2P * N + 1, 2E)

    # Lanes beyond the end of the grid solve its last column, too, and store nothing
    i = min((m - 1) * W + lane, size(grid, 1))
    stores = (m - 1) * W + lane ≤ size(grid, 1)

    computes_rows = warp ≤ P
    if warp == 1
        put_first_row_of_all!(scratch, lane, i, j, grid, tuple_of_systems(systems))
    elseif warp == 2
        top_rows = all_rows(i, j, top, load_rows(i, j, top, grid, systems, Val(1)), Val(1), Val(true))
        put_row_of_all!(scratch, waiting, lane, top, 2P * N + 1, 1, top_rows)
    end

    k = bottom + (warp - 1) * N + 1  # the first of the rows that this warp computes next
    loaded = load_rows(i, j, min(k, top - N), grid, systems, Val(N))
    s = warp - P                     # the system that this warp eliminates
    β = ϕ⁻ = zero(eltype(scratch))

    for round = 1:rounds
        if computes_rows
            # The loads of the next round begin before the arithmetic of this one
            next = load_rows(i, j, min(k + P * N, top - N), grid, systems, Val(N))
            slot = places_before(round, trip) + (warp - 1) * N + 1
            put_rows_below_top!(scratch, waiting, lane, slot, i, j, k, top, grid, systems, loaded, trip)
            loaded = next
            k += P * N
        else
            # (if these warps kept what they have, each use of a number would be a variable of the loop, and equal divisions would be done twice)
            loaded = adapt(NoLevels(), loaded)
        end

        @synchronize

        if !computes_rows
            if round == 1
                β = @inbounds scratch[lane, bottom, 2s-1]
                ϕ⁻ = @inbounds divide_zeros(scratch[lane, bottom, 2s], β)
                @inbounds scratch[lane, bottom, 2s] = ϕ⁻
            end
            below = bottom + (round - 1) * P * N
            for n = 1:min(P * N, top - 1 - below)
                β, ϕ⁻ = eliminate_row!(scratch, waiting, lane, below + n, places_before(round, trip) + n, s, β, ϕ⁻)
            end
        end
    end

    if !computes_rows
        _, ϕ⁺ = eliminate_row!(scratch, waiting, lane, top, 2P * N + 1, s, β, ϕ⁻)
        substitute_column!(s, 1, i, j, bottom, top, ϕ, scratch, lane, ϕ⁺, stores)
    end
end

#####
##### Which systems go in round trips
#####

# The numbers of one row of each system. Only their type is asked for.
one_row_of_all(grid, systems) = map(first, all_rows(1, 1, 2, load_rows(1, 1, 2, grid, systems, Val(1)), Val(1), Val(false)))

# Local memory has the numbers of the grid. Rows with other numbers would lose digits in it.
keeps_all_digits(grid::G, systems::S, ::Val{E}) where {G, S, E} =
    Base.promote_op(one_row_of_all, G, S) === NTuple{E, NTuple{4, eltype(grid)}}

"""
    solve_columns_in_round_trips!(ϕ::Tuple, systems, grid; hints = (;))

Solve several vertical `systems` for the arrays `ϕ` in one launch whose workgroups share out the levels of their columns among their warps,
and return whether this was possible. It isn't for a single system, and if [`round_trip`](@ref) finds no shape.
"""
function solve_columns_in_round_trips!(ϕ::Tuple, systems, grid; hints = (;))
    arch = architecture(grid)
    storage = processor_storage(child_architecture(arch))
    E = length(ϕ)
    !isnothing(storage) && E > 1 && all(ϕ -> ϕ isa AbstractArray, ϕ) || return false
    all(has_state_below, tuple_of_systems(systems)) && keeps_all_digits(grid, systems, Val(E)) || return false

    W = KernelInterface.sub_group_size(device(arch))
    Nx, Ny, Nz = size(grid)
    trip = round_trip(storage, eltype(grid), W, E, Nz)
    (isnothing(trip) || Nx < W) && return false

    launch_round_trips!(ϕ, systems, grid, trip; maxregs = registers_per_item(storage, trip), hints...)
    return true
end

function launch_round_trips!(ϕ, systems, grid, trip::RoundTrip{W}; hints...) where W
    Nx, Ny, _ = size(grid)
    items = W * warps(trip)
    launch!(architecture(grid), grid, (items, cld(Nx, W), Ny), HintedKernel(_solve_columns_in_round_trips!, values(hints)),
            ϕ, systems, grid, trip; workgroup = Val((items, 1, 1)))
    return nothing
end
