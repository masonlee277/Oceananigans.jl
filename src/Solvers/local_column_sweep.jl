#####
##### Vertical Thomas sweeps with ratios and partial solutions in the local memory of a workgroup
#####
##### The sweep of `solve_batched_tridiagonal_system_kernel!` writes a ratio and a partial solution at every level and
##### reads them again on the way down. Here they never leave the chip, and the rows of several levels are computed
##### before one of them is eliminated, so that the sweep waits for memory once per block of levels.
#####

"""
    ColumnScratch(memory, lane, slot)

The column `memory[lane, :, slot]` of one work item in an array of `@localmem`, indexed `(i, j, k)` like a field
of which the work item only uses its own column.
"""
struct ColumnScratch{T, M <: AbstractArray{T, 3}} <: AbstractArray{T, 3}
    memory :: M
    lane :: Int
    slot :: Int
end

Base.size(column::ColumnScratch) = (1, 1, size(column.memory, 2))
Base.@propagate_inbounds Base.getindex(column::ColumnScratch, i, j, k) = column.memory[column.lane, k, column.slot]
Base.@propagate_inbounds Base.setindex!(column::ColumnScratch, v, i, j, k) = column.memory[column.lane, k, column.slot] = v

"""
    SplitScratch{K, D}(memory)

Scratch of which only a part is in local memory: the ratios of all levels, and the partial solutions of levels 1 to `K`. Those above
wait in the arrays of the solution, where the final values go anyway. On the way down they are loaded `D` levels at a time, one round ahead.
"""
struct SplitScratch{K, D, M}
    memory :: M # (lane, number of the column)
end

SplitScratch{K, D}(memory) where {K, D} = SplitScratch{K, D, typeof(memory)}(memory)

# The first levels of a partial solution of a `SplitScratch`, behind `before` other numbers of the column
struct LowerLevels{T, M <: AbstractArray{T}} <: AbstractArray{T, 3}
    memory :: M
    lane :: Int
    before :: Int
end

Base.size(column::LowerLevels) = (1, 1, size(column.memory, 2) - column.before)
Base.@propagate_inbounds Base.getindex(column::LowerLevels, i, j, k) = column.memory[column.lane, column.before + k]
Base.@propagate_inbounds Base.setindex!(column::LowerLevels, v, i, j, k) = column.memory[column.lane, column.before + k] = v

# All levels of it
struct SplitColumn{K, T, L <: AbstractArray{T, 3}, A} <: AbstractArray{T, 3}
    lower :: L
    solution :: A
end

SplitColumn{K}(lower::AbstractArray{T, 3}, solution) where {K, T} = SplitColumn{K, T, typeof(lower), typeof(solution)}(lower, solution)

Base.size(column::SplitColumn) = size(column.solution)
Base.@propagate_inbounds Base.getindex(column::SplitColumn{K}, i, j, k) where K = k ≤ K ? column.lower[i, j, k] : column.solution[i, j, k]
Base.@propagate_inbounds Base.setindex!(column::SplitColumn{K}, v, i, j, k) where K = k ≤ K ? (column.lower[i, j, k] = v) : (column.solution[i, j, k] = v)

# The ratios and the partial solutions of a column. `scratch` is a `SplitScratch`, or an array `(lane, level, slot)` for all of them
@inline scratch_columns(memory::AbstractArray, lane, ϕ, Nz) =
    ColumnScratch(memory, lane, 1), ϕ isa Tuple ? ntuple(n -> ColumnScratch(memory, lane, n + 1), Val(length(ϕ))) : ColumnScratch(memory, lane, 2)

@inline scratch_columns(scratch::SplitScratch{K}, lane, ϕ, Nz) where K =
    LowerLevels(scratch.memory, lane, 0), map((lower, ϕ) -> SplitColumn{K}(lower, ϕ), lower_levels(scratch, lane, ϕ, Nz), ϕ)

@inline scratch_columns(scratch::SplitScratch{K}, lane, ϕ::AbstractArray, Nz) where K =
    LowerLevels(scratch.memory, lane, 0), SplitColumn{K}(lower_levels(scratch, lane, ϕ, Nz), ϕ)

@inline lower_levels(scratch::SplitScratch, lane, ϕ::AbstractArray, Nz) = LowerLevels(scratch.memory, lane, Nz)
@inline lower_levels(scratch::SplitScratch{K}, lane, ϕ::Tuple, Nz) where K = ntuple(n -> LowerLevels(scratch.memory, lane, Nz + (n - 1) * K), Val(length(ϕ)))

"""
    local_scratch_size(arch)

The number of bytes that `@localmem` can have in a kernel on `arch`, or 0 if column sweeps on `arch` should
keep their scratch in global memory.
"""
local_scratch_size(arch) = 0

# How many levels a sweep loads at a time. On a Tesla T4, 4 are faster than 2 or 8.
levels_per_block(arch) = 4

"""
    column_scratch_width(arch, grid, slots, Nz=size(grid, 3))

The number of columns that a workgroup sweeps with `slots` numbers per level in local memory, or `nothing` if they
don't fit or if `grid` has fewer columns in `x`.
"""
function column_scratch_width(arch, grid, slots, Nz = size(grid, 3))
    bytes = local_scratch_size(child_architecture(arch))
    bytes == 0 && return nothing
    width = KernelInterface.sub_group_size(device(arch))
    return width ≤ size(grid, 1) && width * Nz * slots * sizeof(eltype(grid)) ≤ bytes ? width : nothing
end

"""
    groups_beside_each_other(arch, width, bytes, registers = 0)

How many workgroups of `width` work items, with `bytes` of local memory each, run on one processor of `arch` at the same time, or `nothing`
if that isn't known. `registers` are those of one work item in the finished kernel, 0 for as few as you like.
"""
groups_beside_each_other(arch, width, bytes, registers = 0) = nothing

# Levels of partial solutions that are loaded together on the way down
levels_per_block_down(arch) = 8

"""
    levels_in_local_memory(arch, grid, width, fields, registers = 0)

Up to which level the partial solutions of `fields` arrays with the same matrix stay in local memory, so that more groups of `width`
columns run beside each other than with all of them there. `nothing` if there wouldn't be more.

About two thirds of a column's numbers stay, at least 55 % where only whole blocks can go, and there have to be a quarter more groups. In
times of an H100 with 100 levels, sending a third away paid, with 12 in place of 8 groups for one array and 5 in place of 3 for four, and
sending 45 % away lost some of it again: each of these numbers is stored to and loaded from global memory once more.
"""
function levels_in_local_memory(arch, grid, width, fields, registers = 0)
    FT, Nz, D = eltype(grid), size(grid, 3), levels_per_block_down(arch)
    groups(numbers) = groups_beside_each_other(arch, width, width * numbers * sizeof(FT), registers)
    all_numbers = Nz * (1 + fields)
    groups_with_all = groups(all_numbers)
    isnothing(groups_with_all) && return nothing
    most = groups(cld(2all_numbers, 3))
    4most ≥ 5groups_with_all || return nothing
    # whole blocks go away, so the sweep needs no other loop for what is left of one
    for K = (Nz - 1 - D):-D:1
        numbers = Nz + fields * K
        20numbers < 11all_numbers && break
        groups(numbers) ≥ most && return K
    end
    return nothing
end

#####
##### Levels that are loaded before a sweep computes with any of them
#####

# Levels `k₀` to `k₀ + N - 1` of the column `(i, j)` of `array`, held in registers. Everything else is loaded when it is read.
struct LoadedLevels{T, D, N, A} <: AbstractArray{T, D}
    levels :: NTuple{N, T}
    i :: Int
    j :: Int
    k₀ :: Int
    array :: A
end

@inline LoadedLevels(levels::NTuple{N, T}, i, j, k₀, array::AbstractArray{T, D}) where {N, T, D} =
    LoadedLevels{T, D, N, typeof(array)}(levels, i, j, k₀, array)

Base.size(loaded::LoadedLevels) = size(loaded.array)
Base.axes(loaded::LoadedLevels) = axes(loaded.array)

# An array on the stack for a tuple with an index that isn't a constant would be slow, and the compiler knows `n` only later
@inline pick_level(levels::Tuple{Any}, n) = first(levels)
@inline pick_level(levels::Tuple, n) = ifelse(n == 1, first(levels), pick_level(Base.tail(levels), n - 1))

@inline function Base.getindex(loaded::LoadedLevels{T, 3, N}, i::Integer, j::Integer, k::Integer) where {T, N}
    n = k - loaded.k₀ + 1
    return (i == loaded.i) & (j == loaded.j) & (1 ≤ n ≤ N) ? pick_level(loaded.levels, n) : @inbounds loaded.array[i, j, k]
end

@inline function Base.getindex(loaded::LoadedLevels{T, 1, N}, k::Integer) where {T, N}
    n = k - loaded.k₀ + 1
    return 1 ≤ n ≤ N ? pick_level(loaded.levels, n) : @inbounds loaded.array[k]
end

"""
    LoadLevels{N}(i, j, k₀)

`adapt(LoadLevels{N}(i, j, k₀), x)` loads levels `k₀` to `k₀ + N - 1` of column `(i, j)` of the three-dimensional arrays in `x`.
A sweep that divides at every level would otherwise wait for memory at every level, because a load can't pass the branches of a
division. Levels that nothing reads are not loaded, since the compiler removes them. All of the arrays must have these levels.
"""
struct LoadLevels{N}
    i :: Int
    j :: Int
    k₀ :: Int
end

@inline Adapt.adapt(to::LoadLevels{N}, array::AbstractArray{<:Any, 3}) where N =
    LoadedLevels(ntuple(n -> (Base.@_inline_meta; @inbounds array[to.i, to.j, to.k₀ + n - 1]), Val(N)), to.i, to.j, to.k₀, array)

# The adapted structure of a sum has the parents of its arrays, which have other indices
@inline Adapt.adapt(to::LoadLevels, sum::SumOfArrays{N}) where N = SumOfArrays{N}(map(array -> adapt(to, array), sum.arrays)...)

# Horizontal coordinates and metrics have other indices. The vertical ones are vectors, or numbers if the grid is regular.
@inline Adapt.adapt(to::LoadLevels, x::AbstractVecOrMat) = x

@inline Adapt.adapt(to::LoadLevels, z::StaticVerticalDiscretization) =
    StaticVerticalDiscretization(map(x -> load_spacings(to, x), (z.cᵃᵃᶠ, z.cᵃᵃᶜ, z.Δᵃᵃᶠ, z.Δᵃᵃᶜ, z.Δ⁻¹ᵃᵃᶠ, z.Δ⁻¹ᵃᵃᶜ))...)

@inline load_spacings(to::LoadLevels, x) = x
@inline load_spacings(to::LoadLevels{N}, x::AbstractVector) where N =
    LoadedLevels(ntuple(n -> (Base.@_inline_meta; @inbounds x[to.k₀ + n - 1]), Val(N)), to.i, to.j, to.k₀, x)

# Levels `k₀` to `k₀ + N - 1` of column `(i, j)`, and of its neighbors whose values are averaged at `(ℓx, ℓy)`
@inline function load_levels(i, j, k₀, x, ℓx, ℓy, ::Val{N}) where N
    x = adapt(LoadLevels{N}(i, j, k₀), x)
    x = ℓx isa Face ? adapt(LoadLevels{N}(i - 1, j, k₀), x) : x
    return ℓy isa Face ? adapt(LoadLevels{N}(i, j - 1, k₀), x) : x
end

# Grids with a bathymetry or a moving coordinate hold arrays with a single level
@inline load_spacings(i, j, k₀, grid, N) = grid
@inline load_spacings(i, j, k₀, grid::AbstractStaticGrid, ::Val{N}) where N = adapt(LoadLevels{N}(i, j, k₀), grid)

#####
##### The rows of a system
#####

"""
    TridiagonalColumns(a, b, c, f, p, args)

The vertical systems of a `BatchedTridiagonalSolver` with right-hand sides `f`, an array or a tuple of them. Other types of systems
can be solved with [`solve_columns_locally!`](@ref) if they extend [`first_row`](@ref), [`next_rows`](@ref) and
[`computes_rows_ahead`](@ref).
"""
struct TridiagonalColumns{A, B, C, F, P, D}
    a :: A
    b :: B
    c :: C
    f :: F
    p :: P
    args :: D
end

Adapt.@adapt_structure TridiagonalColumns

"""
    computes_rows_ahead(columns)

Whether no coefficient of the systems `columns` reads the solution, whose values change at another time than in the sweep in global
memory, and every array that they read has the levels above and below a row.
"""
computes_rows_ahead(columns) = false
computes_rows_ahead(columns::TridiagonalColumns) = computes_rows_ahead(columns.a, columns.b, columns.c, columns.args...)
computes_rows_ahead(a, b, c, args...) = false
computes_rows_ahead(::AbstractArray, ::AbstractArray, ::AbstractArray, args...) = true

@inline right_hand_side(i, j, k, grid, f, p, args) = get_coefficient(i, j, k, grid, f, p, ZDirection(), args...)
@inline right_hand_side(i, j, k, grid, f::Tuple, p, args) = map(f -> right_hand_side(i, j, k, grid, f, p, args), f)

"""
    first_row(i, j, grid, columns)

Return the diagonal and the right-hand side of row 1, and what the next rows need from it.
"""
@inline function first_row(i, j, grid, columns::TridiagonalColumns)
    b, f, p, args = columns.b, columns.f, columns.p, columns.args
    return (get_coefficient(i, j, 1, grid, b, p, ZDirection(), args...), right_hand_side(i, j, 1, grid, f, p, args)), nothing
end

"""
    load_rows(i, j, k, grid, columns, Val(N))

Return `grid` and `columns` with all levels loaded that [`next_rows`](@ref) reads for the rows `k` to `k + N - 1`. A sweep over several
systems calls it for all of them first, so it waits for memory once and not once for each system.
"""
@inline load_rows(i, j, k, grid, columns, N) = grid, columns

@inline function load_rows(i, j, k, grid, columns::TridiagonalColumns, ::Val{N}) where N
    a, c = map(x -> adapt(LoadLevels{N}(i, j, k - 1), x), (columns.a, columns.c))
    b, f = map(x -> adapt(LoadLevels{N}(i, j, k), x), (columns.b, columns.f))
    args = load_arguments(i, j, k - 1, columns.a, columns.args, Val(N + 2))
    return load_spacings(i, j, k - 1, grid, Val(N + 2)), TridiagonalColumns(a, b, c, f, columns.p, args)
end

"""
    next_rows(i, j, k, grid, columns, state, Val(N), at_top)

Return `(cᵏ⁻¹, bᵏ, aᵏ⁻¹, fᵏ)` for each of the rows `k` to `k + N - 1`, and what the next ones need from them. `at_top` is `Val(true)`
if the last one is the top row.
"""
@inline next_rows(i, j, k, grid, columns::TridiagonalColumns, state, N, at_top) =
    compute_rows(i, j, k, load_rows(i, j, k, grid, columns, N)..., state, N, at_top)

@inline function compute_rows(i, j, k, grid, columns::TridiagonalColumns, state, ::Val{N}, at_top) where N
    (; a, b, c, f, p, args) = columns
    rows = ntuple(Val(N)) do n
        @inline
        kⁿ = k + n - 1
        cᵏ⁻¹ = get_coefficient(i, j, kⁿ - 1, grid, c, p, ZDirection(), args...)
        bᵏ = get_coefficient(i, j, kⁿ, grid, b, p, ZDirection(), args...)
        aᵏ⁻¹ = get_coefficient(i, j, kⁿ - 1, grid, a, p, ZDirection(), args...)
        (cᵏ⁻¹, bᵏ, aᵏ⁻¹, right_hand_side(i, j, kⁿ, grid, f, p, args))
    end
    return rows, nothing
end

# The arguments of coefficients like `a`, with the levels `k₀` to `k₀ + N - 1` of what they read loaded
@inline load_arguments(i, j, k₀, a, args, N) = args

#####
##### The sweep
#####

@inline divide(f::Number, β) = f / β
@inline divide(f::Tuple, β) = map(f -> divide(f, β), f)

# As in the sweep in global memory, the right-hand side is kept where the system isn't diagonally dominant
@inline eliminate(f::Number, a, ϕ⁻, β) = ifelse(abs(β) > 10 * eps(typeof(ϕ⁻)), (f - masked_multiply(a, ϕ⁻)) / β, f)
@inline eliminate(f::Tuple, a, ϕ⁻::Tuple, β) = map((f, ϕ⁻) -> eliminate(f, a, ϕ⁻, β), f, ϕ⁻)

@inline substitute(ϕ★::Number, t, ϕ⁺) = ϕ★ - masked_multiply(t, ϕ⁺)
@inline substitute(ϕ★::Tuple, t, ϕ⁺::Tuple) = map((ϕ★, ϕ⁺) -> substitute(ϕ★, t, ϕ⁺), ϕ★, ϕ⁺)

# Return what is stored, which has the type of the array
@inline function store_level!(i, j, k, ϕ, ϕᵏ)
    ϕᵏ = convert(eltype(ϕ), ϕᵏ)
    @inbounds ϕ[i, j, k] = ϕᵏ
    return ϕᵏ
end

@inline store_level!(i, j, k, ϕ::Tuple, ϕᵏ::Tuple) = map((ϕ, ϕᵏ) -> store_level!(i, j, k, ϕ, ϕᵏ), ϕ, ϕᵏ)

@inline read_level(i, j, k, ϕ) = @inbounds ϕ[i, j, k]
@inline read_level(i, j, k, ϕ::Tuple) = map(ϕ -> read_level(i, j, k, ϕ), ϕ)

@inline eliminate_levels!(i, j, k, t, ϕ★, ::Tuple{}, β, ϕ⁻) = β, ϕ⁻

@inline function eliminate_levels!(i, j, k, t, ϕ★, rows::Tuple, β, ϕ⁻)
    cᵏ⁻¹, bᵏ, aᵏ⁻¹, fᵏ = first(rows)
    tᵏ = store_level!(i, j, k, t, cᵏ⁻¹ / β)
    β = bᵏ - masked_multiply(aᵏ⁻¹, tᵏ)
    ϕ⁻ = store_level!(i, j, k, ϕ★, eliminate(fᵏ, aᵏ⁻¹, ϕ⁻, β))
    return eliminate_levels!(i, j, k + 1, t, ϕ★, Base.tail(rows), β, ϕ⁻)
end

# Solve the systems `columns` of column `(i, j)` for `ϕ`, an array or a tuple of arrays, with the rows of `B` levels at a time
@inline function solve_column_locally!(i, j, grid, ϕ, columns, scratch, lane, ::Val{Nz}, ::Val{B}) where {Nz, B}
    t, ϕ★ = scratch_columns(scratch, lane, ϕ, Nz)

    (β, f¹), state = first_row(i, j, grid, columns)
    ϕ⁻ = store_level!(i, j, 1, ϕ★, divide(f¹, β))

    # The constant `Nz` only says how many rows are at the top. With constant levels the compiler would simplify the rows, fuse other products with
    # sums than in the sweep in global memory, and unroll the way down.
    N = size(grid, 3)
    top_levels = mod1(Nz - 1, B)
    for k = 2:B:(N - top_levels)
        rows, state = next_rows(i, j, k, grid, columns, state, Val(B), Val(false))
        β, ϕ⁻ = eliminate_levels!(i, j, k, t, ϕ★, rows, β, ϕ⁻)
    end
    k = N - top_levels + 1
    rows, _ = next_rows(i, j, k, grid, columns, state, Val(top_levels), Val(true))
    _, ϕ⁺ = eliminate_levels!(i, j, k, t, ϕ★, rows, β, ϕ⁻)
    store_level!(i, j, N, ϕ, ϕ⁺)
    sweep_down!(i, j, N, ϕ, t, ϕ★, ϕ⁺, scratch, lane, Val(Nz))
    return nothing
end

@inline function sweep_down!(i, j, N, ϕ, t, ϕ★, ϕ⁺, scratch, lane, Nz)
    for k = (N - 1):-1:1
        ϕ⁺ = store_level!(i, j, k, ϕ, substitute(read_level(i, j, k, ϕ★), read_level(i, j, k + 1, t), ϕ⁺))
    end
    return nothing
end

# The partial solutions of levels `k` to `k - D + 1` from the arrays of the solution
@inline load_downwards(i, j, k, ϕ, ::Val{D}) where D = ntuple(m -> (Base.@_inline_meta; read_level(i, j, k - m + 1, ϕ)), Val(D))

@inline substitute_levels!(i, j, k, ϕ, t, ::Tuple{}, ϕ⁺) = ϕ⁺

@inline function substitute_levels!(i, j, k, ϕ, t, ϕ★::Tuple, ϕ⁺)
    ϕ⁺ = store_level!(i, j, k, ϕ, substitute(first(ϕ★), read_level(i, j, k + 1, t), ϕ⁺))
    return substitute_levels!(i, j, k - 1, ϕ, t, Base.tail(ϕ★), ϕ⁺)
end

@inline function sweep_down!(i, j, N, ϕ, t, ϕ★, ϕ⁺, scratch::SplitScratch{K, D}, lane, ::Val{Nz}) where {K, D, Nz}
    k = N - 1
    next_levels = load_downwards(i, j, k, ϕ, Val(D))
    for _ in 1:((Nz - 1 - K) ÷ D)
        levels = next_levels
        next_levels = load_downwards(i, j, max(k - D, K + D), ϕ, Val(D)) # in the last round nobody needs them: the same ones once more
        ϕ⁺ = substitute_levels!(i, j, k, ϕ, t, levels, ϕ⁺)
        k -= D
    end
    lower = lower_levels(scratch, lane, ϕ, Nz)
    for k = K:-1:1
        ϕ⁺ = store_level!(i, j, k, ϕ, substitute(read_level(i, j, k, lower), read_level(i, j, k + 1, t), ϕ⁺))
    end
    return nothing
end

#####
##### Several systems in one work item
#####
##### If every workgroup solves one system, the launch comes back to a column for the next system when the cache has long lost what the
##### first one loaded there. So systems that have a density or a diffusivity in common load it from global memory once each. Here a
##### work item solves all systems of its column, each with its own matrix, and loads what they share once.
#####

# The first `K` levels of the partial solutions, and the ratios, of system `n`
@inline column_of_system(n, memory, lane, ϕ, ::Val{Nz}, ::Val{K}) where {Nz, K} =
    (t = LowerLevels(memory, lane, (n - 1) * (Nz + K)), lower = LowerLevels(memory, lane, (n - 1) * (Nz + K) + Nz), ϕ = ϕ)

@inline partial_solution(column, ::Val{K}) where K = SplitColumn{K}(column.lower, column.ϕ)

@inline function first_levels!(i, j, grid, columns, system, K)
    (β, f¹), state = first_row(i, j, grid, system)
    return (; β, ϕ⁻ = store_level!(i, j, 1, partial_solution(columns, K), divide(f¹, β)), state)
end

# Rows `k` to `k + N - 1` of all systems: first all loads, then all rows, and then all stores
@inline function eliminate_systems!(i, j, k, grid, columns::Tuple, systems::Tuple, sweeps::Tuple, K, N, at_top)
    loaded = map(system -> (Base.@_inline_meta; load_rows(i, j, k, grid, system, N)), systems)
    rows = map((loaded, sweep) -> (Base.@_inline_meta; compute_rows(i, j, k, loaded..., sweep.state, N, at_top)), loaded, sweeps)
    return map(columns, rows, sweeps) do column, (rows, state), sweep
        Base.@_inline_meta
        β, ϕ⁻ = eliminate_levels!(i, j, k, column.t, partial_solution(column, K), rows, sweep.β, sweep.ϕ⁻)
        (; β, ϕ⁻, state)
    end
end

@inline function solve_systems_together!(i, j, grid, ϕ::Tuple, systems::Tuple, memory, lane, Nz_value::Val{Nz}, K_value::Val{K}, ::Val{D}, ::Val{B}) where {Nz, K, D, B}
    columns = ntuple(n -> (Base.@_inline_meta; column_of_system(n, memory, lane, ϕ[n], Nz_value, K_value)), Val(length(ϕ)))
    sweeps = map((column, system) -> (Base.@_inline_meta; first_levels!(i, j, grid, column, system, K_value)), columns, systems)

    # (`N` isn't a constant for the reason given in `solve_column_locally!`)
    N = size(grid, 3)
    top_levels = mod1(Nz - 1, B)
    for k = 2:B:(N - top_levels)
        sweeps = eliminate_systems!(i, j, k, grid, columns, systems, sweeps, K_value, Val(B), Val(false))
    end
    sweeps = eliminate_systems!(i, j, N - top_levels + 1, grid, columns, systems, sweeps, K_value, Val(top_levels), Val(true))
    ϕ⁺ = map((column, sweep) -> (Base.@_inline_meta; store_level!(i, j, N, column.ϕ, sweep.ϕ⁻)), columns, sweeps)

    k = N - 1
    next_levels = map(column -> (Base.@_inline_meta; load_downwards(i, j, k, column.ϕ, Val(D))), columns)
    for _ in 1:((Nz - 1 - K) ÷ D)
        levels = next_levels
        next_k = max(k - D, K + D) # in the last round nobody needs them: the same ones once more
        next_levels = map(column -> (Base.@_inline_meta; load_downwards(i, j, next_k, column.ϕ, Val(D))), columns)
        ϕ⁺ = map((column, levels, ϕ⁺) -> (Base.@_inline_meta; substitute_levels!(i, j, k, column.ϕ, column.t, levels, ϕ⁺)), columns, levels, ϕ⁺)
        k -= D
    end
    for k = K:-1:1
        ϕ⁺ = map((column, ϕ⁺) -> (Base.@_inline_meta; store_level!(i, j, k, column.ϕ, substitute(read_level(i, j, k, column.lower), read_level(i, j, k + 1, column.t), ϕ⁺))), columns, ϕ⁺)
    end
    return nothing
end

@kernel function solve_systems_together_locally!(ϕ, systems, grid, ::Val{W}, ::Val{Nz}, ::Val{S}, ::Val{B}) where {W, Nz, S, B}
    i, j = @index(Global, NTuple)
    lane = @index(Local, Linear)
    memory = @localmem eltype(grid) (W, length(ϕ) * (Nz + S[2]))
    solve_systems_together!(i, j, grid, ϕ, tuple_of_systems(systems), memory, lane, Val(Nz), Val(S[2]), Val(S[3]), Val(B))
end

"""
    tuple_of_systems(systems)

Return `systems` as a tuple. Systems that have arguments in common can be of another type, which passes them to the kernel only once.
"""
@inline tuple_of_systems(systems::Tuple) = systems

@inline solve_nth_column!(n, i, j, grid, ϕ::Tuple{Any}, systems::Tuple{Any}, scratch, lane, sizes...) =
    solve_column_locally!(i, j, grid, first(ϕ), first(systems), scratch, lane, sizes...)

@inline function solve_nth_column!(n, i, j, grid, ϕ::Tuple, systems::Tuple, scratch, lane, sizes...)
    if n == 1
        solve_column_locally!(i, j, grid, first(ϕ), first(systems), scratch, lane, sizes...)
    else
        solve_nth_column!(n - 1, i, j, grid, Base.tail(ϕ), Base.tail(systems), scratch, lane, sizes...)
    end
    return nothing
end

# What a workgroup of `W` columns has in local memory: `S` is a number of slots for all levels, or `(fields, K, D)` for a `SplitScratch`
@inline scratch_size(W, Nz, S::Int) = (W, Nz, S)
@inline scratch_size(W, Nz, (fields, K, D)::Tuple) = (W, Nz + fields * K)
@inline as_scratch(memory, ::Val{S}) where S = S isa Int ? memory : SplitScratch{S[2], S[3]}(memory)

@kernel function solve_tridiagonal_columns_locally!(ϕ, columns, grid, ::Val{W}, ::Val{Nz}, ::Val{S}, ::Val{B}) where {W, Nz, S, B}
    i, j = @index(Global, NTuple)
    lane = @index(Local, Linear)
    memory = @localmem eltype(grid) scratch_size(W, Nz, S)
    solve_column_locally!(i, j, grid, ϕ, columns, as_scratch(memory, Val(S)), lane, Val(Nz), Val(B))
end

# Every workgroup solves one of the systems
@kernel function solve_batch_of_columns_locally!(ϕ, systems, grid, ::Val{W}, ::Val{Nz}, ::Val{S}, ::Val{B}) where {W, Nz, S, B}
    i, j, n = @index(Global, NTuple)
    lane = @index(Local, Linear)
    memory = @localmem eltype(grid) scratch_size(W, Nz, S)
    solve_nth_column!(n, i, j, grid, ϕ, tuple_of_systems(systems), as_scratch(memory, Val(S)), lane, Val(Nz), Val(B))
end

# A kernel with compile hints from the caller of `solve_columns_locally!`
struct HintedKernel{K, H}
    kernel! :: K
    hints :: H
end

@inline (hinted::HintedKernel)(dev, sizes...) = hinted.kernel!(dev, sizes...)
@inline Utils.kernel_backend(arch, grid, hinted::HintedKernel) = Utils.with_kernel_hints(device(arch); hinted.hints...)

"""
    solve_columns_locally!(ϕ::Tuple, systems, grid; hints = (;))

Solve the vertical `systems` for `ϕ` with their scratch in local memory, all with one launch, and return whether this was possible.
`ϕ[n]` is an array, or a tuple of arrays that have the matrix of system `n` in common. The systems are solved at the same time and
in any order, so none may read what another one solves for, also not in the coefficients of its boundary conditions. `hints` are keywords of `Utils.with_kernel_hints`.
To have the bits of a sweep in global memory, divide like its kernel.
"""
function solve_columns_locally!(ϕ::Tuple, systems, grid; hints = (;))
    all(ϕ -> has_eltype(ϕ, eltype(grid)), ϕ) && size(grid, 3) > 1 && all(computes_rows_ahead, tuple_of_systems(systems)) || return false
    arch = architecture(grid)
    slots = 1 + maximum(ϕ -> ϕ isa Tuple ? length(ϕ) : 1, ϕ)
    width = column_scratch_width(arch, grid, slots)
    isnothing(width) && return false

    scratch = fastest_scratch(ϕ, systems, grid, width, slots; hints)
    if fits_in_one_group(ϕ, systems, grid, width, scratch; hints)
        launch_systems_together!(ϕ, systems, grid, Val(width), Val(scratch), Val(levels_per_block_together(arch)); hints)
    else
        launch_columns_locally!(ϕ, systems, grid, Val(width), Val(scratch), Val(levels_per_block(arch)); hints)
    end
    return true
end

"""
    solves_systems_together(arch)

Whether a work item on `arch` may solve several systems of its column, see [`fits_in_one_group`](@ref). Only where that has been timed.
"""
solves_systems_together(arch) = false

# How many levels a sweep over several systems loads at a time. Its loop has the code of all systems, and has to fit into the instruction cache.
levels_per_block_together(arch) = 3

"""
    fits_in_one_group(ϕ, systems, grid, width, scratch; hints = (;))

Whether as many systems as before run beside each other on a processor if every workgroup solves all of them, with the registers that the
finished kernel needs. Then a work item loads the arrays that the systems have in common once, and nothing is lost.
"""
fits_in_one_group(ϕ, systems, grid, width, scratch; hints = (;)) = false      # all partial solutions in local memory: only a few groups fit

function fits_in_one_group(ϕ::Tuple{AbstractArray, AbstractArray, Vararg{AbstractArray}}, systems, grid, width, (_, K, _)::Tuple; hints = (;))
    arch = child_architecture(architecture(grid))
    solves_systems_together(arch) || return false
    bytes = width * (size(grid, 3) + K) * sizeof(eltype(grid))      # of one system
    length(ϕ) * bytes ≤ local_scratch_size(arch) || return false
    registers = launch_systems_together!(ϕ, systems, grid, Val(width), Val((1, K, levels_per_block_down(arch))), Val(levels_per_block_together(arch));
                                         hints, launching = Utils.registers_of_launch)
    return !isnothing(registers) && as_many_systems_together(arch, width, bytes, length(ϕ), registers)
end

# `bytes`: local memory of a group that solves one system. `registers`: those of a work item that solves all of them
function as_many_systems_together(arch, width, bytes, systems, registers)
    apart, together = groups_beside_each_other(arch, width, bytes), groups_beside_each_other(arch, width, systems * bytes, registers)
    return !isnothing(apart) && systems * together ≥ apart
end

function launch_systems_together!(ϕ::Tuple, systems, grid, ::Val{W}, scratch::Val, B::Val; hints = (;), launching = launch!) where W
    return launching(architecture(grid), grid, :xy, HintedKernel(solve_systems_together_locally!, hints),
                     ϕ, systems, grid, Val(W), Val(size(grid, 3)), scratch, B; workgroup = Val((W, 1)))
end

"""
    splits_scratch(arch)

Whether column sweeps on `arch` may keep a part of their scratch in global memory, see [`levels_in_local_memory`](@ref). Only where
that has been timed.
"""
splits_scratch(arch) = false

# `slots`, or a split scratch if more groups run beside each other then. The finished kernel's registers have a say in that, too, so ask for
# them. With more of them, fewer groups fit, and more levels can stay.
function fastest_scratch(ϕ, systems, grid, width, slots; hints = (;))
    arch = child_architecture(architecture(grid))
    splits_scratch(arch) || return slots
    registers = 0
    while true
        K = levels_in_local_memory(arch, grid, width, slots - 1, registers)
        isnothing(K) && return slots
        scratch = (slots - 1, K, levels_per_block_down(arch))
        needed = launch_columns_locally!(ϕ, systems, grid, Val(width), Val(scratch), Val(levels_per_block(arch)); hints, launching = Utils.registers_of_launch)
        isnothing(needed) && return slots
        K == levels_in_local_memory(arch, grid, width, slots - 1, max(needed, registers)) && return scratch
        registers = max(needed, registers)
    end
end

# In groups of `W` columns with the scratch `S`, see `scratch_size`, which solve the rows of `B` levels at a time
function launch_columns_locally!(ϕ::Tuple, systems, grid, ::Val{W}, ::Val{S}, ::Val{B}; hints = (;), launching = launch!) where {W, S, B}
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    sizes = (Val(W), Val(Nz), Val(S), Val(B))
    return if length(ϕ) == 1
        launching(arch, grid, :xy, HintedKernel(solve_tridiagonal_columns_locally!, hints),
                  first(ϕ), first(tuple_of_systems(systems)), grid, sizes...; workgroup = Val((W, 1)))
    else
        launching(arch, grid, (Nx, Ny, length(ϕ)), HintedKernel(solve_batch_of_columns_locally!, hints),
                  ϕ, systems, grid, sizes...; workgroup = Val((W, 1, 1)))
    end
end

has_eltype(ϕ, FT) = eltype(ϕ) === FT
has_eltype(ϕ::Tuple, FT) = all(ϕ -> has_eltype(ϕ, FT), ϕ)
