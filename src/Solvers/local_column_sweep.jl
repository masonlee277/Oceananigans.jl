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

# The most levels that a sweep loads at a time. `alone`: it solves for one array and marks nothing. On a Tesla T4, 4 are faster than 2 or 8.
most_levels_per_block(arch, alone) = 4

# How many loads a group of lanes can have on their way at the same time, `nothing` where nobody has measured it
most_open_loads(arch) = nothing

"""
    levels_per_block(arch, systems, grid; alone = false)

How many levels a sweep of `systems` loads at a time: as many as `arch` can have on their way together, at most `most_levels_per_block`.
With more than that a sweep stands still until the first loads are back, and then waits for the last ones: two waits in place of one.
"""
function levels_per_block(arch, systems, grid; alone = false)
    most = most_levels_per_block(child_architecture(arch), alone)
    limit = most_open_loads(child_architecture(arch))
    isnothing(limit) && return most
    loads = map(columns -> loads_per_level(arch, columns, grid), tuple_of_systems(systems))
    any(isnothing, loads) && return most
    return clamp(limit ÷ max(1, maximum(loads)), 1, most)
end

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

With `one_more`, there is one group more than that, if this is a quarter more again and 55 % of the numbers still stay. With 100 levels on an
H100 that changes five and six arrays only: 5 groups in place of 4, and 4 in place of 3.
"""
function levels_in_local_memory(arch, grid, width, fields, registers = 0; one_more = tries_one_more_group(arch))
    FT, Nz, D = eltype(grid), size(grid, 3), levels_per_block_down(arch)
    groups(numbers) = groups_beside_each_other(arch, width, width * numbers * sizeof(FT), registers)
    all_numbers = Nz * (1 + fields)
    groups_with_all = groups(all_numbers)
    isnothing(groups_with_all) && return nothing
    most = groups(cld(2all_numbers, 3))
    4most ≥ 5groups_with_all || return nothing
    # whole blocks go away, so the sweep needs no other loop for what is left of one
    function most_levels(wanted)
        for K = (Nz - 1 - D):-D:1
            numbers = Nz + fields * K
            20numbers < 11all_numbers && break
            groups(numbers) ≥ wanted && return K
        end
        return nothing
    end
    K = one_more && 4(most + 1) ≥ 5most ? most_levels(most + 1) : nothing
    return isnothing(K) ? most_levels(most) : K
end

# FOR TIMING: whether `levels_in_local_memory` tries that (`F140f` switches it on)
tries_one_more_group(arch) = false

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
can be solved with [`solve_columns_locally!`](@ref) if they extend [`first_row`](@ref), [`load_rows`](@ref), [`compute_rows`](@ref) and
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
    next_rows(i, j, k, grid, columns, state, Val(N), at_top)

Return `(cᵏ⁻¹, bᵏ, aᵏ⁻¹, fᵏ)` for each of the rows `k` to `k + N - 1`, and what the next ones need from them. `at_top` is `Val(true)`
if the last one is the top row.
"""
@inline function next_rows(i, j, k, grid, columns, state, ::Val{N}, at_top) where N
    loaded_grid, loaded = load_rows(i, j, k, grid, columns, Val(N))
    return compute_rows(i, j, k, loaded_grid, loaded, state, Val(N), at_top)
end

"""
    load_rows(i, j, k, grid, columns, Val(N))

Return `grid` and `columns` with everything loaded that [`compute_rows`](@ref) reads for the rows `k` to `k + N - 1`. Who solves several
systems together loads the rows of all of them before computing any: a division can branch, and no compiler moves a load across a branch.
"""
@inline function load_rows(i, j, k, grid, columns::TridiagonalColumns, ::Val{N}) where N
    a, c = map(x -> adapt(LoadLevels{N}(i, j, k - 1), x), (columns.a, columns.c))
    b, f = map(x -> adapt(LoadLevels{N}(i, j, k), x), (columns.b, columns.f))
    args = load_arguments(i, j, k - 1, columns.a, columns.args, Val(N + 2))
    return load_spacings(i, j, k - 1, grid, Val(N + 2)), TridiagonalColumns(a, b, c, f, columns.p, args)
end

"""
    compute_rows(i, j, k, grid, columns, state, Val(N), at_top)

The same as [`next_rows`](@ref), from what [`load_rows`](@ref) has returned.
"""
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
##### How many numbers do the rows load?
#####

# In the place of an array, it notes which of its numbers are read, and has the same `value` everywhere. So the rows of a system can be
# computed where its arrays can't be read.
struct NotedArray{T, D, X} <: AbstractArray{T, D}
    array :: UInt
    value :: T
    axes :: X
    reads :: Set{Tuple{UInt, Vararg{Int}}}
end

Base.axes(noted::NotedArray) = noted.axes
Base.size(noted::NotedArray) = map(length, noted.axes)
Base.getindex(noted::NotedArray{T, D}, index::Vararg{Integer, D}) where {T, D} = (push!(noted.reads, (noted.array, map(Int, index)...)); noted.value)

struct NotesReads{V}
    value :: V
    reads :: Set{Tuple{UInt, Vararg{Int}}}
end

Adapt.adapt(to::NotesReads, field::AbstractField) = Adapt.adapt_structure(to, field)
Adapt.adapt(to::NotesReads, sum::SumOfArrays{N}) where N = SumOfArrays{N}(map(array -> adapt(to, array), sum.arrays)...)

# (ranges and other arrays without memory are read as they are)
Adapt.adapt(to::NotesReads, array::AbstractArray{T, D}) where {T, D} =
    isbits(array) && !Utils.holds_pointer(typeof(array)) ? array : NotedArray{T, D, typeof(axes(array))}(objectid(array), to.value(T), axes(array), to.reads)

# It is asked for the levels that are used, and not for all that would be loaded: the compiler leaves out the others
@inline Adapt.adapt(::LoadLevels{N}, noted::NotedArray{<:Any, 3}) where N = noted
@inline load_spacings(::LoadLevels{N}, noted::NotedArray{<:Any, 1}) where N = noted

"""
    loads_per_level(arch, columns, grid)

How many numbers a sweep of the systems `columns` loads for one level more, or `nothing` if that can't be found out. The rows are computed
on the host for it, with arrays that only note what is read. Rows that read more or less for other values have no such number, so they are
computed with ones, zeros, negative, tiny and huge numbers and with NaN. (If that misses a case, the sweep is slower and has the same bits.)
"""
function loads_per_level(arch, columns, grid)
    size(grid, 3) > 3 || return nothing
    on_device = Architectures.convert_to_device(child_architecture(arch), (columns, grid))
    loads = map(value -> loads_with(value, on_device), (one, zero, T -> -one(T), floatmin, floatmax, T -> T(NaN)))
    return allequal(loads) ? first(loads) : nothing
end

function loads_with(value, on_device)
    reads = Set{Tuple{UInt, Vararg{Int}}}()
    try
        columns, grid = adapt(NotesReads(value, reads), on_device)
        # (nobody may read memory of a GPU here)
        return Utils.holds_pointer(typeof((columns, grid))) ? nothing : reads_of_one_row(reads, columns, grid)
    catch # there is no such number, or the rows can't be computed with it
        return nothing
    end
end

function reads_of_one_row(reads, columns, grid)
    _, state = first_row(1, 1, grid, columns)
    empty!(reads)
    next_rows(1, 1, 2, grid, columns, state, Val(1), Val(false))
    one_level = length(reads)
    empty!(reads)
    next_rows(1, 1, 2, grid, columns, state, Val(2), Val(false))
    return length(reads) - one_level
end

#####
##### The sweep
#####

# What a sweep asks at every level: is a factor zero, whose product with an infinite number would be NaN, and is the pivot large enough to divide by it?
struct AsksAtEveryLevel end

"""
    AsksOnceAColumn()

A sweep that leaves these questions out, and says at the end whether a column was doubtful: whether an entry beside the diagonal was zero, or a pivot
was tiny, or one of them NaN. The solution of any other column has the bits of a sweep that [asks at every level](@ref solve_columns_locally!).
A doubtful one has to be solved again.
"""
struct AsksOnceAColumn end

# (a sum would be fused with the bare product, and the masked one is rounded by itself)
@inline multiply(::AsksAtEveryLevel, x, y) = masked_multiply(x, y)
@inline multiply(::AsksOnceAColumn, x, y) = as_from_memory(x * y)

# As in the sweep in global memory, the right-hand side is kept where the system isn't diagonally dominant
@inline is_dominant(β, FT) = abs(β) > 10 * eps(FT)
@inline quotient(::AsksAtEveryLevel, f, f★, β, FT) = ifelse(is_dominant(β, FT), f★ / β, f)
@inline quotient(::AsksOnceAColumn, f, f★, β, FT) = f★ / β

@inline is_doubtful(t, a, β) = !((abs(t) > 0) & (abs(a) > 0) & is_dominant(β, typeof(t)))

@inline divide(f::Number, β) = f / β
@inline divide(f::Tuple, β) = map(f -> divide(f, β), f)

@inline eliminate(asks, f::Number, a, ϕ⁻, β) = quotient(asks, f, f - multiply(asks, a, ϕ⁻), β, typeof(ϕ⁻))
@inline eliminate(asks, f::Tuple, a, ϕ⁻::Tuple, β) = map((f, ϕ⁻) -> eliminate(asks, f, a, ϕ⁻, β), f, ϕ⁻)

@inline substitute(asks, ϕ★::Number, t, ϕ⁺) = ϕ★ - multiply(asks, t, ϕ⁺)
@inline substitute(asks, ϕ★::Tuple, t, ϕ⁺::Tuple) = map((ϕ★, ϕ⁺) -> substitute(asks, ϕ★, t, ϕ⁺), ϕ★, ϕ⁺)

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
    ϕ⁻ = store_level!(i, j, k, ϕ★, eliminate(AsksAtEveryLevel(), fᵏ, aᵏ⁻¹, ϕ⁻, β))
    return eliminate_levels!(i, j, k + 1, t, ϕ★, Base.tail(rows), β, ϕ⁻)
end

# The same without questions, and whether there is a doubt
@inline eliminate_levels!(::AsksOnceAColumn, i, j, k, t, ϕ★, ::Tuple{}, β, ϕ⁻, doubt) = β, ϕ⁻, doubt

@inline function eliminate_levels!(asks::AsksOnceAColumn, i, j, k, t, ϕ★, rows::Tuple, β, ϕ⁻, doubt)
    cᵏ⁻¹, bᵏ, aᵏ⁻¹, fᵏ = first(rows)
    tᵏ = store_level!(i, j, k, t, cᵏ⁻¹ / β)
    β = bᵏ - multiply(asks, aᵏ⁻¹, tᵏ)
    ϕ⁻ = store_level!(i, j, k, ϕ★, eliminate(asks, fᵏ, aᵏ⁻¹, ϕ⁻, β))
    return eliminate_levels!(asks, i, j, k + 1, t, ϕ★, Base.tail(rows), β, ϕ⁻, doubt | is_doubtful(tᵏ, aᵏ⁻¹, β))
end

# Is an entry beside the diagonal zero? Only asked for if somebody wants to know
@inline has_zero_entry(::Nothing, rows) = false
@inline has_zero_entry(::Val{:zero_entries}, ::Tuple{}) = false

@inline function has_zero_entry(looks_for::Val{:zero_entries}, rows::Tuple)
    cᵏ⁻¹, _, aᵏ⁻¹, _ = first(rows)
    return iszero(cᵏ⁻¹) | iszero(aᵏ⁻¹) | has_zero_entry(looks_for, Base.tail(rows))
end

# Solve the systems `columns` of column `(i, j)` for `ϕ`, an array or a tuple of arrays, with the rows of `B` levels at a time.
# Return whether one of them has what is looked for
@inline function solve_column_locally!(i, j, grid, ϕ, columns, scratch, lane, ::Val{Nz}, ::Val{B}, looks_for = nothing) where {Nz, B}
    t, ϕ★ = scratch_columns(scratch, lane, ϕ, Nz)
    found = false

    (β, f¹), state = first_row(i, j, grid, columns)
    ϕ⁻ = store_level!(i, j, 1, ϕ★, divide(f¹, β))

    # The constant `Nz` only says how many rows are at the top. With constant levels the compiler would simplify the rows, fuse other products with
    # sums than in the sweep in global memory, and unroll the way down.
    N = size(grid, 3)
    top_levels = mod1(Nz - 1, B)
    for k = 2:B:(N - top_levels)
        rows, state = next_rows(i, j, k, grid, columns, state, Val(B), Val(false))
        β, ϕ⁻ = eliminate_levels!(i, j, k, t, ϕ★, rows, β, ϕ⁻)
        found |= has_zero_entry(looks_for, rows)
    end
    k = N - top_levels + 1
    rows, _ = next_rows(i, j, k, grid, columns, state, Val(top_levels), Val(true))
    _, ϕ⁺ = eliminate_levels!(i, j, k, t, ϕ★, rows, β, ϕ⁻)
    found |= has_zero_entry(looks_for, rows)
    store_level!(i, j, N, ϕ, ϕ⁺)
    sweep_down!(AsksAtEveryLevel(), i, j, N, ϕ, t, ϕ★, ϕ⁺, scratch, lane, Val(Nz))
    return found
end

# Levels 1 to `K` of the partial solutions are in local memory, and those above in the arrays of the solution, where the last one always is
@inline levels_below(::AbstractArray, ::Val{Nz}) where Nz = Nz - 1
@inline levels_below(::SplitScratch{K}, ::Val) where K = K
@inline partial_solutions_below(memory::AbstractArray, lane, ϕ, Nz) = last(scratch_columns(memory, lane, ϕ, Nz))
@inline partial_solutions_below(scratch::SplitScratch, lane, ϕ, Nz) = lower_levels(scratch, lane, ϕ, Nz)

# Levels `k₁` to `k₂`, first `R` of them and then `B` at a time
@inline function eliminate_upward!(asks, i, j, k₁, k₂, grid, columns, t, ϕ★, state, β, ϕ⁻, doubt, ::Val{R}, ::Val{B}) where {R, B}
    if R > 0
        rows, state = next_rows(i, j, k₁, grid, columns, state, Val(R), Val(false))
        β, ϕ⁻, doubt = eliminate_levels!(asks, i, j, k₁, t, ϕ★, rows, β, ϕ⁻, doubt)
    end
    for k = (k₁ + R):B:k₂
        rows, state = next_rows(i, j, k, grid, columns, state, Val(B), Val(false))
        β, ϕ⁻, doubt = eliminate_levels!(asks, i, j, k, t, ϕ★, rows, β, ϕ⁻, doubt)
    end
    return β, ϕ⁻, state, doubt
end

"""
    solve_column_locally!(asks::AsksOnceAColumn, i, j, grid, ϕ, columns, scratch, lane, Val(Nz), Val(B))

Solve the systems `columns` of column `(i, j)`, and return whether the column is doubtful, see [`AsksOnceAColumn`](@ref). Where a partial solution
is stored isn't asked at every level either: one loop goes up through the levels in local memory and another one through those above.
"""
@inline function solve_column_locally!(asks::AsksOnceAColumn, i, j, grid, ϕ, columns, scratch, lane, ::Val{Nz}, ::Val{B}) where {Nz, B}
    t, ϕ★ = scratch_columns(scratch, lane, ϕ, Nz)
    below = partial_solutions_below(scratch, lane, ϕ, Nz)
    N = size(grid, 3)
    K = levels_below(scratch, Val(Nz))
    k⁺ = N - (Nz - K) # `K`, which the compiler mustn't know (see above)

    (β, f¹), state = first_row(i, j, grid, columns)
    ϕ⁻ = store_level!(i, j, 1, below, divide(f¹, β))
    doubt = false

    β, ϕ⁻, state, doubt = eliminate_upward!(asks, i, j, 2, k⁺, grid, columns, t, below, state, β, ϕ⁻, doubt, Val(mod(K - 1, B)), Val(B))
    if K < Nz - 1
        β, ϕ⁻, state, doubt = eliminate_upward!(asks, i, j, k⁺ + 1, N - 1, grid, columns, t, ϕ, state, β, ϕ⁻, doubt, Val(mod(Nz - 1 - K, B)), Val(B))
    end
    rows, _ = next_rows(i, j, N, grid, columns, state, Val(1), Val(true))
    _, ϕ⁺, doubt = eliminate_levels!(asks, i, j, N, t, ϕ, rows, β, ϕ⁻, doubt)
    sweep_down!(asks, i, j, N, ϕ, t, ϕ★, ϕ⁺, scratch, lane, Val(Nz))
    return doubt
end

@inline function sweep_down!(asks, i, j, N, ϕ, t, ϕ★, ϕ⁺, scratch, lane, Nz)
    for k = (N - 1):-1:1
        ϕ⁺ = store_level!(i, j, k, ϕ, substitute(asks, read_level(i, j, k, ϕ★), read_level(i, j, k + 1, t), ϕ⁺))
    end
    return nothing
end

# The partial solutions of levels `k` to `k - D + 1` from the arrays of the solution
@inline load_downwards(i, j, k, ϕ, ::Val{D}) where D = ntuple(m -> (Base.@_inline_meta; read_level(i, j, k - m + 1, ϕ)), Val(D))

@inline substitute_levels!(asks, i, j, k, ϕ, t, ::Tuple{}, ϕ⁺) = ϕ⁺

@inline function substitute_levels!(asks, i, j, k, ϕ, t, ϕ★::Tuple, ϕ⁺)
    ϕ⁺ = store_level!(i, j, k, ϕ, substitute(asks, first(ϕ★), read_level(i, j, k + 1, t), ϕ⁺))
    return substitute_levels!(asks, i, j, k - 1, ϕ, t, Base.tail(ϕ★), ϕ⁺)
end

@inline function sweep_down!(asks, i, j, N, ϕ, t, ϕ★, ϕ⁺, scratch::SplitScratch{K, D}, lane, ::Val{Nz}) where {K, D, Nz}
    k = N - 1
    next_levels = load_downwards(i, j, k, ϕ, Val(D))
    for _ in 1:((Nz - 1 - K) ÷ D)
        levels = next_levels
        next_levels = load_downwards(i, j, max(k - D, K + D), ϕ, Val(D)) # in the last round nobody needs them: the same ones once more
        ϕ⁺ = substitute_levels!(asks, i, j, k, ϕ, t, levels, ϕ⁺)
        k -= D
    end
    lower = lower_levels(scratch, lane, ϕ, Nz)
    for k = K:-1:1
        ϕ⁺ = store_level!(i, j, k, ϕ, substitute(asks, read_level(i, j, k, lower), read_level(i, j, k + 1, t), ϕ⁺))
    end
    return nothing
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

# The same for the groups of columns that have a mark, see `mark_columns!`. The others end at once
@kernel function solve_marked_columns_locally!(ϕ, systems, marks, grid, ::Val{W}, ::Val{Nz}, ::Val{S}, ::Val{B}) where {W, Nz, S, B}
    i, j, n = @index(Global, NTuple)
    lane = @index(Local, Linear)
    memory = @localmem eltype(grid) scratch_size(W, Nz, S)
    if @inbounds !iszero(marks[(i - 1) ÷ W + 1, j, n])
        solve_nth_column!(n, i, j, grid, ϕ, tuple_of_systems(systems), as_scratch(memory, Val(S)), lane, Val(Nz), Val(B))
    end
end

# Solve one system for several arrays, and mark the columns whose matrix has a zero beside the diagonal, for each of the arrays
@kernel function solve_columns_and_mark_zeros_locally!(ϕ, columns, marks, grid, ::Val{W}, ::Val{Nz}, ::Val{S}, ::Val{B}) where {W, Nz, S, B}
    i, j = @index(Global, NTuple)
    lane = @index(Local, Linear)
    memory = @localmem eltype(grid) scratch_size(W, Nz, S)
    if solve_column_locally!(i, j, grid, ϕ, columns, as_scratch(memory, Val(S)), lane, Val(Nz), Val(B), Val(:zero_entries))
        for n = 1:length(ϕ)
            @inbounds marks[(i - 1) ÷ W + 1, j, n] = 1
        end
    end
end

# The same with a sweep that asks once a column, and marks for all doubtful ones
@kernel function solve_columns_and_mark_doubts_locally!(ϕ, columns, marks, grid, ::Val{W}, ::Val{Nz}, ::Val{S}, ::Val{B}) where {W, Nz, S, B}
    i, j = @index(Global, NTuple)
    lane = @index(Local, Linear)
    memory = @localmem eltype(grid) scratch_size(W, Nz, S)
    if solve_column_locally!(AsksOnceAColumn(), i, j, grid, ϕ, columns, as_scratch(memory, Val(S)), lane, Val(Nz), Val(B))
        for n = 1:length(ϕ)
            @inbounds marks[(i - 1) ÷ W + 1, j, n] = 1
        end
    end
end

@kernel function _mark_columns!(marks, grid, question, args, ::Val{W}, ::Val{N}) where {W, N}
    i, j = @index(Global, NTuple)
    lane = @index(Local, Linear)
    answers = @localmem Bool (W, N)

    answer = ntuple(Returns(false), Val(N))
    for k = 1:(size(grid, 3) + 1)
        answer = map(|, answer, question(i, j, k, grid, args...))
    end
    for n = 1:N
        @inbounds answers[lane, n] = answer[n]
    end

    @synchronize

    if lane == 1
        columns = min(W, size(grid, 1) - i + 1)
        for n = 1:N
            marked = false
            for column = 1:columns
                marked |= @inbounds answers[column, n]
            end
            @inbounds marks[(i - 1) ÷ W + 1, j, n] = marked
        end
    end
end

"""
    mark_columns!(marks, grid, ::Val{N}, question, args...; width)

Set `marks[g, j, n]` for each of `N` systems to one if `question(i, j, k, grid, args...)[n]` is true at any face `k` of any column that
the workgroup `g` of [`solve_columns_locally!`](@ref) solves in row `j`, and to zero otherwise.
"""
function mark_columns!(marks, grid, ::Val{N}, question, args...; width = column_scratch_width(architecture(grid), grid, 2)) where N
    launch!(architecture(grid), grid, :xy, _mark_columns!, marks, grid, question, args, Val(width), Val(N); workgroup = Val((width, 1)))
    return nothing
end

# A kernel with compile hints from the caller of `solve_columns_locally!`
struct HintedKernel{K, H}
    kernel! :: K
    hints :: H
end

@inline (hinted::HintedKernel)(dev, sizes...) = hinted.kernel!(dev, sizes...)
@inline Utils.kernel_backend(arch, grid, hinted::HintedKernel) = Utils.with_kernel_hints(device(arch); hinted.hints...)

"""
    solve_columns_locally!(ϕ::Tuple, systems, grid; hints = (;), marks = nothing, marks_of_zeros = nothing, marks_of_doubts = nothing)

Solve the vertical `systems` for `ϕ` with their scratch in local memory, all with one launch, and return whether this was possible.
`ϕ[n]` is an array, or a tuple of arrays that have the matrix of system `n` in common. The systems are solved at the same time and
in any order, so none may read what another one solves for, also not in the coefficients of its boundary conditions. `hints` are keywords of `Utils.with_kernel_hints`.
To have the bits of a sweep in global memory, divide like its kernel. With `marks` from [`mark_columns!`](@ref), columns without a mark
keep what they have. With `marks_of_zeros`, one system for a tuple of arrays marks the columns whose matrix has a zero beside the
diagonal, for each of these arrays: the sign of that zero can decide the sign of a zero in the solution. With `marks_of_doubts` in its place, the
sweep [asks once a column](@ref AsksOnceAColumn), and marks all doubtful columns, among them those with such a zero. Whoever solves them again needs
right-hand sides that aren't the solutions.
"""
function solve_columns_locally!(ϕ::Tuple, systems, grid; hints = (;), marks = nothing, marks_of_zeros = nothing, marks_of_doubts = nothing)
    all(ϕ -> has_eltype(ϕ, eltype(grid)), ϕ) && size(grid, 3) > 1 && all(computes_rows_ahead, tuple_of_systems(systems)) || return false
    arch = architecture(grid)
    slots = 1 + maximum(ϕ -> ϕ isa Tuple ? length(ϕ) : 1, ϕ)
    width = column_scratch_width(arch, grid, slots)
    isnothing(width) && return false

    all_marks = (; marks, marks_of_zeros, marks_of_doubts)
    alone = sum(ϕ -> ϕ isa Tuple ? length(ϕ) : 1, ϕ) == 1 && all(isnothing, all_marks)
    rows = Val(levels_per_block(arch, systems, grid; alone))
    scratch = fastest_scratch(ϕ, systems, grid, width, slots, rows; hints, all_marks...)
    launch_columns_locally!(ϕ, systems, grid, Val(width), Val(scratch), rows; hints, all_marks...)
    return true
end

"""
    splits_scratch(arch)

Whether column sweeps on `arch` may keep a part of their scratch in global memory, see [`levels_in_local_memory`](@ref). Only where
that has been timed.
"""
splits_scratch(arch) = false

# `slots`, or a split scratch if more groups run beside each other then. The finished kernel's registers have a say in that, too, so ask for
# them. With more of them, fewer groups fit, and more levels can stay.
function fastest_scratch(ϕ, systems, grid, width, slots, rows; options...)
    arch = child_architecture(architecture(grid))
    splits_scratch(arch) || return slots
    registers = 0
    while true
        K = levels_in_local_memory(arch, grid, width, slots - 1, registers)
        isnothing(K) && return slots
        scratch = (slots - 1, K, levels_per_block_down(arch))
        needed = launch_columns_locally!(ϕ, systems, grid, Val(width), Val(scratch), rows; options..., launching = Utils.registers_of_launch)
        isnothing(needed) && return slots
        K == levels_in_local_memory(arch, grid, width, slots - 1, max(needed, registers)) && return scratch
        registers = max(needed, registers)
    end
end

# In groups of `W` columns with the scratch `S`, see `scratch_size`, which solve the rows of `B` levels at a time
function launch_columns_locally!(ϕ::Tuple, systems, grid, ::Val{W}, ::Val{S}, ::Val{B};
                                 hints = (;), marks = nothing, marks_of_zeros = nothing, marks_of_doubts = nothing, launching = launch!) where {W, S, B}
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    sizes = (Val(W), Val(Nz), Val(S), Val(B))
    return if !isnothing(marks)
        launching(arch, grid, (Nx, Ny, length(ϕ)), HintedKernel(solve_marked_columns_locally!, hints),
                  ϕ, systems, marks, grid, sizes...; workgroup = Val((W, 1, 1)))
    elseif !isnothing(marks_of_zeros)
        launching(arch, grid, :xy, HintedKernel(solve_columns_and_mark_zeros_locally!, hints),
                  only(ϕ), only(tuple_of_systems(systems)), marks_of_zeros, grid, sizes...; workgroup = Val((W, 1)))
    elseif !isnothing(marks_of_doubts)
        launching(arch, grid, :xy, HintedKernel(solve_columns_and_mark_doubts_locally!, hints),
                  only(ϕ), only(tuple_of_systems(systems)), marks_of_doubts, grid, sizes...; workgroup = Val((W, 1)))
    elseif length(ϕ) == 1
        launching(arch, grid, :xy, HintedKernel(solve_tridiagonal_columns_locally!, hints),
                  first(ϕ), first(tuple_of_systems(systems)), grid, sizes...; workgroup = Val((W, 1)))
    else
        launching(arch, grid, (Nx, Ny, length(ϕ)), HintedKernel(solve_batch_of_columns_locally!, hints),
                  ϕ, systems, grid, sizes...; workgroup = Val((W, 1, 1)))
    end
end

has_eltype(ϕ, FT) = eltype(ϕ) === FT
has_eltype(ϕ::Tuple, FT) = all(ϕ -> has_eltype(ϕ, FT), ϕ)
