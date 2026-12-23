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
can be solved with [`solve_columns_locally!`](@ref) if they extend [`first_row`](@ref), [`load_rows`](@ref), [`next_rows`](@ref) and
[`computes_rows_ahead`](@ref). With [`state_below`](@ref), several warps can share out the levels of a column.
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

Return `grid` and `columns` with all that the rows `k` to `k + N - 1` read held in registers, for [`next_rows`](@ref) and [`state_below`](@ref).
"""
@inline function load_rows(i, j, k, grid, columns::TridiagonalColumns, ::Val{N}) where N
    a, c = map(x -> adapt(LoadLevels{N}(i, j, k - 1), x), (columns.a, columns.c))
    b, f = map(x -> adapt(LoadLevels{N}(i, j, k), x), (columns.b, columns.f))
    args = load_arguments(i, j, k - 1, columns.a, columns.args, Val(N + 2))
    return load_spacings(i, j, k - 1, grid, Val(N + 2)), TridiagonalColumns(a, b, c, f, columns.p, args)
end

"""
    next_rows(i, j, k, grid, columns, state, Val(N), at_top)

Return `(cᵏ⁻¹, bᵏ, aᵏ⁻¹, fᵏ)` for each of the rows `k` to `k + N - 1`, and what the next ones need from them. `at_top` is `Val(true)`
if the last one is the top row. `grid` and `columns` come from [`load_rows`](@ref).
"""
@inline function next_rows(i, j, k, grid, columns::TridiagonalColumns, state, ::Val{N}, at_top) where N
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

"""
    has_state_below(columns)

Whether [`state_below`](@ref) knows what the rows of `columns` need from the rows below them.
"""
has_state_below(columns) = false
has_state_below(::TridiagonalColumns) = true

"""
    state_below(i, j, k, grid, columns)

Return the state that [`next_rows`](@ref) takes for row `k`, which it returned for row `k - 1`, computed from the levels around that row.
So a warp can begin at any row.
"""
@inline state_below(i, j, k, grid, columns::TridiagonalColumns) = nothing

# The arguments of coefficients like `a`, with the levels `k₀` to `k₀ + N - 1` of what they read loaded
@inline load_arguments(i, j, k₀, a, args, N) = args

#####
##### The sweep
#####

@inline divide(f::Number, β) = f / β
@inline divide(f::Tuple, β) = map(f -> divide(f, β), f)

# As in the sweep in global memory, the right-hand side is kept where the system isn't diagonally dominant
@inline eliminate(f::Number, a, ϕ⁻, β, divide::D = /) where D = ifelse(abs(β) > 10 * eps(typeof(ϕ⁻)), divide(f - masked_multiply(a, ϕ⁻), β), f)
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
@inline function solve_column_locally!(i, j, grid, ϕ, columns, memory, lane, ::Val{Nz}, ::Val{B}) where {Nz, B}
    t = ColumnScratch(memory, lane, 1)
    ϕ★ = ϕ isa Tuple ? ntuple(n -> ColumnScratch(memory, lane, n + 1), Val(length(ϕ))) : ColumnScratch(memory, lane, 2)

    (β, f¹), state = first_row(i, j, grid, columns)
    ϕ⁻ = store_level!(i, j, 1, ϕ★, divide(f¹, β))

    # The constant `Nz` only says how many rows are at the top. With constant levels the compiler would simplify the rows, fuse other products with
    # sums than in the sweep in global memory, and unroll the way down.
    N = size(grid, 3)
    top_levels = mod1(Nz - 1, B)
    for k = 2:B:(N - top_levels)
        rows, state = next_rows(i, j, k, load_rows(i, j, k, grid, columns, Val(B))..., state, Val(B), Val(false))
        β, ϕ⁻ = eliminate_levels!(i, j, k, t, ϕ★, rows, β, ϕ⁻)
    end
    k = N - top_levels + 1
    rows, _ = next_rows(i, j, k, load_rows(i, j, k, grid, columns, Val(top_levels))..., state, Val(top_levels), Val(true))
    _, ϕ⁺ = eliminate_levels!(i, j, k, t, ϕ★, rows, β, ϕ⁻)
    store_level!(i, j, N, ϕ, ϕ⁺)

    for k = (N - 1):-1:1
        ϕ⁺ = store_level!(i, j, k, ϕ, substitute(read_level(i, j, k, ϕ★), read_level(i, j, k + 1, t), ϕ⁺))
    end
    return nothing
end

"""
    tuple_of_systems(systems)

Return `systems` as a tuple. Systems that have arguments in common can be of another type, which passes them to the kernel only once.
"""
@inline tuple_of_systems(systems::Tuple) = systems

@inline solve_nth_column!(n, i, j, grid, ϕ::Tuple{Any}, systems::Tuple{Any}, memory, lane, sizes...) =
    solve_column_locally!(i, j, grid, first(ϕ), first(systems), memory, lane, sizes...)

@inline function solve_nth_column!(n, i, j, grid, ϕ::Tuple, systems::Tuple, memory, lane, sizes...)
    if n == 1
        solve_column_locally!(i, j, grid, first(ϕ), first(systems), memory, lane, sizes...)
    else
        solve_nth_column!(n - 1, i, j, grid, Base.tail(ϕ), Base.tail(systems), memory, lane, sizes...)
    end
    return nothing
end

@kernel function solve_tridiagonal_columns_locally!(ϕ, columns, grid, ::Val{W}, ::Val{Nz}, ::Val{S}, ::Val{B}) where {W, Nz, S, B}
    i, j = @index(Global, NTuple)
    lane = @index(Local, Linear)
    memory = @localmem eltype(grid) (W, Nz, S)
    solve_column_locally!(i, j, grid, ϕ, columns, memory, lane, Val(Nz), Val(B))
end

# Every workgroup solves one of the systems
@kernel function solve_batch_of_columns_locally!(ϕ, systems, grid, ::Val{W}, ::Val{Nz}, ::Val{S}, ::Val{B}) where {W, Nz, S, B}
    i, j, n = @index(Global, NTuple)
    lane = @index(Local, Linear)
    memory = @localmem eltype(grid) (W, Nz, S)
    solve_nth_column!(n, i, j, grid, ϕ, tuple_of_systems(systems), memory, lane, Val(Nz), Val(B))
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
    solve_columns_in_round_trips!(ϕ, systems, grid; hints) && return true
    arch = architecture(grid)
    slots = 1 + maximum(ϕ -> ϕ isa Tuple ? length(ϕ) : 1, ϕ)
    width = column_scratch_width(arch, grid, slots)
    isnothing(width) && return false

    launch_columns_locally!(ϕ, systems, grid, Val(width), Val(slots), Val(levels_per_block(arch)); hints)
    return true
end

# In groups of `W` columns with `S` numbers per level in local memory, which solve the rows of `B` levels at a time
function launch_columns_locally!(ϕ::Tuple, systems, grid, ::Val{W}, ::Val{S}, ::Val{B}; hints = (;)) where {W, S, B}
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    sizes = (Val(W), Val(Nz), Val(S), Val(B))
    if length(ϕ) == 1
        launch!(arch, grid, :xy, HintedKernel(solve_tridiagonal_columns_locally!, hints),
                first(ϕ), first(tuple_of_systems(systems)), grid, sizes...; workgroup = Val((W, 1)))
    else
        launch!(arch, grid, (Nx, Ny, length(ϕ)), HintedKernel(solve_batch_of_columns_locally!, hints),
                ϕ, systems, grid, sizes...; workgroup = Val((W, 1, 1)))
    end
    return nothing
end

has_eltype(ϕ, FT) = eltype(ϕ) === FT
has_eltype(ϕ::Tuple, FT) = all(ϕ -> has_eltype(ϕ, FT), ϕ)
