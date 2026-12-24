using Oceananigans.Architectures: on_architecture
using Oceananigans.Grids: XDirection, YDirection, ZDirection

"""
    struct BatchedTridiagonalSolver{A, B, C, T, G, P, D, F}

A batched solver for large numbers of triadiagonal systems.
"""
struct BatchedTridiagonalSolver{A, B, C, T, G, P, D, F}
    a :: A
    b :: B
    c :: C
    t :: T
    grid :: G
    parameters :: P
    tridiagonal_direction :: D
    factors :: F
end

"""
    TridiagonalFactors

The stored factorization of the systems of a factorized [`BatchedTridiagonalSolver`](@ref):
the pivots `β` and the lower diagonal `a`, evaluated once by [`compute_factorization!`](@ref).
The elimination ratios `t` are kept in the solver's scratch array. Together these are the
factors `A = L U` of each system, where `L` has diagonal `β` and sub-diagonal `a`, and `U` is unit
upper triangular with super-diagonal `t`.

`identity[m₁, m₂]` is `true` for a system whose matrix is the identity and whose other factors are not
stored, see [`is_identity`](@ref). It is `nothing` if the solver doesn't look for such systems, and then
the factors of all systems are stored.
"""
struct TridiagonalFactors{B, A, I}
    β :: B
    a :: A
    identity :: I
end

Adapt.adapt_structure(to, factors::TridiagonalFactors) =
    TridiagonalFactors(adapt(to, factors.β), adapt(to, factors.a), adapt(to, factors.identity))

"""
    is_identity(identity, m₁, m₂)

Whether system `(m₁, m₂)` of a factorized solver with `factors.identity` is its own solution. Its other factors
are not stored then. Systems that a GPU factors side by side in one warp agree, so a kernel may branch on it.
"""
@inline is_identity(::Nothing, m₁, m₂) = false
@inline is_identity(identity, m₁, m₂) = @inbounds identity[m₁, m₂]

"""
    can_be_identity(diagonal)

Whether many of the systems with the main diagonal `diagonal` are expected to have the identity as their matrix.
Listing `F36` in the environment variable `AEOLUS_INFRA_DISABLE` factors and solves them like all others.
"""
can_be_identity(diagonal) = false

# One number for each system, in the two dimensions in which the solver is batched
function identity_flags(grid, diagonal, tridiagonal_direction, leave_out_identity)
    leave_out_identity && can_be_identity(diagonal) && !switched_off("F36") || return nothing
    batch = [worksize(grid)...]
    deleteat!(batch, dimension(tridiagonal_direction))
    return zeros(architecture(grid), Bool, batch...)
end

function Base.summary(solver::BatchedTridiagonalSolver)
    dirstr = prettysummary(solver.tridiagonal_direction)
    return "BatchedTridiagonalSolver in $dirstr"
end

function Base.show(io::IO, solver::BatchedTridiagonalSolver)
    print(io, summary(solver), '\n')
    print(io, "├── grid: ", prettysummary(solver.grid), '\n')
    print(io, "└── factorized: ", !isnothing(solver.factors))
end

# Some aliases...
const XTridiagonalSolver = BatchedTridiagonalSolver{A, B, C, T, G, P, <:XDirection} where {A, B, C, T, G, P}
const YTridiagonalSolver = BatchedTridiagonalSolver{A, B, C, T, G, P, <:YDirection} where {A, B, C, T, G, P}
const ZTridiagonalSolver = BatchedTridiagonalSolver{A, B, C, T, G, P, <:ZDirection} where {A, B, C, T, G, P}

Architectures.architecture(solver::BatchedTridiagonalSolver) = architecture(solver.grid)

"""
$(SIGNATURES)

Construct a solver for batched tridiagonal systems on `grid` of the form

```
                    bⁱʲ¹ ϕⁱʲ¹ + cⁱʲ¹ ϕⁱʲ²   = fⁱʲ¹,
    aⁱʲᵏ⁻¹ ϕⁱʲᵏ⁻¹ + bⁱʲᵏ ϕⁱʲᵏ + cⁱʲᵏ ϕⁱʲᵏ⁺¹ = fⁱʲᵏ,  k = 2, ..., N-1
    aⁱʲᴺ⁻¹ ϕⁱʲᴺ⁻¹ + bⁱʲᴺ ϕⁱʲᴺ               = fⁱʲᴺ,
```
or in matrix form
```
    ⎡ bⁱʲ¹   cⁱʲ¹     0       ⋯         0   ⎤ ⎡ ϕⁱʲ¹ ⎤   ⎡ fⁱʲ¹ ⎤
    ⎢ aⁱʲ¹   bⁱʲ²   cⁱʲ²      0    ⋯    ⋮   ⎥ ⎢ ϕⁱʲ² ⎥   ⎢ fⁱʲ² ⎥
    ⎢  0      ⋱      ⋱       ⋱              ⎥ ⎢   .  ⎥   ⎢   .  ⎥
    ⎢  ⋮                                0   ⎥ ⎢ ϕⁱʲᵏ ⎥   ⎢ fⁱʲᵏ ⎥
    ⎢  ⋮           aⁱʲᴺ⁻²   bⁱʲᴺ⁻¹   cⁱʲᴺ⁻¹ ⎥ ⎢      ⎥   ⎢   .  ⎥
    ⎣  0      ⋯      0      aⁱʲᴺ⁻¹    bⁱʲᴺ  ⎦ ⎣ ϕⁱʲᴺ ⎦   ⎣ fⁱʲᴺ ⎦
```

where `a` is the `lower_diagonal`, `b` is the `diagonal`, and `c` is the `upper_diagonal`.

Note the convention used here for indexing the upper and lower diagonals; this can be different from
other implementations where, e.g., `aⁱʲ²` may appear at the second row, instead of `aⁱʲ¹` as above.

`ϕ` is the solution and `f` is the right hand side source term passed to `solve!(ϕ, tridiagonal_solver, f)`.

`a`, `b`, `c`, and `f` can be specified in three ways:

1. A 1D array means, e.g., that `aⁱʲᵏ = a[k]`.

2. A 3D array means, e.g., that `aⁱʲᵏ = a[i, j, k]`.

Other coefficient types can be implemented by extending `get_coefficient`.

Stored factorization
====================

With `factorized = true`, the solver stores the factorization of its systems, which depends only
on the coefficients `a`, `b`, and `c` and not on the right-hand side. [`compute_factorization!`](@ref)
evaluates the coefficients and computes the pivots

```
    βⁱʲ¹ = bⁱʲ¹,
    βⁱʲᵏ = bⁱʲᵏ - aⁱʲᵏ⁻¹ tⁱʲᵏ,   tⁱʲᵏ = cⁱʲᵏ⁻¹ / βⁱʲᵏ⁻¹,   k = 2, ..., N,
```

and stores `β`, `t`, and `a`. `solve!` then only substitutes: it reads the stored factors, evaluates
neither the coefficients nor the recurrence, and reads only the right-hand side per level. This is
for systems solved many times with unchanged coefficients and different right-hand sides.

The caller calls `compute_factorization!` before the first `solve!` and again whenever the
coefficients change, including through `args`. A factorized `solve!` does not detect changed
coefficients and solves the system that was last factored. The factorization uses the same
floating-point operations as the unfactored sweep, so the solution is bitwise identical to that of
the default, `factorized = false`.

With `leave_out_identity = true`, systems whose matrix is the identity are neither factored nor solved, if many of
them are expected ([`can_be_identity`](@ref)). Their factors are undefined. `solve!` knows that, and a kernel that reads
`solver.factors` or `solver.t` itself has to ask [`is_identity`](@ref) first. Only a negative zero in the right-hand
side can have another sign in the solution of such a system.

"""
function BatchedTridiagonalSolver(grid;
                                  lower_diagonal,
                                  diagonal,
                                  upper_diagonal,
                                  scratch = zeros(architecture(grid), eltype(grid), worksize(grid)...),
                                  parameters = nothing,
                                  tridiagonal_direction = ZDirection(),
                                  factorized = false,
                                  leave_out_identity = false)

    factors = if factorized
        TridiagonalFactors(similar(scratch), similar(scratch), identity_flags(grid, diagonal, tridiagonal_direction, leave_out_identity))
    else
        nothing
    end

    return BatchedTridiagonalSolver(lower_diagonal, diagonal, upper_diagonal,
                                    scratch, grid, parameters, tridiagonal_direction, factors)
end

"""
$(TYPEDSIGNATURES)

Solve the batched tridiagonal system of linear equations with right hand side
`rhs` and lower diagonal, diagonal, and upper diagonal coefficients described by the
`BatchedTridiagonalSolver` `solver`. `BatchedTridiagonalSolver` uses a modified
TriDiagonal Matrix Algorithm (TDMA).

The result is stored in `ϕ` which must have size `(grid.Nx, grid.Ny, grid.Nz)`.
`ϕ` and `rhs` may also be tuples of the same length, with arrays in `ϕ` and arrays or
custom `get_coefficient` right-hand-side objects in `rhs`, in which case all right-hand
sides are solved in one pass sharing a single factorization and scratch array `solver.t`.

The `ZDirection` sweep masks products with a zero off-diagonal, so that `0 * NaN` gives `0`
rather than `NaN`. A `NaN` in an inactive cell of an immersed column therefore stays there
instead of spreading through the column. The `XDirection` and `YDirection` sweeps do not
mask, as they are not used on immersed grids.

Implementation follows [Press1992](@citet); §2.4. Note that a slightly different notation from
Press et al. is used for indexing the off-diagonal elements; see [`BatchedTridiagonalSolver`](@ref).

Reference
=========

Press William, H., Teukolsky Saul, A., Vetterling William, T., & Flannery Brian, P. (1992).
    Numerical recipes: the art of scientific computing. Cambridge University Press
"""
function solve!(ϕ, solver::BatchedTridiagonalSolver, rhs, args...)
    if ϕ isa Tuple || rhs isa Tuple
        ϕ isa Tuple && rhs isa Tuple && length(ϕ) == length(rhs) ||
            throw(ArgumentError("Solution and right-hand-side arguments must both be tuples of the same length."))
        isempty(ϕ) && return nothing
    end

    launch_config = main_diagonal_launch_configuration(solver.tridiagonal_direction)

    launch!(architecture(solver), solver.grid, launch_config,
            solve_batched_tridiagonal_system_kernel!, ϕ,
            solver.a,
            solver.b,
            solver.c,
            rhs,
            solver.t,
            solver.grid,
            solver.parameters,
            Tuple(args),
            solver.tridiagonal_direction,
            solver.factors)

    return nothing
end

"""
$(TYPEDSIGNATURES)

Compute and store the factorization of the systems of the factorized `solver` (see
[`BatchedTridiagonalSolver`](@ref)) from the current coefficients, evaluated with `args...`.
Call it before the first [`solve!`](@ref) and whenever the coefficients change.
"""
function compute_factorization!(solver::BatchedTridiagonalSolver, args...)
    isnothing(solver.factors) &&
        throw(ArgumentError("The solver was built with `factorized = false` and stores no factorization."))

    launch_config = main_diagonal_launch_configuration(solver.tridiagonal_direction)

    launch!(architecture(solver), solver.grid, launch_config,
            compute_batched_tridiagonal_factorization_kernel!,
            solver.factors,
            solver.a,
            solver.b,
            solver.c,
            solver.t,
            solver.grid,
            solver.parameters,
            Tuple(args),
            solver.tridiagonal_direction)

    return nothing
end

@inline get_coefficient(i, j, k, grid, a::AbstractArray{<:Any, 1}, p, ::XDirection,          args...) = @inbounds a[i]
@inline get_coefficient(i, j, k, grid, a::AbstractArray{<:Any, 1}, p, ::YDirection,          args...) = @inbounds a[j]
@inline get_coefficient(i, j, k, grid, a::AbstractArray{<:Any, 1}, p, ::ZDirection,          args...) = @inbounds a[k]
@inline get_coefficient(i, j, k, grid, a::AbstractArray{<:Any, 3}, p, tridiagonal_direction, args...) = @inbounds a[i, j, k]
@inline get_coefficient(i, j, k, grid, a::ThisLevel, p, tridiagonal_direction, args...) = a.value

# `a * b` if `a != 0`, 0 otherwise (masks away NaNs in `b`)
@inline masked_multiply(x, y) = x * y * (x != 0)

@inline float_eltype(ϕ::AbstractArray{T}) where T <: AbstractFloat = T
@inline float_eltype(ϕ::AbstractArray{<:Complex{T}}) where T <: AbstractFloat = T

# The `ZDirection` sweep masks products with a zero off-diagonal (see `solve!`)
@inline off_diagonal_multiply(::ZDirection, x, y) = masked_multiply(x, y)
@inline off_diagonal_multiply(tridiagonal_direction, x, y) = x * y

# Index `(i, j, k)` of level `n` of the system in column `(m₁, m₂)`
@inline column_index(n, m₁, m₂, ::XDirection) = (n, m₁, m₂)
@inline column_index(n, m₁, m₂, ::YDirection) = (m₁, n, m₂)
@inline column_index(n, m₁, m₂, ::ZDirection) = (m₁, m₂, n)

# The quantities of the elimination: computed from the coefficients (`factors = nothing`), or read
# from a stored factorization. Only the unfactored ratio is written to the scratch `t`.
@inline lower_diagonal(i, j, k, grid, ::Nothing, a, p, tridiagonal_direction, args) =
    get_coefficient(i, j, k, grid, a, p, tridiagonal_direction, args...)

@inline lower_diagonal(i, j, k, grid, factors::TridiagonalFactors, args...) = @inbounds factors.a[i, j, k]

@inline function elimination_ratio!(t, i, j, k, ::Nothing, i⁻, j⁻, k⁻, grid, c, p, tridiagonal_direction, args, β)
    cᵏ⁻¹ = get_coefficient(i⁻, j⁻, k⁻, grid, c, p, tridiagonal_direction, args...)
    tᵏ = convert(eltype(t), cᵏ⁻¹ / β)
    @inbounds t[i, j, k] = tᵏ
    return tᵏ
end

@inline elimination_ratio!(t, i, j, k, ::TridiagonalFactors, args...) = @inbounds t[i, j, k]

# Pivot `βᵏ = bᵏ - aᵏ⁻¹ tᵏ`
@inline pivot(i, j, k, grid, ::Nothing, b, p, tridiagonal_direction, args, aᵏ⁻¹, tᵏ) =
    get_coefficient(i, j, k, grid, b, p, tridiagonal_direction, args...) -
    off_diagonal_multiply(tridiagonal_direction, aᵏ⁻¹, tᵏ)

@inline pivot(i, j, k, grid, factors::TridiagonalFactors, args...) = @inbounds factors.β[i, j, k]

"""
$(SIGNATURES)

`aⁿ⁻¹` and `βⁿ` for a kernel that eliminates system `(m₁, m₂)` itself, level by level from `n = 2` on: loaded from `factors`, or with
`makes = Val(true)` computed from the coefficients `(a, b, c)` and stored there and in `t`, as [`compute_factorization!`](@ref) does it.
So the first of several solves with one matrix can make its factors. `β⁻` is the pivot of the level before, see [`first_pivot!`](@ref).
"""
@inline factors_of_level!(m₁, m₂, n, factors, t, grid, coefficients, p, tridiagonal_direction, args, β⁻, ::Val{false}) =
    @inbounds factors.a[column_index(n-1, m₁, m₂, tridiagonal_direction)...], factors.β[column_index(n, m₁, m₂, tridiagonal_direction)...]

@inline function factors_of_level!(m₁, m₂, n, factors, t, grid, (a, b, c), p, tridiagonal_direction, args, β⁻, ::Val{true})
    i⁻, j⁻, k⁻ = column_index(n-1, m₁, m₂, tridiagonal_direction)
    i,  j,  k  = column_index(n,   m₁, m₂, tridiagonal_direction)
    aⁿ⁻¹ = lower_diagonal(i⁻, j⁻, k⁻, grid, nothing, a, p, tridiagonal_direction, args)
    tⁿ = elimination_ratio!(t, i, j, k, nothing, i⁻, j⁻, k⁻, grid, c, p, tridiagonal_direction, args, β⁻)
    β = pivot(i, j, k, grid, nothing, b, p, tridiagonal_direction, args, aⁿ⁻¹, tⁿ)
    @inbounds factors.a[i⁻, j⁻, k⁻] = aⁿ⁻¹
    @inbounds factors.β[i, j, k] = β
    return aⁿ⁻¹, β
end

"The pivot of the first level, for [`factors_of_level!`](@ref). Zero where the factors are loaded, because nobody needs it there."
@inline first_pivot!(m₁, m₂, factors, t, grid, coefficients, p, tridiagonal_direction, args, ::Val{false}) = zero(eltype(t))

@inline function first_pivot!(m₁, m₂, factors, t, grid, (a, b, c), p, tridiagonal_direction, args, ::Val{true})
    i, j, k = column_index(1, m₁, m₂, tridiagonal_direction)
    β = pivot(i, j, k, grid, nothing, b, p, tridiagonal_direction, args, zero(eltype(t)), zero(eltype(t)))
    @inbounds factors.β[i, j, k] = β
    return β
end

"The factors of all levels at once, for a kernel that needs them complete before it eliminates. With `Val(false)` they are there already, see [`factors_of_level!`](@ref)."
@inline factors_of_system!(m₁, m₂, N, factors, t, grid, coefficients, p, tridiagonal_direction, args, ::Val{false}) = nothing

@inline factors_of_system!(m₁, m₂, N, factors, t, grid, (a, b, c), p, tridiagonal_direction, args, ::Val{true}) =
    compute_batched_tridiagonal_factorization!(m₁, m₂, N, factors, a, b, c, t, grid, p, args, tridiagonal_direction)

struct FactorsInRegisters{is_first} end

"""
$(SIGNATURES)

How each of several solves with one matrix comes by its factors, for a kernel that eliminates level by level ([`factors_of_level!`](@ref)).
Every solve makes `a` and `β` on its way up, and keeps them in registers: they are made from few numbers, which such a kernel often holds
anyway. The first one stores `t`, which the ways down load. Systems that need all factors at once ([`factors_of_system!`](@ref)) store them
in the first solve and load them in the others. Listing `F207` in `AEOLUS_INFRA_DISABLE` does so for all systems.
"""
factors_for_solve(is_first) = switched_off("F207") ? Val(is_first) : FactorsInRegisters{is_first}()

@inline ratios_of_solve(t, ::FactorsInRegisters{true}) = t
@inline ratios_of_solve(t, ::FactorsInRegisters{false}) = NowhereStored{eltype(t)}()
@inline unstored_factors(factors) = (; a = NowhereStored{eltype(factors.a)}(), β = NowhereStored{eltype(factors.β)}())

@inline first_pivot!(m₁, m₂, factors, t, grid, coefficients, p, tridiagonal_direction, args, made::FactorsInRegisters) =
    first_pivot!(m₁, m₂, unstored_factors(factors), ratios_of_solve(t, made), grid, coefficients, p, tridiagonal_direction, args, Val(true))

@inline factors_of_level!(m₁, m₂, n, factors, t, grid, coefficients, p, tridiagonal_direction, args, β⁻, made::FactorsInRegisters) =
    factors_of_level!(m₁, m₂, n, unstored_factors(factors), ratios_of_solve(t, made), grid, coefficients, p, tridiagonal_direction, args, β⁻, Val(true))

@inline factors_of_system!(m₁, m₂, N, factors, t, grid, coefficients, p, tridiagonal_direction, args, ::FactorsInRegisters{is_first}) where is_first =
    factors_of_system!(m₁, m₂, N, factors, t, grid, coefficients, p, tridiagonal_direction, args, Val(is_first))

@kernel function compute_batched_tridiagonal_factorization_kernel!(factors, a, b, c, t, grid, p, args, tridiagonal_direction)
    m₁, m₂ = @index(Global, NTuple)
    N = size(grid, dimension(tridiagonal_direction))
    if !store_identity!(factors.identity, m₁, m₂, N, grid, a, b, c, p, args, tridiagonal_direction)
        compute_batched_tridiagonal_factorization!(m₁, m₂, N, factors, a, b, c, t, grid, p, args, tridiagonal_direction)
    end
end

@inline store_identity!(::Nothing, args...) = false

# A warp factors all of its systems or none, so that those who solve them don't diverge either
@inline function store_identity!(identity, m₁, m₂, N, grid, a, b, c, p, args, tridiagonal_direction)
    differs = !is_identity_matrix(m₁, m₂, N, grid, a, b, c, p, tridiagonal_direction, args...)
    left_out = warp_ballot(differs) == 0
    @inbounds identity[m₁, m₂] = left_out
    return left_out
end

"""
    is_identity_matrix(m₁, m₂, N, grid, a, b, c, p, tridiagonal_direction, args...)

Whether the diagonal `b` of system `(m₁, m₂)` is 1 in all `N` rows and its off-diagonals `a` and `c` are 0.
Coefficients of which more is known can extend it to find out with fewer loads.
"""
@inline function is_identity_matrix(m₁, m₂, N, grid, a, b, c, p, tridiagonal_direction, args...)
    i, j, k = column_index(1, m₁, m₂, tridiagonal_direction)
    is_identity = get_coefficient(i, j, k, grid, b, p, tridiagonal_direction, args...) == 1
    for n = 2:N
        i⁻, j⁻, k⁻ = column_index(n-1, m₁, m₂, tridiagonal_direction)
        i,  j,  k  = column_index(n,   m₁, m₂, tridiagonal_direction)
        aᵏ⁻¹ = get_coefficient(i⁻, j⁻, k⁻, grid, a, p, tridiagonal_direction, args...)
        cᵏ⁻¹ = get_coefficient(i⁻, j⁻, k⁻, grid, c, p, tridiagonal_direction, args...)
        bᵏ = get_coefficient(i, j, k, grid, b, p, tridiagonal_direction, args...)
        is_identity &= (aᵏ⁻¹ == 0) & (cᵏ⁻¹ == 0) & (bᵏ == 1)
    end
    return is_identity
end

@inline Utils.kernel_backend(arch, grid, ::typeof(compute_batched_tridiagonal_factorization_kernel!)) =
    Utils.with_kernel_hints(device(arch); codegen = :llvmgpu, lsr = false, shared_recip = :rcp_2nr_markstein_all)

# The forward recurrence of the sweep, without a right-hand side: stores `β`, `t`, and `a`
@inline function compute_batched_tridiagonal_factorization!(m₁, m₂, N, factors, a, b, c, t, grid, p, args,
                                                            tridiagonal_direction)
    Τ = eltype(t)

    @inbounds begin
        i, j, k = column_index(1, m₁, m₂, tridiagonal_direction)
        β = pivot(i, j, k, grid, nothing, b, p, tridiagonal_direction, args, zero(Τ), zero(Τ))
        factors.β[i, j, k] = β

        for n = 2:N
            i⁻, j⁻, k⁻ = column_index(n-1, m₁, m₂, tridiagonal_direction)
            i,  j,  k  = column_index(n,   m₁, m₂, tridiagonal_direction)

            aᵏ⁻¹ = lower_diagonal(i⁻, j⁻, k⁻, grid, nothing, a, p, tridiagonal_direction, args)
            tᵏ = elimination_ratio!(t, i, j, k, nothing, i⁻, j⁻, k⁻, grid, c, p, tridiagonal_direction, args, β)
            β = pivot(i, j, k, grid, nothing, b, p, tridiagonal_direction, args, aᵏ⁻¹, tᵏ)

            factors.a[i⁻, j⁻, k⁻] = aᵏ⁻¹
            factors.β[i, j, k] = β
        end
    end
end

@kernel function solve_batched_tridiagonal_system_kernel!(ϕ, a, b, c, f, t, grid, p, args, tridiagonal_direction, factors)
    m₁, m₂ = @index(Global, NTuple)
    N = size(grid, dimension(tridiagonal_direction))
    if !isnothing(factors) && is_identity(factors.identity, m₁, m₂)
        for n = 1:N
            i, j, k = column_index(n, m₁, m₂, tridiagonal_direction)
            solve_first_level!(i, j, k, grid, ϕ, f, p, tridiagonal_direction, args, one(eltype(t)))
        end
    else
        solve_batched_tridiagonal_system!(m₁, m₂, N, ϕ, a, b, c, f, t, grid, p, args, tridiagonal_direction, factors)
    end
end

@inline function solve_first_level!(i, j, k, grid, ϕ, f, p, tridiagonal_direction, args, β)
    f₁ = get_coefficient(i, j, k, grid, f, p, tridiagonal_direction, args...)
    ϕ⁻ = convert(eltype(ϕ), f₁ / β)
    @inbounds ϕ[i, j, k] = ϕ⁻
    return ϕ⁻
end

@inline solve_first_level!(i, j, k, grid, ::Tuple{}, ::Tuple{}, p, tridiagonal_direction, args, β) = ()

@inline function solve_first_level!(i, j, k, grid, ϕ::Tuple, f::Tuple, p, tridiagonal_direction, args, β)
    ϕ⁻ = solve_first_level!(i, j, k, grid, first(ϕ), first(f), p, tridiagonal_direction, args, β)
    return (ϕ⁻, solve_first_level!(i, j, k, grid, Base.tail(ϕ), Base.tail(f), p, tridiagonal_direction, args, β)...)
end

@inline function eliminate_level!(i, j, k, grid, ϕ, f, ϕ⁻, p, tridiagonal_direction, args, aᵏ⁻¹, β)
    fᵏ = get_coefficient(i, j, k, grid, f, p, tridiagonal_direction, args...)
    # If the problem is not diagonally-dominant such that `β ≈ 0`,
    # the algorithm is unstable and we store the right-hand side instead.
    definitely_diagonally_dominant = abs(β) > 10 * eps(float_eltype(ϕ))
    ϕ★ = (fᵏ - off_diagonal_multiply(tridiagonal_direction, aᵏ⁻¹, ϕ⁻)) / β
    ϕᵏ = convert(eltype(ϕ), ifelse(definitely_diagonally_dominant, ϕ★, fᵏ))
    @inbounds ϕ[i, j, k] = ϕᵏ
    return ϕᵏ
end

@inline eliminate_level!(i, j, k, grid, ::Tuple{}, ::Tuple{}, ::Tuple{}, p, tridiagonal_direction, args, aᵏ⁻¹, β) = ()

@inline function eliminate_level!(i, j, k, grid, ϕ::Tuple, f::Tuple, ϕ⁻::Tuple, p, tridiagonal_direction, args, aᵏ⁻¹, β)
    ϕᵏ = eliminate_level!(i, j, k, grid, first(ϕ), first(f), first(ϕ⁻), p, tridiagonal_direction, args, aᵏ⁻¹, β)
    return (ϕᵏ, eliminate_level!(i, j, k, grid, Base.tail(ϕ), Base.tail(f), Base.tail(ϕ⁻), p, tridiagonal_direction, args, aᵏ⁻¹, β)...)
end

@inline function substitute_level!(i, j, k, ϕ, ϕ⁺, tᵏ⁺¹, tridiagonal_direction)
    ϕᵏ = @inbounds convert(eltype(ϕ), ϕ[i, j, k] - off_diagonal_multiply(tridiagonal_direction, tᵏ⁺¹, ϕ⁺))
    @inbounds ϕ[i, j, k] = ϕᵏ
    return ϕᵏ
end

@inline substitute_level!(i, j, k, ::Tuple{}, ::Tuple{}, tᵏ⁺¹, tridiagonal_direction) = ()

@inline function substitute_level!(i, j, k, ϕ::Tuple, ϕ⁺::Tuple, tᵏ⁺¹, tridiagonal_direction)
    ϕᵏ = substitute_level!(i, j, k, first(ϕ), first(ϕ⁺), tᵏ⁺¹, tridiagonal_direction)
    return (ϕᵏ, substitute_level!(i, j, k, Base.tail(ϕ), Base.tail(ϕ⁺), tᵏ⁺¹, tridiagonal_direction)...)
end

# Thomas sweep along column `(m₁, m₂)`. β, tᵏ and the last solved level are carried in local
# variables rather than re-read from `t` and `ϕ`, which the compiler cannot prove are unaliased.
@inline function solve_batched_tridiagonal_system!(m₁, m₂, N, ϕ, a, b, c, f, t, grid, p, args,
                                                   tridiagonal_direction, factors)
    Τ = eltype(t)

    @inbounds begin
        i, j, k = column_index(1, m₁, m₂, tridiagonal_direction)
        β  = pivot(i, j, k, grid, factors, b, p, tridiagonal_direction, args, zero(Τ), zero(Τ))
        ϕ⁻ = solve_first_level!(i, j, k, grid, ϕ, f, p, tridiagonal_direction, args, β)

        for n = 2:N
            i⁻, j⁻, k⁻ = column_index(n-1, m₁, m₂, tridiagonal_direction)
            i,  j,  k  = column_index(n,   m₁, m₂, tridiagonal_direction)

            aᵏ⁻¹ = lower_diagonal(i⁻, j⁻, k⁻, grid, factors, a, p, tridiagonal_direction, args)
            tᵏ = elimination_ratio!(t, i, j, k, factors, i⁻, j⁻, k⁻, grid, c, p, tridiagonal_direction, args, β)
            β = pivot(i, j, k, grid, factors, b, p, tridiagonal_direction, args, aᵏ⁻¹, tᵏ)
            ϕ⁻ = eliminate_level!(i, j, k, grid, ϕ, f, ϕ⁻, p, tridiagonal_direction, args, aᵏ⁻¹, β)
        end

        ϕ⁺ = ϕ⁻
        for n = N-1:-1:1
            i,  j,  k  = column_index(n,   m₁, m₂, tridiagonal_direction)
            i⁺, j⁺, k⁺ = column_index(n+1, m₁, m₂, tridiagonal_direction)
            tᵏ⁺¹ = t[i⁺, j⁺, k⁺]
            ϕ⁺ = substitute_level!(i, j, k, ϕ, ϕ⁺, tᵏ⁺¹, tridiagonal_direction)
        end
    end
end
