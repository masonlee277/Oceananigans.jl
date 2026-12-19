#####
##### Lagrange basis functions for linear/bilinear/trilinear interpolation
#####

# Trilinear Lagrange polynomials (also used for 1D and 2D with η=0, ζ=0)
@inline ϕ₁(ξ, η, ζ) = (1 - ξ) * (1 - η) * (1 - ζ)
@inline ϕ₂(ξ, η, ζ) = (1 - ξ) * (1 - η) *      ζ
@inline ϕ₃(ξ, η, ζ) = (1 - ξ) *      η  * (1 - ζ)
@inline ϕ₄(ξ, η, ζ) = (1 - ξ) *      η  *      ζ
@inline ϕ₅(ξ, η, ζ) =      ξ  * (1 - η) * (1 - ζ)
@inline ϕ₆(ξ, η, ζ) =      ξ  * (1 - η) *      ζ
@inline ϕ₇(ξ, η, ζ) =      ξ  *      η  * (1 - ζ)
@inline ϕ₈(ξ, η, ζ) =      ξ  *      η  *      ζ

#####
##### Interpolator tuple helper
#####

"""
$(TYPEDSIGNATURES)

Return an "interpolator tuple" from the fractional index `fractional_idx`,
defined as the 3-tuple `(i⁻, i⁺, ξ)` where:

- `i⁻` is the index to the left (floor of fractional_idx)
- `i⁺` is the index to the right (i⁻ + 1)
- `ξ` is the fractional distance from `i⁻`, such that `ξ ∈ [0, 1)`

This function is used for linear interpolation in lookup tables and fields.

Note: Uses `Base.unsafe_trunc` instead of `trunc` for GPU compatibility.
See https://github.com/CliMA/Oceananigans.jl/issues/828
"""
@inline function interpolator(fractional_idx)
    # For why we use Base.unsafe_trunc instead of trunc see:
    # https://github.com/CliMA/Oceananigans.jl/issues/828
    # https://github.com/CliMA/Oceananigans.jl/pull/997
    i⁻ = Base.unsafe_trunc(Int, fractional_idx)
    i⁺ = i⁻ + 1
    ξ = mod(fractional_idx, 1)
    return (i⁻, i⁺, ξ)
end

@inline interpolator(::Nothing) = (1, 1, 0)

@inline table_load(table, indices...) = @inbounds table[indices...]

#####
##### Generic interpolation functions
#####

"""
$(TYPEDSIGNATURES)

Perform trilinear interpolation on 3D (or higher-dimensional) `data` using
interpolator tuples `ix`, `iy`, `iz` of the form `(i⁻, i⁺, ξ)`.

Additional indices `in...` are passed through for higher-dimensional arrays.
"""
@inline function _interpolate(data, ix, iy, iz, in...)
    i⁻, i⁺, ξ = ix
    j⁻, j⁺, η = iy
    k⁻, k⁺, ζ = iz

    return ϕ₁(ξ, η, ζ) * table_load(data, i⁻, j⁻, k⁻, in...) +
           ϕ₂(ξ, η, ζ) * table_load(data, i⁻, j⁻, k⁺, in...) +
           ϕ₃(ξ, η, ζ) * table_load(data, i⁻, j⁺, k⁻, in...) +
           ϕ₄(ξ, η, ζ) * table_load(data, i⁻, j⁺, k⁺, in...) +
           ϕ₅(ξ, η, ζ) * table_load(data, i⁺, j⁻, k⁻, in...) +
           ϕ₆(ξ, η, ζ) * table_load(data, i⁺, j⁻, k⁺, in...) +
           ϕ₇(ξ, η, ζ) * table_load(data, i⁺, j⁺, k⁻, in...) +
           ϕ₈(ξ, η, ζ) * table_load(data, i⁺, j⁺, k⁺, in...)
end

"""
$(TYPEDSIGNATURES)

Perform quadrilinear interpolation on 4D `data` using
interpolator tuples `ix`, `iy`, `iz`, `iw` of the form `(i⁻, i⁺, ξ)`.
"""
@inline function _interpolate(data, ix, iy, iz, iw::Tuple{Any, Any, Any})
    i⁻, i⁺, ξ = ix
    j⁻, j⁺, η = iy
    k⁻, k⁺, ζ = iz
    l⁻, l⁺, θ = iw

    return (
        ϕ₁(ξ, η, ζ) * (1 - θ) * table_load(data, i⁻, j⁻, k⁻, l⁻) + ϕ₁(ξ, η, ζ) * θ * table_load(data, i⁻, j⁻, k⁻, l⁺) +
        ϕ₂(ξ, η, ζ) * (1 - θ) * table_load(data, i⁻, j⁻, k⁺, l⁻) + ϕ₂(ξ, η, ζ) * θ * table_load(data, i⁻, j⁻, k⁺, l⁺) +
        ϕ₃(ξ, η, ζ) * (1 - θ) * table_load(data, i⁻, j⁺, k⁻, l⁻) + ϕ₃(ξ, η, ζ) * θ * table_load(data, i⁻, j⁺, k⁻, l⁺) +
        ϕ₄(ξ, η, ζ) * (1 - θ) * table_load(data, i⁻, j⁺, k⁺, l⁻) + ϕ₄(ξ, η, ζ) * θ * table_load(data, i⁻, j⁺, k⁺, l⁺) +
        ϕ₅(ξ, η, ζ) * (1 - θ) * table_load(data, i⁺, j⁻, k⁻, l⁻) + ϕ₅(ξ, η, ζ) * θ * table_load(data, i⁺, j⁻, k⁻, l⁺) +
        ϕ₆(ξ, η, ζ) * (1 - θ) * table_load(data, i⁺, j⁻, k⁺, l⁻) + ϕ₆(ξ, η, ζ) * θ * table_load(data, i⁺, j⁻, k⁺, l⁺) +
        ϕ₇(ξ, η, ζ) * (1 - θ) * table_load(data, i⁺, j⁺, k⁻, l⁻) + ϕ₇(ξ, η, ζ) * θ * table_load(data, i⁺, j⁺, k⁻, l⁺) +
        ϕ₈(ξ, η, ζ) * (1 - θ) * table_load(data, i⁺, j⁺, k⁺, l⁻) + ϕ₈(ξ, η, ζ) * θ * table_load(data, i⁺, j⁺, k⁺, l⁺))
end

"""
$(TYPEDSIGNATURES)

Perform quadrilinear interpolation on 5D `data` at fixed fifth index `m`,
using interpolator tuples `ix`, `iy`, `iz`, `iw` of the form `(i⁻, i⁺, ξ)`.
Not inlined to prevent the quintilinear call site from seeing a 32-term expression,
which causes excessive GPU JIT compilation time.
"""
function _interpolate(data, ix, iy, iz, iw::Tuple{Any, Any, Any}, m::Integer)
    i⁻, i⁺, ξ = ix
    j⁻, j⁺, η = iy
    k⁻, k⁺, ζ = iz
    l⁻, l⁺, θ = iw

    return (
        ϕ₁(ξ, η, ζ) * (1 - θ) * table_load(data, i⁻, j⁻, k⁻, l⁻, m) + ϕ₁(ξ, η, ζ) * θ * table_load(data, i⁻, j⁻, k⁻, l⁺, m) +
        ϕ₂(ξ, η, ζ) * (1 - θ) * table_load(data, i⁻, j⁻, k⁺, l⁻, m) + ϕ₂(ξ, η, ζ) * θ * table_load(data, i⁻, j⁻, k⁺, l⁺, m) +
        ϕ₃(ξ, η, ζ) * (1 - θ) * table_load(data, i⁻, j⁺, k⁻, l⁻, m) + ϕ₃(ξ, η, ζ) * θ * table_load(data, i⁻, j⁺, k⁻, l⁺, m) +
        ϕ₄(ξ, η, ζ) * (1 - θ) * table_load(data, i⁻, j⁺, k⁺, l⁻, m) + ϕ₄(ξ, η, ζ) * θ * table_load(data, i⁻, j⁺, k⁺, l⁺, m) +
        ϕ₅(ξ, η, ζ) * (1 - θ) * table_load(data, i⁺, j⁻, k⁻, l⁻, m) + ϕ₅(ξ, η, ζ) * θ * table_load(data, i⁺, j⁻, k⁻, l⁺, m) +
        ϕ₆(ξ, η, ζ) * (1 - θ) * table_load(data, i⁺, j⁻, k⁺, l⁻, m) + ϕ₆(ξ, η, ζ) * θ * table_load(data, i⁺, j⁻, k⁺, l⁺, m) +
        ϕ₇(ξ, η, ζ) * (1 - θ) * table_load(data, i⁺, j⁺, k⁻, l⁻, m) + ϕ₇(ξ, η, ζ) * θ * table_load(data, i⁺, j⁺, k⁻, l⁺, m) +
        ϕ₈(ξ, η, ζ) * (1 - θ) * table_load(data, i⁺, j⁺, k⁺, l⁻, m) + ϕ₈(ξ, η, ζ) * θ * table_load(data, i⁺, j⁺, k⁺, l⁺, m))
end

"""
$(TYPEDSIGNATURES)

Perform quintilinear interpolation on 5D `data` using
interpolator tuples `ix`, `iy`, `iz`, `iw`, `iv` of the form `(i⁻, i⁺, ξ)`.
Factored as two quadrilinear interpolations at fixed fifth index to limit IR size.
"""
@inline function _interpolate(data, ix, iy, iz, iw::Tuple{Any, Any, Any}, iv::Tuple{Any, Any, Any})
    m⁻, m⁺, ψ = iv
    return (1 - ψ) * _interpolate(data, ix, iy, iz, iw, m⁻) +
                ψ  * _interpolate(data, ix, iy, iz, iw, m⁺)
end

"""
$(TYPEDSIGNATURES)

Perform bilinear interpolation on 2D `data` using interpolator tuples `ix`, `iy`.
"""
@inline function _interpolate(data, ix, iy)
    i⁻, i⁺, ξ = ix
    j⁻, j⁺, η = iy

    return (1 - ξ) * (1 - η) * table_load(data, i⁻, j⁻) +
                 ξ  * (1 - η) * table_load(data, i⁺, j⁻) +
           (1 - ξ) *      η  * table_load(data, i⁻, j⁺) +
                 ξ  *      η  * table_load(data, i⁺, j⁺)
end

"""
$(TYPEDSIGNATURES)

Perform linear interpolation on 1D `data` using interpolator tuple `ix`.
"""
@inline function _interpolate(data, ix)
    i⁻, i⁺, ξ = ix
    return (1 - ξ) * table_load(data, i⁻) + ξ * table_load(data, i⁺)
end

#####
##### Prepared multilinear interpolation
#####

"""
    PreparedInterpolation{N, I, FT}

Precomputed bracket for `N`-dimensional multilinear interpolation: a 1-based linear
`base` index and fractional coordinates `fractions` in `[0, 1]`. Construct with
[`prepare_interpolation`](@ref) and evaluate any co-indexed [`TabulatedFunction`](@ref)
by calling `f(p)`.
"""
struct PreparedInterpolation{N, I, FT}
    base :: I
    fractions :: NTuple{N, FT}

    # Inner-only constructor avoids an outer method with unbound FT when N == 0.
    PreparedInterpolation{N, I, FT}(base::I, fractions::NTuple{N, FT}) where {N, I, FT} = new{N, I, FT}(base, fractions)
end

@inline unit_strides(::Tuple{}, ::Int32) = ()
@inline unit_strides(dims::Tuple, stride::Int32) = (stride, unit_strides(Base.tail(dims), stride * Int32(first(dims)))...)

@inline function table_strides(dims::NTuple{N, Int}) where N
    unmasked_strides = unit_strides(dims, Int32(1))
    return ntuple(d -> dims[d] == 1 ? Int32(0) : unmasked_strides[d], Val(N))
end

@inline table_base(data, base) = (data, base)
@inline table_base(data::StaticStridesOffsetArray, base) = table_base(parent(data), base)
@inline table_load(base_handle::Tuple{Any, Any}, offset) = @inbounds base_handle[1][base_handle[2] + Int(offset)]

@inline scale_interpolant(w, v) = w * v
@inline scale_interpolant(w, v::Union{Tuple, NamedTuple}) = map(x -> w * x, v)

@inline muladd_interpolant(w, v, acc) = muladd(w, v, acc)
@inline muladd_interpolant(w, v::Union{Tuple, NamedTuple}, acc::Union{Tuple, NamedTuple}) = map((x, a) -> muladd(w, x, a), v, acc)

@inline function _interpolate(data, p::PreparedInterpolation{1})
    base = table_base(data, p.base)
    (d₁,) = table_strides(size(data))
    (ξ,) = p.fractions
    acc = scale_interpolant(1 - ξ, table_load(base, Int32(0)))
    return muladd_interpolant(ξ, table_load(base, d₁), acc)
end

@inline function _interpolate(data, p::PreparedInterpolation{2})
    base = table_base(data, p.base)
    d₁, d₂ = table_strides(size(data))
    ξ, η = p.fractions
    acc = scale_interpolant((1 - ξ) * (1 - η), table_load(base, Int32(0)))
    acc = muladd_interpolant(ξ * (1 - η), table_load(base, d₁), acc)
    acc = muladd_interpolant((1 - ξ) * η, table_load(base, d₂), acc)
    acc = muladd_interpolant(ξ * η, table_load(base, d₁ + d₂), acc)
    return acc
end

@inline function _interpolate(data, p::PreparedInterpolation{3})
    base = table_base(data, p.base)
    d₁, d₂, d₃ = table_strides(size(data))
    ξ, η, ζ = p.fractions
    acc = scale_interpolant(ϕ₁(ξ, η, ζ), table_load(base, Int32(0)))
    acc = muladd_interpolant(ϕ₂(ξ, η, ζ), table_load(base, d₃), acc)
    acc = muladd_interpolant(ϕ₃(ξ, η, ζ), table_load(base, d₂), acc)
    acc = muladd_interpolant(ϕ₄(ξ, η, ζ), table_load(base, d₂ + d₃), acc)
    acc = muladd_interpolant(ϕ₅(ξ, η, ζ), table_load(base, d₁), acc)
    acc = muladd_interpolant(ϕ₆(ξ, η, ζ), table_load(base, d₁ + d₃), acc)
    acc = muladd_interpolant(ϕ₇(ξ, η, ζ), table_load(base, d₁ + d₂), acc)
    acc = muladd_interpolant(ϕ₈(ξ, η, ζ), table_load(base, d₁ + d₂ + d₃), acc)
    return acc
end

# Stream weights and constant-folded offsets one pair at a time to reduce GPU register pressure.
@inline function interpolate_4d_at_base(data, b, d₁, d₂, d₃, d₄, ξ, η, ζ, θ)
    base = table_base(data, b)

    w = ϕ₁(ξ, η, ζ)
    acc = scale_interpolant(w * (1 - θ), table_load(base, Int32(0)))
    acc = muladd_interpolant(w * θ, table_load(base, d₄), acc)

    w = ϕ₂(ξ, η, ζ)
    acc = muladd_interpolant(w * (1 - θ), table_load(base, d₃), acc)
    acc = muladd_interpolant(w * θ, table_load(base, d₃ + d₄), acc)

    w = ϕ₃(ξ, η, ζ)
    acc = muladd_interpolant(w * (1 - θ), table_load(base, d₂), acc)
    acc = muladd_interpolant(w * θ, table_load(base, d₂ + d₄), acc)

    w = ϕ₄(ξ, η, ζ)
    acc = muladd_interpolant(w * (1 - θ), table_load(base, d₂ + d₃), acc)
    acc = muladd_interpolant(w * θ, table_load(base, d₂ + d₃ + d₄), acc)

    w = ϕ₅(ξ, η, ζ)
    acc = muladd_interpolant(w * (1 - θ), table_load(base, d₁), acc)
    acc = muladd_interpolant(w * θ, table_load(base, d₁ + d₄), acc)

    w = ϕ₆(ξ, η, ζ)
    acc = muladd_interpolant(w * (1 - θ), table_load(base, d₁ + d₃), acc)
    acc = muladd_interpolant(w * θ, table_load(base, d₁ + d₃ + d₄), acc)

    w = ϕ₇(ξ, η, ζ)
    acc = muladd_interpolant(w * (1 - θ), table_load(base, d₁ + d₂), acc)
    acc = muladd_interpolant(w * θ, table_load(base, d₁ + d₂ + d₄), acc)

    w = ϕ₈(ξ, η, ζ)
    acc = muladd_interpolant(w * (1 - θ), table_load(base, d₁ + d₂ + d₃), acc)
    acc = muladd_interpolant(w * θ, table_load(base, d₁ + d₂ + d₃ + d₄), acc)

    return acc
end

@inline function _interpolate(data, p::PreparedInterpolation{4})
    d₁, d₂, d₃, d₄ = table_strides(size(data))
    return interpolate_4d_at_base(data, p.base, d₁, d₂, d₃, d₄, p.fractions...)
end

# Not inlined to keep 5D LLVM IR small.
function interpolate_5d_slice(data, b, ξ, η, ζ, θ)
    d₁, d₂, d₃, d₄, _ = table_strides(size(data))
    return interpolate_4d_at_base(data, b, d₁, d₂, d₃, d₄, ξ, η, ζ, θ)
end

@inline function _interpolate(data, p::PreparedInterpolation{5})
    _, _, _, _, d₅ = table_strides(size(data))
    ξ, η, ζ, θ, ψ = p.fractions
    v⁻ = interpolate_5d_slice(data, p.base, ξ, η, ζ, θ)
    v⁺ = interpolate_5d_slice(data, p.base + d₅, ξ, η, ζ, θ)
    return muladd_interpolant(ψ, v⁺, scale_interpolant(1 - ψ, v⁻))
end
