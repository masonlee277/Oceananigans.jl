using Adapt
using DocStringExtensions: TYPEDFIELDS
using KernelAbstractions: @index, @kernel
using KernelInterface: KernelInterface

using Oceananigans.Architectures: CPU, device, on_architecture

"""
    $(TYPEDFIELDS)

A wrapper around a callable that precomputes values in an N-dimensional lookup table
for fast interpolation. Supports 1D (linear), 2D (bilinear), 3D (trilinear),
4D (quadrilinear), and 5D (quintilinear) interpolation.
"""
struct TabulatedFunction{N, F, T, R, D}
    func :: F
    table :: T
    range :: R
    inverse_Δ :: D
end

# Type aliases for dispatch
const TabulatedFunction1D = TabulatedFunction{1}
const TabulatedFunction2D = TabulatedFunction{2}
const TabulatedFunction3D = TabulatedFunction{3}
const TabulatedFunction4D = TabulatedFunction{4}
const TabulatedFunction5D = TabulatedFunction{5}

#####
##### Dimensionality detection and normalization
#####

# Normalize range to tuple-of-tuples format (internal representation)
_normalize_range(range::Tuple{<:Number, <:Number}) = (range,)
_normalize_range(range::Tuple{<:Tuple, <:Tuple}) = range
_normalize_range(range::Tuple{<:Tuple, <:Tuple, <:Tuple}) = range
_normalize_range(range::Tuple{<:Tuple, <:Tuple, <:Tuple, <:Tuple}) = range
_normalize_range(range::Tuple{<:Tuple, <:Tuple, <:Tuple, <:Tuple, <:Tuple}) = range

# Normalize points to tuple format
_normalize_points(points::Integer, ::Val{N}) where N = ntuple(_ -> points, Val(N))
_normalize_points(points::NTuple{N, <:Integer}, ::Val{N}) where N = points

wrap_table(table::AbstractArray{<:Any, N}) where N = StaticStridesOffsetArray(table, ntuple(_ -> 0, Val(N))...)
wrap_table(table::StaticStridesOffsetArray) = table

table_element_type(::Real, FT) = FT
table_element_type(t::Tuple, FT) = NTuple{length(t), FT}
table_element_type(nt::NamedTuple{names}, FT) where names = NamedTuple{names, NTuple{length(names), FT}}

table_float_type(::Type{T}) where T <: Real = float(T)
table_float_type(::Type{T}) where T <: Union{Tuple, NamedTuple} = float(promote_type(fieldtypes(T)...))

has_float_type(::Type{T}, ::Type{FT}) where {T, FT} = T === FT || T <: NTuple{<:Any, FT} || T <: NamedTuple{<:Any, <:NTuple{<:Any, FT}}

convert_table_element(x::Real, ::Type{FT}) where FT = convert(FT, x)
convert_table_element(x::Union{Tuple, NamedTuple}, ::Type{FT}) where FT = map(v -> convert(FT, v), x)

function tabulated_axes(normalized_range, points, FT)
    any(≤(0), points) && throw(ArgumentError("TabulatedFunction requires at least 1 point per dimension, received $points"))
    converted_range = map(r -> (convert(FT, r[1]), convert(FT, r[2])), normalized_range)
    inverse_Δ = map(normalized_range, points) do r, p
        p == 1 ? zero(FT) : convert(FT, 1 / ((r[2] - r[1]) / (p - 1)))
    end
    return converted_range, inverse_Δ
end

#####
##### Constructor
#####

"""
$(TYPEDSIGNATURES)

Construct a `TabulatedFunction` by precomputing values over the specified range(s)
for fast linear, bilinear, or trilinear interpolation.

# Arguments
- `func`: Callable taking 1, 2, 3, 4, or 5 numeric arguments
- `arch`: Architecture for the lookup table (`CPU()` or `GPU()`)
- `FT`: Float type for table values

# Keyword Arguments
- `range`: For 1D: `(min, max)`. For 2D: `((x_min, x_max), (y_min, y_max))`.
           For 3D: `((x_min, x_max), (y_min, y_max), (z_min, z_max))`.
           For 4D: `((x_min, x_max), (y_min, y_max), (z_min, z_max), (w_min, w_max))`.
           For 5D: `((x₁_min, x₁_max), ..., (x₅_min, x₅_max))`.
- `points`: Number of points per dimension. Scalar (applied to all dims) or tuple.

# Examples

```jldoctest
using Oceananigans.Utils: TabulatedFunction

# 1D: Tabulate trigonometric function
f = TabulatedFunction(sin; range=(0, 2π), points=1000)
f(π/4)

# output
0.7071052539107768
```

```jldoctest
using Oceananigans.Utils: TabulatedFunction

# 2D: Tabulate a function of two variables
g(x, y) = x^2 + y^2
f = TabulatedFunction(g; range=((-1, 1), (-1, 1)), points=50)
f(0.5, 0.5)

# output
0.5006247396917951
```

```jldoctest
using Oceananigans.Utils: TabulatedFunction

# 3D: Tabulate a function of three variables
h(x, y, z) = x * y * z
f = TabulatedFunction(h; range=((0, 1), (0, 1), (0, 1)), points=(10, 10, 10))
f(0.5, 0.5, 0.5)

# output
0.125
```

```jldoctest
using Oceananigans.Utils: TabulatedFunction

# 4D: Tabulate a function of four variables
q(x, y, z, w) = x * y * z * w
f = TabulatedFunction(q; range=((0, 1), (0, 1), (0, 1), (0, 1)), points=(10, 10, 10, 10))
f(0.5, 0.5, 0.5, 0.5)

# output
0.06250000000000001
```

Values outside `range` are clamped to the nearest table boundary.
"""
function TabulatedFunction(func, arch=CPU(), FT=Oceananigans.defaults.FloatType;
                           range,
                           points = 100)

    normalized_range = _normalize_range(range)
    N = length(normalized_range)
    normalized_points = _normalize_points(points, Val(N))

    converted_range, inverse_Δ = tabulated_axes(normalized_range, normalized_points, FT)

    # Build lookup table directly on the target architecture
    table = wrap_table(build_table(arch, func, converted_range, normalized_points, inverse_Δ))

    return TabulatedFunction{N, typeof(func), typeof(table), typeof(converted_range), typeof(inverse_Δ)}(
        func, table, converted_range, inverse_Δ)
end

"""
$(SIGNATURES)

Construct a `TabulatedFunction` from a precomputed 1D–5D array `data` over `range`,
moving `data` onto `arch`. `data` may have scalar, `NTuple`, or `NamedTuple` elements.

# Examples

```jldoctest
using Oceananigans.Utils: TabulatedFunction

data = [(x, 2x) for x in range(0, 1, length=11)]
f = TabulatedFunction(data; range=(0, 1))
f(0.25)

# output
(0.25, 0.5)
```
"""
function TabulatedFunction(data::AbstractArray{T, N}, arch=CPU(), FT=table_float_type(T); range) where {T, N}
    1 ≤ N ≤ 5 || throw(ArgumentError("TabulatedFunction supports 1 to 5 dimensions, received $N"))
    normalized_range = _normalize_range(range)
    length(normalized_range) == N || throw(ArgumentError("range must have $N axes to match data, received $(length(normalized_range))"))

    converted_range, inverse_Δ = tabulated_axes(normalized_range, size(data), FT)
    converted_data = has_float_type(T, FT) ? data : map(x -> convert_table_element(x, FT), data)
    table = wrap_table(on_architecture(arch, converted_data))

    return TabulatedFunction{N, Nothing, typeof(table), typeof(converted_range), typeof(inverse_Δ)}(
        nothing, table, converted_range, inverse_Δ)
end

#####
##### Table building kernels
#####

@inline table_coordinate(lower, index, inverse_spacing) = ifelse(iszero(inverse_spacing), lower, lower + (index - 1) / inverse_spacing)

@kernel function _build_table_1d_kernel!(table, func, range, inverse_Δ)
    i = @index(Global)
    @inbounds begin
        x_min = range[1][1]
        inv_Δx = inverse_Δ[1]
        table[i] = convert(eltype(table), func(table_coordinate(x_min, i, inv_Δx)))
    end
end

@kernel function _build_table_2d_kernel!(table, func, range, inverse_Δ)
    i, j = @index(Global, NTuple)
    @inbounds begin
        x_rng, y_rng = range
        x_min, y_min = x_rng[1], y_rng[1]
        inv_Δx, inv_Δy = inverse_Δ
        table[i, j] = convert(eltype(table), func(table_coordinate(x_min, i, inv_Δx),
                                                  table_coordinate(y_min, j, inv_Δy)))
    end
end

@kernel function _build_table_3d_kernel!(table, func, range, inverse_Δ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        x_rng, y_rng, z_rng = range
        x_min, y_min, z_min = x_rng[1], y_rng[1], z_rng[1]
        inv_Δx, inv_Δy, inv_Δz = inverse_Δ
        table[i, j, k] = convert(eltype(table), func(table_coordinate(x_min, i, inv_Δx),
                                                     table_coordinate(y_min, j, inv_Δy),
                                                     table_coordinate(z_min, k, inv_Δz)))
    end
end

@kernel function _build_table_4d_kernel!(table, func, range, inverse_Δ)
    i, j, k, l = @index(Global, NTuple)
    @inbounds begin
        x_rng, y_rng, z_rng, w_rng = range
        x_min, y_min, z_min, w_min = x_rng[1], y_rng[1], z_rng[1], w_rng[1]
        inv_Δx, inv_Δy, inv_Δz, inv_Δw = inverse_Δ
        table[i, j, k, l] = convert(eltype(table), func(table_coordinate(x_min, i, inv_Δx),
                                                        table_coordinate(y_min, j, inv_Δy),
                                                        table_coordinate(z_min, k, inv_Δz),
                                                        table_coordinate(w_min, l, inv_Δw)))
    end
end

@kernel function _build_table_5d_kernel!(table, func, range, inverse_Δ)
    i, j, k, l, m = @index(Global, NTuple)
    @inbounds begin
        r₁, r₂, r₃, r₄, r₅ = range
        x₁, x₂, x₃, x₄, x₅ = r₁[1], r₂[1], r₃[1], r₄[1], r₅[1]
        d₁, d₂, d₃, d₄, d₅ = inverse_Δ
        table[i, j, k, l, m] = convert(eltype(table), func(table_coordinate(x₁, i, d₁),
                                                           table_coordinate(x₂, j, d₂),
                                                           table_coordinate(x₃, k, d₃),
                                                           table_coordinate(x₄, l, d₄),
                                                           table_coordinate(x₅, m, d₅)))
    end
end

#####
##### Table builders for each dimensionality
#####

function allocate_table(arch, func, range, points, inverse_Δ)
    FT = eltype(inverse_Δ)
    sample = func(map(first, range)...)
    E = table_element_type(sample, FT)
    return KernelInterface.allocate(device(arch), E, points...)
end

function build_table(arch, func, range::NTuple{1}, points::NTuple{1}, inverse_Δ)
    table = allocate_table(arch, func, range, points, inverse_Δ)
    kernel! = _build_table_1d_kernel!(device(arch), 256)
    kernel!(table, func, range, inverse_Δ; ndrange=points)
    return table
end

function build_table(arch, func, range::NTuple{2}, points::NTuple{2}, inverse_Δ)
    table = allocate_table(arch, func, range, points, inverse_Δ)
    kernel! = _build_table_2d_kernel!(device(arch), (16, 16))
    kernel!(table, func, range, inverse_Δ; ndrange=points)
    return table
end

function build_table(arch, func, range::NTuple{3}, points::NTuple{3}, inverse_Δ)
    table = allocate_table(arch, func, range, points, inverse_Δ)
    kernel! = _build_table_3d_kernel!(device(arch), (8, 8, 8))
    kernel!(table, func, range, inverse_Δ; ndrange=points)
    return table
end

function build_table(arch, func, range::NTuple{4}, points::NTuple{4}, inverse_Δ)
    table = allocate_table(arch, func, range, points, inverse_Δ)
    kernel! = _build_table_4d_kernel!(device(arch), (4, 4, 4, 4))
    kernel!(table, func, range, inverse_Δ; ndrange=points)
    return table
end

function build_table(arch, func, range::NTuple{5}, points::NTuple{5}, inverse_Δ)
    table = allocate_table(arch, func, range, points, inverse_Δ)
    kernel! = _build_table_5d_kernel!(device(arch), (4, 4, 4, 4, 4))
    kernel!(table, func, range, inverse_Δ; ndrange=points)
    return table
end

#####
##### Evaluation & prepared interpolation
#####

@inline function prepare_axis(coordinate, (lower, upper), inverse_spacing, length::Int32)
    clamped = clamp(coordinate, lower, upper)
    fractional = (clamped - lower) * inverse_spacing
    length == Int32(1) && return Int32(0), ifelse(isnan(coordinate), fractional, zero(fractional))
    maximum_index = length - Int32(2)
    safe_fractional = ifelse(isnan(fractional), zero(fractional), fractional)
    index = Base.unsafe_trunc(Int32, safe_fractional)
    at_upper = (coordinate >= upper) | (index > maximum_index)
    clamped_index = ifelse(at_upper, maximum_index, max(Int32(0), index))
    fraction = ifelse(at_upper, one(fractional), fractional - clamped_index)
    return clamped_index, fraction
end

"""
$(TYPEDSIGNATURES)

Precompute a [`PreparedInterpolation`](@ref) bracket for coordinates `x...` on the axes
of `f`. The returned bracket can be reused to evaluate any co-indexed
[`TabulatedFunction`](@ref) with `g(p)` without repeating clamping or index arithmetic.

# Examples

```jldoctest
using Oceananigans.Utils: TabulatedFunction, prepare_interpolation

f = TabulatedFunction(x -> x; range=(0, 1), points=11)
g = TabulatedFunction(x -> 2x; range=(0, 1), points=11)
p = prepare_interpolation(f, 0.25)
(f(p), g(p))

# output
(0.25, 0.5)
```
"""
@inline function prepare_interpolation(f::TabulatedFunction{N}, x::Vararg{Number, N}) where N
    dims = size(f.table)
    points = map(Int32, dims)
    strides = unit_strides(dims, Int32(1))
    prepared = ntuple(Val(N)) do d
        @inbounds prepare_axis(x[d], f.range[d], f.inverse_Δ[d], points[d])
    end
    indices = map(first, prepared)
    raw_fractions = map(last, prepared)
    FT = promote_type(map(typeof, raw_fractions)...)
    fractions = map(FT, raw_fractions)
    base = foldl(+, map(*, indices, strides); init=Int32(1))
    return PreparedInterpolation{N, typeof(base), FT}(base, fractions)
end

@inline (f::TabulatedFunction{N})(p::PreparedInterpolation{N}) where N = _interpolate(f.table, p)
@inline (f::TabulatedFunction{N})(x::Vararg{Number, N}) where N = _interpolate(f.table, prepare_interpolation(f, x...))

#####
##### GPU/architecture support
#####

function Architectures.on_architecture(arch, f::TabulatedFunction{N}) where N
    new_table = on_architecture(arch, f.table)
    return TabulatedFunction{N, typeof(f.func), typeof(new_table), typeof(f.range), typeof(f.inverse_Δ)}(
        f.func, new_table, f.range, f.inverse_Δ)
end

# Adapt for GPU kernels (drops the original function to avoid GPU compilation issues)
function Adapt.adapt_structure(to, f::TabulatedFunction{N}) where N
    adapted_table = Adapt.adapt(to, f.table)
    return TabulatedFunction{N, Nothing, typeof(adapted_table), typeof(f.range), typeof(f.inverse_Δ)}(
        nothing, adapted_table, f.range, f.inverse_Δ)
end

#####
##### Pretty printing
#####

function Base.summary(f::TabulatedFunction{N}) where N
    dims = N == 1 ? "$(length(f.table))" : join(size(f.table), "×")
    ranges = join(["[$(r[1]), $(r[2])]" for r in f.range], " × ")
    return "TabulatedFunction{$N} with $dims points over $ranges"
end

function Base.show(io::IO, f::TabulatedFunction)
    print(io, summary(f))
    if f.func !== nothing
        print(io, " of ", f.func)
    end
end
