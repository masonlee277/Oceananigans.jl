"""
Abstract supertype grouping configuration options for `newton_div`.
Use one of the concrete subtypes as the first argument to `newton_div`
to select the implementation.
"""
abstract type NewtonDivConfig end

"""
Configuration selecting regular, full-precision division.
"""
struct NormalDivision <: NewtonDivConfig end

"""
Configuration selecting approximate division via one Newton iteration.
The reciprocal `1/b` is first evaluated in a lower-precision type `FT`
to obtain a fast initial guess, then refined with a single Newton step
in the original precision.
"""
struct ConvertingDivision{FT} <: NewtonDivConfig end

"""
Configuration selecting a backend-optimized implementation of approximate division.
The actual algorithm may differ across CPU and different GPU backends.
"""
struct BackendOptimizedDivision <: NewtonDivConfig end

"""
    newton_div(::Type{T}, a, b)

Compute an approximate division `a/b` using a method specified by selector type `T`.
"""
function newton_div end

@inline function newton_div(::Type{ConvertingDivision{inv_FT}}, a, b::FT) where {inv_FT, FT}
    # Low precision division:
    b_low = convert(inv_FT, b)
    inv_b = Base.FastMath.inv_fast(b_low)

    # compute x = a / b using the low-precision approximation for 1/b
    x = a * convert(FT, inv_b)

    # Improve the approximation with a single Newton iteration: x += (a – x*b) / b
    x = fma(fma(x, -b, a), inv_b, x)

    return x
end

# Case of matching precisions
@inline newton_div(::Type{ConvertingDivision{FT}}, a, b::FT) where FT = a * Base.FastMath.inv_fast(b)

# Exact division if requested
@inline newton_div(::Type{NormalDivision}, a, b) = a / b

# Backend-optimized on CPU uses fast division
# Since both f32 and f64 divisions are generally implemented in hardware,
# the latencies are comparable.
@inline newton_div(::Type{BackendOptimizedDivision}, a, b) = Base.FastMath.div_fast(a, b)

#####
##### Functions that are only about right, for questions with a margin
#####

"""
    approximate_log2(x)
    approximate_exp2(x)
    approximate_inverse(x)

`log2(x)`, `exp2(x)` and `1 / x` to about six digits in Float32, for numbers far from the smallest and the largest ones. On an
NVIDIA GPU each is a single instruction, which takes subnormal numbers for zero. Ask with them whether something is
surely larger or smaller than something else, and compute with the exact functions where it isn't sure.
"""
@inline approximate_log2(x) = Base.FastMath.log2_fast(x)
@inline approximate_exp2(x) = Base.FastMath.exp2_fast(x)
@inline approximate_inverse(x) = Base.FastMath.inv_fast(x)

@doc (@doc approximate_log2) approximate_exp2
@doc (@doc approximate_log2) approximate_inverse
