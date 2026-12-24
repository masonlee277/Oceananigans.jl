#####
##### Exact quotients without a branch, for divisors that have been checked
#####
##### A compiler's exact division guards each quotient with a branch. In a long loop these branches keep the assembler from loading and
##### computing in a better order. The steps here have none. `exact_quotient(a, b, reciprocal(b))` returns `a / b` and whether that is all
##### its bits, which is so if `reciprocal_is_exact(b)`, the quotient is finite, and it isn't exactly between two subnormal numbers. If `a / b`
##### is finite and `abs(a) < 2^63`, so is the quotient.
#####

"`x * y`, rounded, which no compiler fuses with a sum that it goes into."
@inline rounded_product(x, y) = x * y

# (a GPU has an instruction for a first guess)
@inline approximate_reciprocal(b::Float32) = 1 / b

# Whether one correction of the chip's guess gives the nearest number, for each of the 2^23 mantissas. Only where that was tested
@inline one_correction_is_enough() = false

@inline function reciprocal(b::Float32)
    y = approximate_reciprocal(b)
    y = fma(fma(-b, y, 1f0), y, y)
    return one_correction_is_enough() ? y : fma(fma(-b, y, 1f0), y, y)
end

"""
    reciprocal_is_exact(b, least = 2f0^-40)

Whether `exact_quotient(a, b, reciprocal(b))` may be used: for divisors from 2^-40 to 2^62, or from another `least` one on. False for NaN,
infinities, zeros and negative numbers.
"""
@inline function reciprocal_is_exact(b::Float32, least = 2f0^-40)
    bits, least = reinterpret(UInt32, b), reinterpret(UInt32, least)
    return (bits - least < reinterpret(UInt32, 2f0^62) - least) & (one_correction_is_enough() | (bits & 0x007fffff != 0x007fffff))
end

"""
    exact_quotient(a, b, y)

`a / b` from `y = reciprocal(b)`, and `true` if it is exactly between two subnormal numbers. Then its last bit may be another one: that is very
rare, so whoever has to know the quotient divides again. See [`reciprocal_is_exact`](@ref).
"""
@inline function exact_quotient(a::Float32, b::Float32, y::Float32)
    q = a * y
    r = fma(b * 2f0^64, q, -(a * 2f0^64))      # the remainder, times 2^64
    return fma(-y * 2f0^-64, r, q), abs(r) == b * 2f0^-86
end
