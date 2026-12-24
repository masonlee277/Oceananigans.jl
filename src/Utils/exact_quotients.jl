#####
##### Exact quotients without a branch, for divisors that have been checked
#####
##### A compiler's exact division guards each quotient with a branch. In a long loop these branches keep the assembler from loading and
##### computing in a better order. The steps here have none, and `exact_quotient(a, b, reciprocal(b))` has the bits of `a / b` if
##### `reciprocal_is_exact(b)` and the quotient is finite. If `a / b` is finite and `abs(a) < 2^63`, so is the quotient.
#####

"`x * y`, rounded, which no compiler fuses with a sum that it goes into."
@inline rounded_product(x, y) = x * y

# (a GPU has an instruction for a first guess)
@inline approximate_reciprocal(b::Float32) = 1 / b

@inline function reciprocal(b::Float32)
    y = approximate_reciprocal(b)
    y = fma(fma(-b, y, 1f0), y, y)
    return fma(fma(-b, y, 1f0), y, y)
end

# Whether two corrections of the chip's guess also give the nearest number for divisors whose 24 bits are all ones. Only where that was tested
@inline corrects_all_ones() = false

"""
    reciprocal_is_exact(b)

Whether `exact_quotient(a, b, reciprocal(b))` may be used: for divisors from 2^-40 to 2^62. False for NaN, infinities, zeros and
negative numbers.
"""
@inline function reciprocal_is_exact(b::Float32)
    bits, least = reinterpret(UInt32, b), reinterpret(UInt32, 2f0^-40)
    return (bits - least < reinterpret(UInt32, 2f0^62) - least) & (corrects_all_ones() | (bits & 0x007fffff != 0x007fffff))
end

"""
    exact_quotient(a, b, y)

`a / b` with all its bits, from `y = reciprocal(b)`, see [`reciprocal_is_exact`](@ref).
"""
@inline function exact_quotient(a::Float32, b::Float32, y::Float32)
    q = a * y
    r = fma(b * 2f0^64, q, -(a * 2f0^64))      # the remainder, times 2^64
    # Exactly between two subnormal numbers `y` isn't exact enough. Half of the smallest number, added in the right direction, rounds as a division does
    middle = abs(r) == b * 2f0^-86
    return fma(ifelse(middle, 2f0^-75, -y * 2f0^-64), ifelse(middle, copysign(2f0^-75, -r), r), q)
end
