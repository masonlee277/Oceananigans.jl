#####
##### Exact quotients without a branch, for divisors that have been checked
#####
##### A compiler's exact division guards each quotient with a branch. In a long loop these branches keep the assembler from loading and
##### computing in a better order. The steps here have none. `exact_quotient(a, b, reciprocal(b))` returns `a / b`, and whether that may have
##### another last bit. It has the bits of the division if `reciprocal_is_exact(b)` and the quotient is finite. If `a / b` is finite and
##### `abs(a) < 2^63`, so is the quotient.
#####
##### `AlwaysExact()` repairs the one rare case, a quotient exactly between two subnormal numbers, and corrects each reciprocal twice.
##### `ExactOrDoubtful()` only says that it is this case, and corrects once where that is enough: fewer steps for whoever can divide again.
#####

struct AlwaysExact end
struct ExactOrDoubtful end

"`x * y`, rounded, which no compiler fuses with a sum that it goes into."
@inline rounded_product(x, y) = x * y

# (a GPU has an instruction for a first guess)
@inline approximate_reciprocal(b::Float32) = 1 / b

# Whether one correction of the chip's guess gives the nearest number, for each of the 2^23 mantissas. Only where that was tested
@inline one_correction_is_enough() = false

@inline correct_reciprocal(y, b) = fma(fma(-b, y, 1f0), y, y)

@inline reciprocal(b::Float32, ::AlwaysExact = AlwaysExact()) = correct_reciprocal(correct_reciprocal(approximate_reciprocal(b), b), b)

@inline function reciprocal(b::Float32, ::ExactOrDoubtful)
    y = correct_reciprocal(approximate_reciprocal(b), b)
    return one_correction_is_enough() ? y : correct_reciprocal(y, b)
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
    exact_quotient(a, b, y, steps = AlwaysExact())

`a / b` from `y = reciprocal(b, steps)`, and whether its last bit may be another one. See [`reciprocal_is_exact`](@ref).
"""
@inline function exact_quotient(a::Float32, b::Float32, y::Float32, steps = AlwaysExact())
    q = a * y
    r = fma(b * 2f0^64, q, -(a * 2f0^64))      # the remainder, times 2^64
    between = abs(r) == b * 2f0^-86            # exactly between two subnormal numbers, where `y` isn't exact enough
    return correct_quotient(steps, q, r, -y * 2f0^-64, between)
end

@inline correct_quotient(::ExactOrDoubtful, q, r, y, between) = fma(y, r, q), between

# Half of the smallest number, added in the right direction, rounds as a division does
@inline correct_quotient(::AlwaysExact, q, r, y, between) =
    fma(ifelse(between, 2f0^-75, y), ifelse(between, copysign(2f0^-75, -r), r), q), false
