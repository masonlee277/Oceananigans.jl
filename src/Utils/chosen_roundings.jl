# Operations whose rounding a kernel chooses because another kernel has it. On a GPU the compiler fuses a sum with the product that is one of
# its operands, if it can see the product. One that a kernel carries from another level, or reads from memory, it can't see, and rounds it.

"""
    rounded_product(a, b)

`a * b`, rounded before anything is added to it, also where a GPU would fuse it with a sum.
"""
@inline rounded_product(a, b) = a * b

"""
    corrected_quotient(a, d)

The quotient of a sweep whose kernel divides by a corrected reciprocal (`shared_recip = :rcp_2nr_markstein_all`), in a kernel that divides
exactly everywhere else. On a CPU both are `a / d`.
"""
@inline corrected_quotient(a, d) = a / d
