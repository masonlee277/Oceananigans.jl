#####
##### Arrays that reach a kernel more than once
#####

"""
    ArraysOnce(x)

Argument of a kernel for an `x` in which some arrays are the same one, for example the diffusivity of several tracers. Each of them reaches the
kernel as a pointer of its own. So the compiler loads from each of them, and repeats what is computed from the numbers. The type of an
`ArraysOnce` says which arrays are the same, and in the kernel, [`each_array_once`](@ref) returns `x` with one pointer for them.
"""
struct ArraysOnce{Same, X}
    x :: X
end

ArraysOnce(x) = ArraysOnce{nothing, typeof(x)}(x)

# Only the arrays that a kernel gets can be compared: a conversion may drop or replace those of the host
function Adapt.adapt_structure(to, once::ArraysOnce)
    x = Adapt.adapt(to, once.x)
    arrays = innermost_arrays(x)
    same = Tuple(findfirst(b -> b === a, arrays) for a in arrays)
    return ArraysOnce{same, typeof(x)}(x)
end

is_innermost_array(T) = T <: AbstractArray && !any(F -> F <: AbstractArray, fieldtypes(T))
has_arrays(T) = is_innermost_array(T) || any(has_arrays, fieldtypes(T))

function innermost_arrays(x)
    is_innermost_array(typeof(x)) && return Any[x]
    has_arrays(typeof(x)) || return Any[]
    return reduce(vcat, [innermost_arrays(getfield(x, n)) for n = 1:nfields(x)])
end

# The expressions for the arrays in `x` of type `T`, in the order of `innermost_arrays`
function array_expressions(T, x)
    is_innermost_array(T) && return Any[x]
    has_arrays(T) || return Any[]
    return reduce(vcat, [array_expressions(fieldtype(T, n), :(getfield($x, $n))) for n = 1:fieldcount(T)])
end

# The expression for `x` with the expressions `arrays`, one after the other, in the place of its own arrays
function with_arrays!(arrays, T, x)
    is_innermost_array(T) && return popfirst!(arrays)
    has_arrays(T) || return x
    fields = [with_arrays!(arrays, fieldtype(T, n), :(getfield($x, $n))) for n = 1:fieldcount(T)]
    return T <: Tuple ? Expr(:tuple, fields...) : Expr(:new, T, fields...)
end

"""
    each_array_once(once::ArraysOnce)

Return the `x` of `once`, with the first of those arrays that are the same one in the place of all of them.
"""
each_array_once(once::ArraysOnce{nothing}) = once.x # nothing has converted it for a processor

@generated function each_array_once(once::ArraysOnce{same, T}) where {same, T}
    x = :(getfield(once, 1))
    arrays = array_expressions(T, x)[collect(Int, same)]
    return :($(Expr(:meta, :inline)); $(with_arrays!(arrays, T, x)))
end
