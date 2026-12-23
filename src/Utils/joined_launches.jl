#####
##### Several kernels in one launch
#####
##### A thread of the joined kernel does what the threads of all launches do for its cell, in their order. It loads an
##### array that several kernels read once, and what one kernel stores for the next one stays in a register. That gives
##### the same results if no thread reads what another thread of the joined launch writes. The device's compiler has to
##### prove this for the code it makes (see `joins_launches`). Where it can't, each kernel is launched by itself.
#####

"""
$(TYPEDSIGNATURES)

Whether the compiler for `arch` refuses a joined kernel in which a thread might read what another thread writes.
It has to look for the notes that the device methods of `note_position`, `note_other_cell` and `note_stored` leave
in the code, and to throw an error for which [`refused_to_join`](@ref) is `true`.
"""
joins_launches(arch) = false
refused_to_join(arch, err) = false

# The number of a thread's cell in the launch; an access to a cell that belongs to another thread;
# and whether the thread has stored to an array, which has to be known without running the kernel
@inline note_position(position::Int32) = nothing
@inline note_other_cell() = nothing
@inline note_stored(stored::Bool) = nothing

# The type that `T` has on the device, for types that carry more to the launch
device_type(arch, T) = T

# An array that nobody reads after the launch. What a thread stores to its cell stays in a register. Before the
# first store, a thread sees the array as it was before the launch, and afterwards only its own cell. A thread
# that leaves out a kernel can't know what the others have stored (`isolated`), and only sees its own cell.
mutable struct UnstoredArray{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    before :: A
    cell :: NTuple{N, Int}
    isolated :: Bool
    value :: T
    stored :: Bool

    UnstoredArray(before::A, cell::NTuple{N, Int}, isolated) where {T, N, A <: AbstractArray{T, N}} =
        new{T, N, A}(before, cell, isolated, zero(T), false)
end

Base.size(a::UnstoredArray) = size(a.before)
Base.axes(a::UnstoredArray) = axes(a.before)

@inline is_own_cell(a::UnstoredArray{T, N}, i::NTuple{N, Integer}) where {T, N} = reduce(&, map(==, i, a.cell))

Base.@propagate_inbounds function Base.getindex(a::UnstoredArray{T, N}, i::Vararg{Integer, N}) where {T, N}
    (a.stored | a.isolated) && !is_own_cell(a, i) && note_other_cell()
    return a.stored ? a.value : a.before[i...]
end

@inline function Base.setindex!(a::UnstoredArray{T, N}, value, i::Vararg{Integer, N}) where {T, N}
    is_own_cell(a, i) || note_other_cell()
    a.value = value
    a.stored = true
    return a
end

#####
##### The arguments of all kernels as one tuple, which holds each array once
#####

# How a kernel puts an argument together: the number of a value in the tuple, a constant, or the fields of a struct
struct FromFields{T, L} end
struct FromConstant{X} end

holds_pointer(::Type{T}) where T =
    T <: Ptr || T <: Core.LLVMPtr || T isa DataType && isbitstype(T) && any(holds_pointer, fieldtypes(T))

# An array, or a struct that isn't one and has a pointer of its own
is_memory(::Type{T}) where T = holds_pointer(T) && (T <: AbstractArray || any(F -> F <: Union{Ptr, Core.LLVMPtr}, fieldtypes(T)))

# `known` compares by identity. Numbers get a place each: they can be equal by chance, and not at the next launch.
function gather!(values, known::IdDict, arch, x::T) where T
    Base.issingletontype(T) && return FromConstant{x}()
    holds_pointer(T) || return (push!(values, x); length(values))
    return get!(known, x) do
        is_memory(T) && return (push!(values, x); length(values))
        FromFields{device_type(arch, T), ntuple(n -> gather!(values, known, arch, getfield(x, n)), fieldcount(T))}()
    end
end

gather!(values, known::IdDict, arch, x::Union{Type, Symbol}) = FromConstant{x}()

place_of(n::Int, tuple) = :($tuple[$n])
place_of(::FromConstant{X}, tuple) where X = QuoteNode(X)

function place_of(::FromFields{T, L}, tuple) where {T, L}
    fields = [place_of(l, tuple) for l in L]
    T <: Tuple && return Expr(:tuple, fields...)
    T <: NamedTuple && return :(NamedTuple{$(QuoteNode(fieldnames(T)))}($(Expr(:tuple, fields...))))
    return Expr(:new, T, fields...)
end

# Whether an array of the tuple can be exchanged for one of another type wherever it is
is_exchangeable(l, n) = true
is_exchangeable(::FromFields{T, L}, n) where {T, L} = T <: Union{Tuple, NamedTuple} ? all(l -> is_exchangeable(l, n), L) : !holds(FromFields{T, L}(), n)
holds(l, n) = l === n
holds(::FromFields{T, L}, n) where {T, L} = any(l -> holds(l, n), L)

#####
##### The joined kernel
#####

# `F`: the kernel functions. `L`: where each one finds its arguments. `S`: the size of each launch. `U`: which values are unstored arrays
struct JoinedKernels{F, L, S, U} end

# KernelAbstractions asks which arguments are never written
(::JoinedKernels)(::KA.ConstArgs, values) = nothing

@generated function (::JoinedKernels{F, L, S, U})(context, values) where {F, L, S, U}
    shared = map(min, S...)
    calls = [:($(f.instance)(context, $(map(l -> place_of(l, :arguments), layout)...))) for (f, layout) in zip(F.parameters, L)]
    whether_stored = [:(note_stored(arguments[$n].stored)) for n in U]
    behind = [Expr(:block, whether_stored..., call) for call in calls]

    arguments = [n in U ? :(UnstoredArray(values[$n], index, isolated)) : :(values[$n]) for n in 1:fieldcount(values)]
    extent = map(max, S...)

    # The cells of some launches only get code of their own, so that the code for all others has no branches in between
    beyond = [:(all(map(<=, index, $(S[n]))) && $(behind[n])) for n in eachindex(calls) if S[n] != shared]
    body = :(let isolated = false, arguments = ($(arguments...),); $(behind...); end)
    isempty(beyond) || (body = :(all(map(<=, index, $shared)) ? $body : let isolated = true, arguments = ($(arguments...),); $(beyond...); end))

    return quote
        Base.@_inline_meta
        index = KA.__index_Global_NTuple(context)
        note_position(linear_position(index, $extent))
        $body
        return nothing
    end
end

@inline linear_position(index::NTuple{N, Int}, extent) where N =
    (N == 1 ? index[1] : index[1] + extent[1] * linear_position(Base.tail(index), Base.tail(extent))) % Int32

# The kernels that the compiler refused to join, by type
const REFUSED_JOINS = Set{DataType}()
const REFUSED_JOINS_LOCK = ReentrantLock()

last_indices(worksize::StaticSize) = map(range -> Int(last(range)), NDIteration.get(worksize))
first_indices(worksize::StaticSize) = map(range -> range isa Integer ? 1 : Int(first(range)), NDIteration.get(worksize))

# The configured kernel and its device arguments, as `launch!` launches them
function configured_launch(arch, grid, workspec, kernel!, kernel_args...)
    workspec = possibly_load_active_cells_map(grid, workspec isa Symbol ? Val(workspec) : workspec, false)
    loop!, worksize = configure_kernel(arch, grid, workspec, kernel!)
    device_args = Architectures.convert_to_device(arch, kernel_args)
    return loop!, worksize, map(arg -> specialize_for_launch(arg, workgroupsize(loop!), worksize), device_args)
end

function join_launches(arch, grid, launches, unread)
    configured = map(launch -> configured_launch(arch, grid, launch...), launches)
    loops, worksizes = map(first, configured), map(launch -> launch[2], configured)

    all(worksize -> worksize isa StaticSize, worksizes) && allequal(map(first_indices, worksizes)) || return nothing
    allequal(map(loop! -> (loop!.backend, workgroupsize(loop!)), loops)) && workgroupsize(first(loops)) <: StaticSize || return nothing
    sizes = map(last_indices, worksizes)
    all(>(0), minimum(map(minimum, sizes))) || return nothing
    largest = findfirst(==(map(max, sizes...)), sizes)
    isnothing(largest) && return nothing

    values, known = Any[], IdDict{Any, Any}()
    layouts = map(((_, _, args),) -> map(arg -> gather!(values, known, arch, arg), args), configured)
    places = filter(!isnothing, map(array -> get(known, array, nothing), Architectures.convert_to_device(arch, Tuple(unread))))
    all(n -> n isa Int && ndims(values[n]) == length(first(sizes)) && all(layout -> all(l -> is_exchangeable(l, n), layout), layouts), places) || return nothing

    functions = Tuple{map(loop! -> typeof(loop!.f), loops)...}
    return similar(loops[largest], JoinedKernels{functions, layouts, sizes, places}()), Tuple(values)
end

function launches_joined!(arch, grid, launches, unread)
    joined = join_launches(arch, grid, launches, unread)
    isnothing(joined) && return false
    loop!, values = joined
    K = typeof(loop!.f)
    (@lock REFUSED_JOINS_LOCK K in REFUSED_JOINS) && return false
    try
        loop!(values)
    catch err
        refused_to_join(arch, err) || rethrow()
        @debug "Launching the kernels one after the other" err
        @lock REFUSED_JOINS_LOCK push!(REFUSED_JOINS, K)
        return false
    end
    return true
end

# Tests set this to `true` to find out who reads the fields in `unread` after all: they are full of NaN then
const SPOIL_UNREAD = Ref(false)

spoil!(field) = (Oceananigans.Fields.interior(field) .= convert(eltype(field), NaN); nothing)

"""
$(SIGNATURES)

Launch several kernels, each given as a tuple `(workspec, kernel!, arguments...)` with what [`launch!`](@ref) takes
behind `arch` and `grid`. The results are those of launching them in this order. Where the compiler for `arch` can prove
that this doesn't change anything, all of them are one launch, which loads an array that several kernels read once.

The values of the fields in `unread` are undefined afterwards: a joined launch doesn't store them.

```jldoctest
using Oceananigans
using Oceananigans.Utils: launch_together!
using KernelAbstractions: @kernel, @index

@kernel function _double!(b, a)
    i, j, k = @index(Global, NTuple)
    @inbounds b[i, j, k] = 2 * a[i, j, k]
end

grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1))
a, b, c = CenterField(grid), CenterField(grid), CenterField(grid)
set!(a, 1)

launch_together!(CPU(), grid, (:xyz, _double!, b, a), (:xyz, _double!, c, b))
c[1, 1, 1]

# output
4.0
```
"""
function launch_together!(arch, grid, launches::Vararg{Tuple, N}; unread = ()) where N
    joined = joins_launches(arch) && AUTOTUNE_MODE[] === :off &&
             GC.@preserve launches unread Base.inferencebarrier(launches_joined!)(arch, grid, launches, unread)::Bool
    joined || map(launch -> (launch!(arch, grid, launch...); nothing), launches)
    SPOIL_UNREAD[] && map(spoil!, unread)
    return nothing
end
