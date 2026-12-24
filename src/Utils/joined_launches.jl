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
# first store, a thread sees the array as it was before the launch, and afterwards only its own cell.
mutable struct UnstoredArray{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    before :: A
    cell :: NTuple{N, Int}
    value :: T
    stored :: Bool

    UnstoredArray(before::A, cell::NTuple{N, Int}) where {T, N, A <: AbstractArray{T, N}} =
        new{T, N, A}(before, cell, zero(T), false)
end

Base.size(a::UnstoredArray) = size(a.before)
Base.axes(a::UnstoredArray) = axes(a.before)

@inline is_own_cell(a::UnstoredArray{T, N}, i::NTuple{N, Integer}) where {T, N} = reduce(&, map(==, i, a.cell))

Base.@propagate_inbounds function Base.getindex(a::UnstoredArray{T, N}, i::Vararg{Integer, N}) where {T, N}
    a.stored && !is_own_cell(a, i) && note_other_cell()
    return a.stored ? a.value : a.before[i...]
end

@inline function Base.setindex!(a::UnstoredArray{T, N}, value, i::Vararg{Integer, N}) where {T, N}
    is_own_cell(a, i) || note_other_cell()
    a.value = as_from_memory(convert(T, value))
    a.stored = true
    return a
end

# A value as it is after it was stored and loaded: each number in it has been rounded. If a sum in the next kernel could
# see that the number is a product, the compiler would fuse the two and round only once (`fuse_products!` of GPUCompiler),
# and the joined kernel would have other bits than the separate ones. No instruction is left of this.
@inline as_from_memory(x::T) where T <: Base.IEEEFloat = reinterpret(T, reinterpret(Base.uinttype(T), x))

@generated function as_from_memory(x::T) where T
    isbitstype(T) && fieldcount(T) > 0 || return :x
    fields = [:(as_from_memory(getfield(x, $n))) for n in 1:fieldcount(T)]
    return Expr(:block, Expr(:meta, :inline), T <: Tuple ? Expr(:tuple, fields...) : Expr(:new, T, fields...))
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
    takes_any_array(T) && return :($(Base.typename(T).wrapper)($(fields...)))
    return Expr(:new, T, fields...)
end

# Structs that hold arrays of any type, and are made from their fields. So a joined kernel can put an unstored array into them.
takes_any_array(::Type) = false

# Whether an array of the tuple can be exchanged for one of another type wherever it is
is_exchangeable(l, n) = true
is_exchangeable(::FromFields{T, L}, n) where {T, L} = T <: Union{Tuple, NamedTuple} || takes_any_array(T) ? all(l -> is_exchangeable(l, n), L) : !holds(FromFields{T, L}(), n)
holds(l, n) = l === n
holds(::FromFields{T, L}, n) where {T, L} = any(l -> holds(l, n), L)

#####
##### The joined kernel
#####

# One of the kernels. `F`: its function. `L`: where it finds its arguments
struct JoinedKernel{F, L} end

@generated (::JoinedKernel{F, L})(context, arguments) where {F, L} = quote
    Base.@_inline_meta
    $(F.instance)(context, $(map(l -> place_of(l, :arguments), L)...))
end

# `K`: the kernels. `A`: the accuracy of each one's divisions (`join_backends`). `S`: the last indices of the launch. `U`: which values are unstored arrays
struct JoinedKernels{K, A, S, U} end

# KernelAbstractions asks which arguments are never written
(::JoinedKernels)(::KA.ConstArgs, values) = nothing

@generated function (::JoinedKernels{K, A, S, U})(context, values) where {K, A, S, U}
    arguments = [n in U ? :(UnstoredArray(values[$n], index)) : :(values[$n]) for n in 1:fieldcount(values)]
    whether_stored = [:(note_stored(arguments[$n].stored)) for n in U]
    calls = [:(with_accuracy($(kernel.instance), $accuracy, context, arguments)) for (kernel, accuracy) in zip(K.parameters, A)]

    return quote
        Base.@_inline_meta
        index = KA.__index_Global_NTuple(context)
        note_position(linear_position(index, $S))
        arguments = ($(arguments...),)
        $([Expr(:block, whether_stored..., call) for call in calls]...)
        return nothing
    end
end

@inline linear_position(index::NTuple{N, Int}, extent) where N =
    (N == 1 ? index[1] : index[1] + extent[1] * linear_position(Base.tail(index), Base.tail(extent))) % Int32

# The kernels that the compiler refused to join, by type, and why
const REFUSED_JOINS = Dict{DataType, String}()
const REFUSED_JOINS_LOCK = ReentrantLock()

# The names of the kernels that asked to be one, with the reason if they aren't, and with "" if they are
const JOINS = Set{Tuple{Vector{Symbol}, String}}()

function note_join(launches, reason)
    names = Symbol[Symbol(last(split(string(launch[2]), '.'))) for launch in launches]
    @lock REFUSED_JOINS_LOCK push!(JOINS, (names, reason))
    return isempty(reason)
end

"""
    report_joins(io = stdout)

Print how many kinds of launches have asked [`launch_together!`](@ref) to be one, how many of them are, and why the others aren't. Launches
that aren't joined have the same results and only take longer, so nothing else tells.
"""
function report_joins(io::IO = stdout)
    joins = @lock REFUSED_JOINS_LOCK sort!(collect(JOINS))
    print(io, count(isempty ∘ last, joins), " of ", length(joins), " kinds of launches that asked for it are joined")
    for (kernels, reason) in joins
        isempty(reason) || print(io, "\n  NOT joined: ", join(kernels, " + "), ": ", reason)
    end
    println(io)
    return nothing
end

index_ranges(worksize::StaticSize) = map(range -> range isa Integer ? (1:Int(range)) : (Int(first(range)):Int(last(range))), NDIteration.get(worksize))

# The configured kernel and its device arguments, as `launch!` launches them
function configured_launch(arch, grid, workgroup, workspec, kernel!, kernel_args...)
    workspec = possibly_load_active_cells_map(grid, workspec isa Symbol ? Val(workspec) : workspec, false)
    loop!, worksize = configure_kernel(arch, grid, workspec, kernel!; workgroup)
    device_args = Architectures.convert_to_device(arch, kernel_args)
    return loop!, worksize, map(arg -> specialize_for_launch(arg, workgroupsize(loop!), worksize), device_args)
end

# The joined kernel, its arguments and its size, or why there is none
function join_launches(arch, grid, launches, unread; maxregs = nothing, workgroup = nothing)
    configured = map(launch -> configured_launch(arch, grid, workgroup, launch...), launches)
    loops, worksizes = map(first, configured), map(launch -> launch[2], configured)

    all(worksize -> worksize isa StaticSize, worksizes) && allequal(map(index_ranges, worksizes)) || return "they are for other cells"
    allequal(map(workgroupsize, loops)) && workgroupsize(first(loops)) <: StaticSize || return "their groups have other shapes"
    joined = join_backends(map(loop! -> loop!.backend, loops)...)
    isnothing(joined) && return "their compiler options don't go together"
    backend, accuracies = joined
    isnothing(maxregs) || (backend = with_kernel_hints(backend; maxregs))
    ranges = index_ranges(first(worksizes))
    any(isempty, ranges) && return "they have no cells"

    values, known = Any[], IdDict{Any, Any}()
    layouts = map(((_, _, args),) -> map(arg -> gather!(values, known, arch, arg), args), configured)
    places = filter(!isnothing, map(array -> get(known, array, nothing), Architectures.convert_to_device(arch, Tuple(unread))))
    all(n -> n isa Int && ndims(values[n]) == length(ranges) && all(layout -> all(l -> is_exchangeable(l, n), layout), layouts), places) || return "an array that nobody reads afterwards is within something else"

    kernels = Tuple{map((loop!, layout) -> JoinedKernel{typeof(loop!.f), layout}, loops, layouts)...}
    f = JoinedKernels{kernels, accuracies, map(last, ranges), places}()
    return KA.Kernel{typeof(backend), workgroupsize(first(loops)), KA.ndrange(first(loops)), typeof(f)}(backend, f), Tuple(values), first(worksizes)
end

function launches_joined!(arch, grid, launches, unread, maxregs, workgroup = nothing)
    joined = join_launches(arch, grid, launches, unread; maxregs, workgroup)
    joined isa String && return note_join(launches, joined)
    loop!, values, worksize = joined
    K = typeof(loop!.f)
    refused = @lock REFUSED_JOINS_LOCK get(REFUSED_JOINS, K, nothing)
    isnothing(refused) || return note_join(launches, refused)
    try
        # (kernels that ask for no shape of their groups may get another one)
        loop! = isnothing(workgroup) ? choose_group_rows(loop!, worksize, (values,), Returns(nothing)) : loop!
        loop!(values)
    catch err
        refused_to_join(arch, err) || rethrow()
        @debug "Launching the kernels one after the other" err
        reason = first(sprint(showerror, err), 300)
        @lock REFUSED_JOINS_LOCK REFUSED_JOINS[K] = reason
        return note_join(launches, reason)
    end
    return note_join(launches, "")
end

# Tests set this to `true` to find out who reads the fields in `unread` after all: they are full of NaN then
const SPOIL_UNREAD = Ref(false)

spoil!(field) = (Oceananigans.Fields.interior(field) .= convert(eltype(field), NaN); nothing)

"""
$(SIGNATURES)

Launch several kernels, each given as a tuple `(workspec, kernel!, arguments...)` with what [`launch!`](@ref) takes
behind `arch` and `grid`. The results are those of launching them in this order. Where the compiler for `arch` can prove
that this doesn't change anything, all of them are one launch, which loads an array that several kernels read once.

The values of the fields in `unread` are undefined afterwards: a joined launch doesn't store them. `maxregs` limits the registers
of a thread of the joined kernel, see [`launch!`](@ref). Kernels that are launched one by one keep their own limits.
`workgroup` is the shape of the groups, joined or not, as in [`launch!`](@ref).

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
function launch_together!(arch, grid, launches::Vararg{Tuple, N}; unread = (), maxregs = nothing, workgroup = nothing) where N
    joined = joins_launches(arch) && AUTOTUNE_MODE[] === :off &&
             GC.@preserve launches unread Base.inferencebarrier(launches_joined!)(arch, grid, launches, unread, maxregs, workgroup)::Bool
    joined || map(launch -> (launch!(arch, grid, launch...; workgroup); nothing), launches)
    SPOIL_UNREAD[] && map(spoil!, unread)
    return nothing
end
