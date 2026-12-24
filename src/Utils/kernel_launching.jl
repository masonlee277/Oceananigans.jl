#####
##### Utilities for launching kernels
#####

# Δt for kernel arguments: Metal cannot load Float64 ones. Reactant needs it unconverted,
# and overrides this in OceananigansReactantExt.
@inline kernel_time_step(arch, grid, Δt) = convert(eltype(grid), Δt)

using Adapt: Adapt
using KernelAbstractions: Kernel,
                          KernelAbstractions as KA,
                          workgroupsize, StaticSize
using KernelAbstractions.NDIteration: NDIteration, NDRange, workitems
using Oceananigans.Architectures: Architectures

import Oceananigans

struct KernelParameters{S, O} end

"""
$(TYPEDSIGNATURES)

Return parameters for kernel launching and execution that define (i) a tuple that
defines the `size` of the kernel being launched and (ii) a tuple of `offsets` that
offset loop indices. For example, `offsets = (0, 0, 0)` with `size = (N, N, N)` means
all indices loop from `1:N`. If `offsets = (1, 1, 1)`, then all indices loop from
`2:N+1`. And so on.

Example
=======

```julia
size = (8, 6, 4)
offsets = (0, 1, 2)
kp = KernelParameters(size, offsets)

# Launch a kernel with indices that range from i=1:8, j=2:7, k=3:6,
# where i, j, k are the first, second, and third index, respectively:

launch!(arch, grid, kp, kernel!, kernel_args...)
```

See [`launch!`](@ref).
"""
@inline KernelParameters(size, offsets) = KernelParameters{size, offsets}()

# If `size` and `offsets` are numbers, we convert them to tuples
KernelParameters(s::Number, o::Number) = KernelParameters(tuple(s), tuple(o))

"""
$(TYPEDSIGNATURES)

Return parameters for launching a kernel of up to three dimensions, where the
indices spanned by the kernel in each dimension are given by (range1, range2, range3).

Example
=======

```julia
kp = KernelParameters(1:4, 0:10)

# Launch a kernel with indices that range from i=1:4, j=0:10,
# where i, j are the first and second index, respectively.
launch!(arch, grid, kp, kernel!, kernel_args...)
```

See the documentation for [`launch!`](@ref).
"""
function KernelParameters(r::AbstractUnitRange)
    size = length(r)
    offset = first(r) - 1
    return KernelParameters(tuple(size), tuple(offset))
end

function KernelParameters(r1::AbstractUnitRange, r2::AbstractUnitRange)
    size = (length(r1), length(r2))
    offsets = (first(r1) - 1, first(r2) - 1)
    return KernelParameters(size, offsets)
end

function KernelParameters(r1::AbstractUnitRange, r2::AbstractUnitRange, r3::AbstractUnitRange)
    size = (length(r1), length(r2), length(r3))
    offsets = (first(r1) - 1, first(r2) - 1, first(r3) - 1)
    return KernelParameters(size, offsets)
end

# Convenience `Tuple`d constructor
KernelParameters(args::Tuple) = KernelParameters(args...)

contiguousrange(range::StaticSize{S}, offset) where S = contiguousrange(S, offset)
contiguousrange(::KernelParameters{S, O}) where {S, O} = contiguousrange(S, O)
contiguousrange(range::NTuple{N, Int}, offset::NTuple{N, Int}) where N = Tuple(1+o:r+o for (r, o) in zip(range, offset))

# Heuristic for 1-tuple, 2-tuple and 3-tuple of integers
contiguousrange(range::NTuple{1, Int}, offset::NTuple{1, Int}) = @inbounds (1+offset[1]:range[1]+offset[1], )
contiguousrange(range::NTuple{2, Int}, offset::NTuple{2, Int}) = @inbounds (1+offset[1]:range[1]+offset[1], 1+offset[2]:range[2]+offset[2])
contiguousrange(range::NTuple{3, Int}, offset::NTuple{3, Int}) = @inbounds (1+offset[1]:range[1]+offset[1], 1+offset[2]:range[2]+offset[2], 1+offset[3]:range[3]+offset[3])

flatten_reduced_dimensions(worksize, dims) = Tuple(d ∈ dims ? 1 : worksize[d] for d = 1:3)

# Heuristic for a 3-tuple of integers (our main case)
flatten_reduced_dimensions(worksize::Tuple{Int, Int, Int}, dims) =
    (1 ∈ dims ? 1 : worksize[1],
     2 ∈ dims ? 1 : worksize[2],
     3 ∈ dims ? 1 : worksize[3])

# Support for 1D
heuristic_workgroup(Wx) = min(Wx, 256)

# This supports 2D, 3D and 4D work sizes (but the 3rd and 4th dimension are discarded)
function heuristic_workgroup(Wx::Int, Wy::Int, Wz=nothing, Wt=nothing)
    if Wx == 1 && Wy == 1            # One-dimensional column models
        return (1, 1)
    elseif Wx == 1                   # Two-dimensional y-z slice models
        return (1, min(256, Wy))
    elseif Wy == 1                   # Two-dimensional x-z slice models
        return (min(256, Wx), 1)
    else                             # Three-dimensional models
        return (16, 16)
    end
end

"""
$(TYPEDSIGNATURES)

Return the workgroup for a kernel launched on the device `dev` over a grid of size `grid_size`
(with reduced dimensions flattened). On CPU, KernelAbstractions chooses the workgroup at launch.
Devices can choose another one for launches over some dimensions only, given as the third argument, like `Val(:xy)`.
"""
@inline workgroup_layout(dev, grid_size) = StaticSize(heuristic_workgroup(grid_size...))
@inline workgroup_layout(::KA.CPU, grid_size) = NDIteration.DynamicSize()
@inline workgroup_layout(dev, grid_size, workdims) = workgroup_layout(dev, grid_size)

# To be extended in the `Grids` modules for non-trivial peripheries,
# for all other cases, `periphery_offset` is zero.
periphery_offset(loc, grid, side) = 0

# Returns the default worksize given a particular grid
# defaults to the size of the grid.
@inline worksize(grid) = size(grid)

"""
$(TYPEDSIGNATURES)

Returns the `workgroup` and `worksize` for launching a kernel over `dims`
on `grid` that excludes peripheral nodes (determined from `location`).
The `workgroup` is a tuple specifying the threads per block in each
dimension. The `worksize` specifies the range of the loop in each dimension.

For more information, see: https://github.com/CliMA/Oceananigans.jl/pull/308
"""
@inline select_dims(::Val{:xyz}, x, y, z) = (x, y, z)
@inline select_dims(::Val{:xy},  x, y, z) = (x, y)
@inline select_dims(::Val{:xz},  x, y, z) = (x, z)
@inline select_dims(::Val{:yz},  x, y, z) = (y, z)

@inline function interior_work_layout(dev, grid, workdims::Val, (ℓx, ℓy, ℓz))
    Fx, Fy, Fz = worksize(grid)

    ox = periphery_offset(ℓx, grid, Val(1))
    oy = periphery_offset(ℓy, grid, Val(2))
    oz = periphery_offset(ℓz, grid, Val(3))

    Wx, Wy, Wz = (Fx-ox, Fy-oy, Fz-oz)
    launch_size = select_dims(workdims, Wx, Wy, Wz)
    workgroup = workgroup_layout(dev, (Wx, Wy, Wz), workdims)

    range = contiguousrange(launch_size, select_dims(workdims, ox, oy, oz))

    return workgroup, StaticSize(range)
end

"""
$(TYPEDSIGNATURES)

Returns the `workgroup` and `worksize` for launching a kernel over `dims`
on `grid`. The `workgroup` is a tuple specifying the threads per block in each
dimension. The `worksize` specifies the range of the loop in each dimension.

For more information, see: https://github.com/CliMA/Oceananigans.jl/pull/308
"""
@inline function work_layout(dev, grid, workdims::Val, reduced_dimensions)
    Fx, Fy, Fz = worksize(grid)
    Wx, Wy, Wz = flatten_reduced_dimensions((Fx, Fy, Fz), reduced_dimensions) # this seems to be for halo filling
    launch_size = select_dims(workdims, Wx, Wy, Wz)
    return workgroup_layout(dev, (Wx, Wy, Wz), workdims), StaticSize(launch_size)
end

@inline work_layout(dev, grid, workdims::Symbol, reduced_dimensions) = work_layout(dev, grid, Val(workdims), reduced_dimensions)
@inline interior_work_layout(dev, grid, workdims::Symbol, location) = interior_work_layout(dev, grid, Val(workdims), location)

@inline function work_layout(dev, grid, worksize::NTuple{N, Int}, reduced_dimensions) where N
    return workgroup_layout(dev, worksize), StaticSize(worksize)
end

@inline function offset_work_layout(dev, grid, ::KernelParameters{spec, offsets}, reduced_dimensions) where {spec, offsets}
    workgroup, worksize = work_layout(dev, grid, spec, reduced_dimensions)
    range = contiguousrange(worksize, offsets)
    return workgroup, StaticSize(range)
end

#####
##### Launches over halos: rows that begin where a cache line begins
#####
##### Rows of an array begin at a cache line with the first cell of the interior, so a launch over `0:Nx+1` would put
##### each group of threads across two lines: each load reads two of them, and each line is written by two groups.
##### `RowsOfLines` begins such a launch at the first line inside of its range instead. The threads past the end of a row,
##### of which the last group has enough, compute the cells in front of that line. It is the same number of groups.
#####

"""
    RowsOfLines{O, L, P}

Mapping of an `NDRange` whose rows begin at a cache line. Its indices are offset by `O`, and in the first dimension
those behind the `L`ast one are moved back by `P`, the padded length of a row.
"""
struct RowsOfLines{O, L, P} end

"""
$(TYPEDSIGNATURES)

`Val(i)` with the index `i` in the first dimension at which arrays begin a cache line on the device `dev`, or `nothing`.
"""
@inline line_start(dev) = nothing

# The mapping for a launch over `worksize` in groups of the size `workgroup`, or `nothing` if its rows begin at a line anyway
@inline rows_of_lines(::Nothing, workgroup, worksize) = nothing

@generated function rows_of_lines(::Val{start}, ::StaticSize{W}, ::StaticSize{S}) where {start, W, S}
    offsets, extents = NDIteration.offsets(S), NDIteration.extents(S)
    shift = mod(start - 1 - first(offsets), first(W))
    shift == 0 && return nothing
    last_cell, padded_row = first(offsets) + first(extents), first(W) * cld(first(extents), first(W))
    return RowsOfLines{(first(offsets) + shift, Base.tail(offsets)...), last_cell, padded_row}()
end

const NDRangeOfLines{O, L, P, N} = NDRange{N, <:Any, <:Any, <:Any, <:Any, RowsOfLines{O, L, P}}

function KA.partition(kernel::Kernel{<:Any, <:StaticSize, <:StaticSize}, rows::RowsOfLines, ingroupsize)
    iterspace, dynamic = KA.partition(kernel, nothing, ingroupsize)
    blocks, items = typeof(iterspace).parameters[2:3]
    return NDRange{ndims(iterspace), blocks, items}(iterspace.blocks, iterspace.workitems, rows), dynamic
end

KA.cartesian(::RowsOfLines) = nothing

@inline function KA.expand(ndrange::NDRangeOfLines{O, L, P, N}, groupidx::CartesianIndex{N}, idx::CartesianIndex{N}) where {O, L, P, N}
    I = map((group, item, width, offset) -> (group - 1) * width + item + offset, groupidx.I, idx.I, size(workitems(ndrange)), O)
    return CartesianIndex(ifelse(I[1] > L, I[1] - P, I[1]), Base.tail(I)...)
end

"""
$(TYPEDSIGNATURES)

Return the KernelAbstractions backend used to compile and launch `kernel!` on `arch` and `grid`.
Defaults to `Architectures.device(arch)` and can be specialized per kernel to apply
backend-specific compile hints.
"""
@inline kernel_backend(arch, grid, kernel!) = Architectures.device(arch)

const APPROXIMATE_MATH = Ref(false)
const APPROXIMATE_MATH_IS_FIXED = Ref(false)

"""
$(TYPEDSIGNATURES)

Let GPU kernels with many divisions and powers use the approximate instructions of NVIDIA GPUs: divisions within 2 ulp
for normal divisors up to 2^126 (8.5e37), other functions within about 5 ulp. By default, divisions are correctly
rounded. It is an error to change this after the first of these kernels was launched, so that all kernels of a session
have the same accuracy.
"""
function approximate_math!(approximate::Bool = true)
    approximate != APPROXIMATE_MATH[] && APPROXIMATE_MATH_IS_FIXED[] &&
        throw(ArgumentError("`approximate_math!` has to be called before the first kernel is launched"))
    name_accuracies!(approximate)
    return APPROXIMATE_MATH[] = approximate
end

# Tells the compiler of a GPU backend what the names of `Accuracy` are
name_accuracies!(approximate) = nothing

#####
##### Calculations that say how accurate their divisions are
#####

const ACCURACIES = (:exact, :approximate, :approximate_divisions, :corrected_divisions)

"""
    Accuracy{name}

How accurate the divisions, roots and powers of a calculation in GPU kernels are, wherever it is called: see [`@accuracy`](@ref).
"""
struct Accuracy{name} end

begin_accuracy(::Accuracy) = nothing
end_accuracy() = nothing

"""
    @accuracy name @kernel function kernel!(...)
    @accuracy name begin ... end

Give the calculation in a kernel, or in a part of one, an accuracy of its own on NVIDIA GPUs. `name` is

- `exact`: divisions and roots are correctly rounded;
- `approximate`: if [`approximate_math!`](@ref) was called, the approximate instructions are used, and else it is exact;
- `approximate_divisions`: the same for divisions only;
- `corrected_divisions`: divisions by the same number share its reciprocal and are corrected afterwards. The results are nearly always correctly rounded.

The accuracy belongs to the calculation and not to the kernel. A kernel can be renamed, or have several calculations with different accuracies,
and each of them still computes the same bits. What isn't in such a calculation is exact. A function is called with an accuracy by [`with_accuracy`](@ref).

```julia
@accuracy approximate @kernel function ratio!(c, a, b)
    i = @index(Global)
    @inbounds c[i] = a[i] / b[i]
end
```
"""
macro accuracy(name, calculation)
    name in ACCURACIES || throw(ArgumentError("`$name` is no accuracy. There are: $(join(ACCURACIES, ", "))"))
    begins, ends = :($begin_accuracy($(Accuracy{name}()))), :($end_accuracy())
    if Meta.isexpr(calculation, :block)
        result = gensym(:result)
        return esc(Expr(:block, begins, :($result = $(end_before_leaving(calculation, ends, true))), ends, result))
    end
    definition = Meta.isexpr(calculation, :macrocall) ? last(calculation.args) : nothing
    Meta.isexpr(definition, :function) || throw(ArgumentError("`@accuracy` takes a block or a `@kernel function`. Call other functions through `with_accuracy`"))
    body = definition.args[2]
    definition.args[2] = Expr(:block, begins, end_before_leaving(body, ends, false).args..., ends)
    return esc(calculation)
end

# `f(x)`, also with a return type or with parameters: what stands to the left of a short definition of a function
is_signature(ex) = Meta.isexpr(ex, :call) || Meta.isexpr(ex, (:where, :(::))) && is_signature(first(ex.args))

# A calculation also ends where the code leaves it. Otherwise what comes behind it in the same kernel would have its accuracy, like the next one
# of kernels that are launched together. (`loop_is_outside`: whether `break` and `continue` leave the calculation, too)
function end_before_leaving(ex, ends, loop_is_outside)
    ex isa Expr || return ex
    if ex.head === :return
        result = gensym(:result)
        return Expr(:block, :($result = $(isempty(ex.args) ? nothing : first(ex.args))), ends, :(return $result))
    elseif ex.head in (:break, :continue)
        return loop_is_outside ? Expr(:block, ends, ex) : ex
    elseif ex.head in (:function, :->, :quote, :inert) || ex.head === :(=) && is_signature(first(ex.args))
        return ex       # what returns there doesn't leave the calculation
    end
    (ex.head in (:symbolicgoto, :symboliclabel) || ex.head === :macrocall && first(ex.args) === Symbol("@goto")) &&
        throw(ArgumentError("`@accuracy` can't tell whether `@goto` leaves the calculation"))
    loop_is_outside &= !(ex.head in (:for, :while))
    return Expr(ex.head, map(arg -> end_before_leaving(arg, ends, loop_is_outside), ex.args)...)
end

"""
$(SIGNATURES)

The backend for one kernel that does the work of kernels with `backends`, and for each of them the accuracy with which
[`with_accuracy`](@ref) has to call it there, so that all results have the same bits as those of the separate kernels.
Returns `nothing` if there is no such backend.
"""
join_backends(backends...) = allequal(backends) ? (first(backends), map(_ -> Val(nothing), backends)) : nothing

"""
$(SIGNATURES)

`f(args...)` inside of a kernel, with divisions, roots and functions of another accuracy than the rest of the kernel. The `accuracy` is
an [`Accuracy`](@ref), or one that [`join_backends`](@ref) has made, and then types can't be among `args`.
What is computed for the `args` happens outside: in `with_accuracy(f, accuracy, a / b)`, `a / b` is as accurate as the rest of the kernel.
"""
@inline with_accuracy(f, accuracy, args...) = f(args...)

@inline function with_accuracy(f, accuracy::Accuracy, args...)
    begin_accuracy(accuracy)
    result = f(args...)
    end_accuracy()
    return result
end

@inline function validate_maxregs(maxregs)
    if maxregs !== nothing
        (maxregs isa Integer && !(maxregs isa Bool) && maxregs > 0) ||
            throw(ArgumentError("`maxregs` must be `nothing` or a positive integer, got $(repr(maxregs))"))
    end
    return nothing
end

@inline function validate_codegen(codegen)
    if codegen !== nothing
        codegen in (:nvptx, :nvvm, :llvmgpu) ||
            throw(ArgumentError("`codegen` must be `nothing`, `:nvptx`, `:nvvm`, or `:llvmgpu`; got $(repr(codegen))"))
    end
    return nothing
end

@inline function normalize_clustersize(clustersize)
    clustersize === nothing && return nothing
    if clustersize isa Integer && !(clustersize isa Bool)
        clustersize > 0 || throw(ArgumentError("`clustersize` entries must be positive integers, got $(repr(clustersize))"))
        c = Int(clustersize)
        return c == 1 ? nothing : (c, 1, 1)
    elseif clustersize isa Tuple && 1 <= length(clustersize) <= 3
        for dim in clustersize
            (dim isa Integer && !(dim isa Bool) && dim > 0) ||
                throw(ArgumentError("`clustersize` entries must be positive integers, got $(repr(clustersize))"))
        end
        cx = Int(clustersize[1])
        cy = length(clustersize) >= 2 ? Int(clustersize[2]) : 1
        cz = length(clustersize) == 3 ? Int(clustersize[3]) : 1
        return (cx == 1 && cy == 1 && cz == 1) ? nothing : (cx, cy, cz)
    end
    throw(ArgumentError("`clustersize` must be `nothing`, a positive integer, or a 1-to-3 tuple of positive integers; got $(repr(clustersize))"))
end

"""
$(SIGNATURES)

Return a copy of backend `dev` with per-kernel compile hints (`always_inline`, `fastmath`,
`maxregs`, `codegen`, `clustersize`) applied. All other keywords are passed on to the backend's
compiler. Backends that do not support a hint return `dev` unchanged.
"""
@inline function with_kernel_hints(dev; always_inline=nothing, fastmath=nothing, maxregs=nothing,
                                   codegen=nothing, clustersize=nothing, options...)
    validate_maxregs(maxregs)
    validate_codegen(codegen)
    normalize_clustersize(clustersize)
    return dev
end

"""
    configure_kernel(arch, grid, workspec, kernel!;
                     exclude_periphery = false,
                     reduced_dimensions = (),
                     location = nothing,
                     always_inline = nothing,
                     fastmath = nothing,
                     maxregs = nothing)

Configure `kernel!` to launch over the `dims` of `grid` on
the architecture `arch`.

Arguments
=========

- `arch`: The architecture on which the kernel will be launched.
- `grid`: The grid on which the kernel will be executed.
- `workspec`: The workspec that defines the work distribution: a `Symbol` such as `:xyz`, a tuple of sizes,
              `KernelParameters`, or an active cells map, i.e. an array of `(i, j[, k])` indices. A kernel launched
              over an active cells map is a linear kernel with one work item per index in the map, which has to be
              launched with `ndrange` equal to the returned `IndexMap`.
- `kernel!`: The kernel function to be executed.

Keyword Arguments
=================

- `reduced_dimensions`: A tuple specifying the dimensions to be reduced in the work distribution. Default is an empty tuple.
- `location`: The location of the kernel execution, used when `exclude_periphery = true`. Default is `nothing`.
- `exclude_periphery`: A boolean indicating whether to exclude the periphery, used only for interior kernels.
- `workgroup`: An optional `Val((Nx, Ny))` overriding the default workgroup on non-periphery `StaticSize` launches when the launch size is at least as large. Default is `nothing`.
- `always_inline`: Optional `Bool` overriding backend inlining for this kernel. Default is `nothing` (inherit backend setting).
- `fastmath`: Optional `Bool` overriding backend fast-math codegen for this kernel. Default is `nothing` (inherit backend setting).
- `maxregs`: Optional `Int` capping per-thread GPU register allocation for this kernel. Default is `nothing` (inherit backend setting).
"""
@inline configure_kernel(arch, grid, workspec::Symbol, kernel!::F; kwargs...) where F =
    configure_kernel(arch, grid, Val(workspec), kernel!; kwargs...)

@inline function configure_kernel(arch, grid, workspec, kernel!::F;
                                  exclude_periphery = false,
                                  reduced_dimensions = (),
                                  location = nothing,
                                  workgroup = nothing,
                                  always_inline = nothing,
                                  fastmath = nothing,
                                  maxregs = nothing,
                                  codegen = nothing,
                                  clustersize = nothing) where F

    # Transform keyword arguments into arguments to be able to dispatch correctly
    return configure_kernel(arch, grid, workspec, kernel!, Val(exclude_periphery);
                            reduced_dimensions,
                            location,
                            workgroup,
                            always_inline,
                            fastmath,
                            maxregs,
                            codegen,
                            clustersize)
end

@inline select_workgroup(::Nothing, default_workgroup, worksize) = default_workgroup

@inline function select_workgroup(::Val{W}, default_workgroup, ::StaticSize{S}) where {W, S}
    extents = NDIteration.extents(S)
    if length(extents) >= 2 && extents[1] >= W[1] && extents[2] >= W[2]
        return StaticSize(W)
    end
    return default_workgroup
end

@inline function configure_kernel(arch, grid, workspec, kernel!::F, ::Val;
                                  reduced_dimensions = (),
                                  location = nothing,
                                  workgroup = nothing,
                                  always_inline = nothing,
                                  fastmath = nothing,
                                  maxregs = nothing,
                                  codegen = nothing,
                                  clustersize = nothing) where F

    dev = with_kernel_hints(kernel_backend(arch, grid, kernel!); always_inline, fastmath, maxregs, codegen, clustersize)
    default_workgroup, worksize = work_layout(dev, grid, workspec, reduced_dimensions)
    chosen_workgroup = select_workgroup(workgroup, default_workgroup, worksize)
    loop = kernel!(dev, chosen_workgroup, worksize)

    return loop, worksize::StaticSize
end

# With a "true" exclude_periphery, we use the `interior_work_layout` function
@inline function configure_kernel(arch, grid, workspec::Val, kernel!::F, ::Val{true};
                                  reduced_dimensions = (),
                                  location = nothing,
                                  always_inline = nothing,
                                  fastmath = nothing,
                                  maxregs = nothing,
                                  codegen = nothing,
                                  clustersize = nothing,
                                  kwargs...) where F

    dev = with_kernel_hints(kernel_backend(arch, grid, kernel!); always_inline, fastmath, maxregs, codegen, clustersize)
    workgroup, worksize = interior_work_layout(dev, grid, workspec, location)
    loop = kernel!(dev, workgroup, worksize)

    return loop, worksize::StaticSize
end

# When there are KernelParameters, we use the `offset_work_layout` function
@inline function configure_kernel(arch, grid, workspec::KernelParameters, kernel!::F, ::Val;
                                  reduced_dimensions = (),
                                  workgroup = nothing,
                                  always_inline = nothing,
                                  fastmath = nothing,
                                  maxregs = nothing,
                                  codegen = nothing,
                                  clustersize = nothing,
                                  kwargs...) where F

    dev = with_kernel_hints(kernel_backend(arch, grid, kernel!); always_inline, fastmath, maxregs, codegen, clustersize)
    default_workgroup, worksize = offset_work_layout(dev, grid, workspec, reduced_dimensions)
    chosen_workgroup = select_workgroup(workgroup, default_workgroup, worksize)
    loop = kernel!(dev, chosen_workgroup, worksize)

    return loop, worksize::StaticSize
end

# An active cells map launches a linear kernel with one work item per index it holds (see `IndexMap`)
@inline function configure_kernel(arch, grid, active_cells_map::AbstractArray, kernel!::F, ::Val;
                                  always_inline = nothing,
                                  fastmath = nothing,
                                  maxregs = nothing,
                                  codegen = nothing,
                                  clustersize = nothing,
                                  kwargs...) where F

    dev = with_kernel_hints(kernel_backend(arch, grid, kernel!); always_inline, fastmath, maxregs, codegen, clustersize)
    loop = kernel!(dev, StaticSize((256,)), NDIteration.DynamicSize())
    return loop, IndexMap(active_cells_map)
end

"""
$(TYPEDSIGNATURES)

Return the kernel argument `arg` in the form for a launch over `worksize` in groups of the static size `workgroup`.
Defaults to `arg`, for arguments whose device code does not depend on the shape of the launch.
"""
@inline specialize_for_launch(arg, workgroup, worksize) = arg

"""
$(TYPEDSIGNATURES)

Launches `kernel!` with arguments `kernel_args`
over the `dims` of `grid` on the architecture `arch`.
Kernels run on the default stream.

See [configure_kernel](@ref) for more information and also a list of the
keyword arguments `kw`. A kernel with one index that visits a list can also have `entries`,
the array with the length of the list, see [`launch_for_entries`](@ref).
"""
@inline launch!(arch, grid, workspec, kernel!::F, kernel_args::Vararg{Any, N}; kwargs...) where {F, N} = _launch!(arch, grid, workspec, kernel!, kernel_args...; kwargs...)

@inline launch!(arch, grid, workspec::NTuple{M, Int}, kernel!::F, kernel_args::Vararg{Any, N}; kwargs...) where {M, F, N} =
    _launch!(arch, grid, workspec, kernel!, kernel_args...; kwargs...)

@inline function launch!(arch, grid, workspec_tuple::Tuple, kernel!::F, kernel_args::Vararg{Any, N}; kwargs...) where {F, N}
    _launch!(arch, grid, first(workspec_tuple), kernel!, kernel_args...; kwargs...)
    launch!(arch, grid, Base.tail(workspec_tuple), kernel!, kernel_args...; kwargs...)
    return nothing
end

@inline launch!(arch, grid, ::Tuple{}, kernel!::F, kernel_args::Vararg{Any, N}; kwargs...) where {F, N} = nothing

@inline launch!(arch, grid, workspec::Symbol, kernel!::F, kernel_args::Vararg{Any, N}; kw...) where {F, N} = _launch!(arch, grid, Val(workspec), kernel!, kernel_args...; kw...)
@inline launch!(arch, grid, workspec::Val, kernel!::F, kernel_args::Vararg{Any, N}; kw...) where {F, N} = _launch!(arch, grid, workspec, kernel!, kernel_args...; kw...)

# Inner interface
@inline function _launch!(arch, grid, workspec, kernel!::F, kernel_args::Vararg{Any, N};
                          exclude_periphery = false,
                          reduced_dimensions = (),
                          workgroup = nothing,
                          always_inline = nothing,
                          fastmath = nothing,
                          maxregs = nothing,
                          codegen = nothing,
                          clustersize = nothing,
                          entries = nothing) where {F, N}

    workspec = possibly_load_active_cells_map(grid, workspec, exclude_periphery)

    location = Oceananigans.instantiated_location(first(kernel_args))

    loop!, worksize = configure_kernel(arch, grid, workspec, kernel!, Val(exclude_periphery);
                                       location,
                                       reduced_dimensions,
                                       workgroup,
                                       always_inline,
                                       fastmath,
                                       maxregs,
                                       codegen,
                                       clustersize)

    # Don't launch kernels with no size
    if length(worksize) > 0
        if AUTOTUNE_MODE[] !== :off
            # This contains a launch for each workgroup size, so it is only compiled when it is used
            Base.inferencebarrier(autotune_or_replay_launch!)(arch, grid, kernel!, loop!, worksize, kernel_args)
        else
            GC.@preserve kernel_args begin
                device_args = Architectures.convert_to_device(arch, kernel_args)
                launch_args = ntuple(n -> specialize_for_launch(device_args[n], workgroupsize(loop!), worksize), Val(N))
                start_kernel(arch, entries, loop!, launch_args, launch_ndrange(loop!, worksize))
            end
        end
    end

    return nothing
end

# (a function of its own, so that `_launch!` has no closure over its variables)
@inline start_kernel(arch, ::Nothing, loop!, launch_args, ndrange) = loop!(launch_args...; ndrange)
start_kernel(arch, entries, loop!, launch_args, ndrange) =
    launch_for_entries(() -> loop!(launch_args...; ndrange), arch, entries, threads_in_a_group(workgroupsize(loop!)))

threads_in_a_group(S::Type{<:StaticSize}) = prod(NDIteration.get(S))
threads_in_a_group(::Type{NDIteration.DynamicSize}) = nothing      # (a CPU)

"""
    registers_of_launch(arch, grid, workspec, kernel!, kernel_args...; workgroup = nothing)

Compile the kernel that [`launch!`](@ref) would run with the same arguments, and return how many 32-bit registers one of its work items
has, or `nothing` if `arch` doesn't say.
"""
function registers_of_launch(arch, grid, workspec, kernel!, kernel_args...; workgroup = nothing)
    workspec = possibly_load_active_cells_map(grid, workspec isa Symbol ? Val(workspec) : workspec, false)
    loop!, worksize = configure_kernel(arch, grid, workspec, kernel!, Val(false); workgroup)
    device_args = Architectures.convert_to_device(arch, kernel_args)
    launch_args = map(arg -> specialize_for_launch(arg, workgroupsize(loop!), worksize), device_args)
    return registers_of_kernel(loop!, launch_ndrange(loop!, worksize), launch_args)
end

registers_of_kernel(loop!, ndrange, launch_args) = nothing

# `:xyz` and `:xy` launch over the corresponding active cells map of `grid`, if it has one
@inline possibly_load_active_cells_map(grid, workspec, exclude_periphery) = workspec

@inline function possibly_load_active_cells_map(grid, workspec::Union{Val{:xyz}, Val{:xy}}, exclude_periphery)
    exclude_periphery && return workspec
    return something(get_active_cells_map(grid, workspec), workspec)
end

#####
##### Index maps: kernels running one work item per listed index
#####
##### `launch!` passes an `IndexMap` as the `ndrange` of a kernel with a static one-dimensional
##### workgroup. `partition` builds the blocked iteration space with the map as `NDRange` mapping,
##### `expand` looks the index of a work item up in the map, and the `ndrange` of the context is a
##### `MappedIndices`, in which every index but `invalid_index` is contained, so KernelAbstractions'
##### `expand(iterspace, group, item) in ndrange` validity check for custom mappings works unchanged.
#####

"""
$(TYPEDSIGNATURES)

Iteration space given by the indices listed in `map`, whose elements are `CartesianIndex{N}`
or `NTuple{N, Integer}`. Work item `p` handles the index `map[p]`.
"""
struct IndexMap{N, A <: AbstractVector}
    map :: A
    IndexMap{N}(map::AbstractVector) where N = new{N, typeof(map)}(map)
end

IndexMap(map::AbstractVector) = IndexMap{mapdims(eltype(map))}(map)

mapdims(::Type{CartesianIndex{N}}) where N = N
mapdims(::Type{<:NTuple{N, Integer}}) where N = N

Base.length(m::IndexMap) = length(m.map)
Base.@propagate_inbounds Base.getindex(m::IndexMap{N}, p::Integer) where N = CartesianIndex{N}(m.map[p])

Adapt.adapt_structure(to, m::IndexMap{N}) where N = IndexMap{N}(Adapt.adapt(to, m.map))

# `ndrange` to launch a configured kernel with: the index map for an active cells map, and for a static worksize
# `nothing`, or a mapping whose rows begin at cache lines
@inline launch_ndrange(loop!, worksize) = nothing
@inline launch_ndrange(loop!::Kernel{<:Any, <:StaticSize}, worksize::StaticSize) =
    rows_of_lines(line_start(KA.backend(loop!)), workgroupsize(loop!)(), worksize)
@inline launch_ndrange(loop!, map::IndexMap) = map

# `CartesianIndex` returned for a work item past the end of the map
@inline invalid_index(::Val{N}) where N = CartesianIndex(ntuple(_ -> typemin(Int), Val(N)))

@inline mapped_index(m::IndexMap{N}, p::Integer) where N = p <= length(m) ? (@inbounds m[p]) : invalid_index(Val(N))

"""
$(TYPEDSIGNATURES)

The `ndrange` of a launch over an `IndexMap` with `N`-dimensional indices: every
`CartesianIndex{N}` but the `invalid_index` is contained in it.
"""
struct MappedIndices{N}
    length :: Int
end

MappedIndices(m::IndexMap{N}) where N = MappedIndices{N}(length(m))

Base.length(r::MappedIndices) = r.length
Base.size(r::MappedIndices) = (r.length,)
@inline Base.in(I::CartesianIndex{N}, ::MappedIndices{N}) where N = I != invalid_index(Val(N))

KA.cartesian(m::IndexMap) = MappedIndices(m)
KA.cartesian(r::MappedIndices) = r

const MappedNDRange = NDRange{1, <:Any, <:Any, <:Any, <:Any, <:IndexMap}

function KA.partition(kernel::Kernel{<:Any, <:StaticSize, <:NDIteration.DynamicSize}, map::IndexMap, ingroupsize)
    static_workgroupsize = workgroupsize(kernel)
    items = NDIteration.get(static_workgroupsize)
    length(items) == 1 || throw(ArgumentError("A kernel launched over an index map needs a one-dimensional workgroup, got $items"))
    blocks, _, dynamic = NDIteration.partition((length(map),), items)
    iterspace = NDRange{1, NDIteration.DynamicSize, static_workgroupsize}(CartesianIndices(blocks), nothing, map)
    return iterspace, dynamic
end

# Position in the map of work item `idx` of workgroup `groupidx`
@inline mapped_position(ndrange::MappedNDRange, groupidx::Integer, idx::Integer) = (groupidx - 1) * length(workitems(ndrange)) + idx
@inline mapped_position(ndrange::MappedNDRange, groupidx::CartesianIndex{1}, idx::CartesianIndex{1}) = mapped_position(ndrange, groupidx.I[1], idx.I[1])
@inline mapped_position(ndrange::MappedNDRange, groupidx::CartesianIndex{1}, idx::Integer) = mapped_position(ndrange, groupidx.I[1], idx)
@inline mapped_position(ndrange::MappedNDRange, groupidx::Integer, idx::CartesianIndex{1}) = mapped_position(ndrange, groupidx, idx.I[1])

@inline KA.expand(ndrange::MappedNDRange, groupidx::Integer, idx::Integer) = mapped_index(ndrange.mapping, mapped_position(ndrange, groupidx, idx))
@inline KA.expand(ndrange::MappedNDRange, groupidx::CartesianIndex{1}, idx::CartesianIndex{1}) = mapped_index(ndrange.mapping, mapped_position(ndrange, groupidx, idx))
@inline KA.expand(ndrange::MappedNDRange, groupidx::CartesianIndex{1}, idx::Integer) = mapped_index(ndrange.mapping, mapped_position(ndrange, groupidx, idx))
@inline KA.expand(ndrange::MappedNDRange, groupidx::Integer, idx::CartesianIndex{1}) = mapped_index(ndrange.mapping, mapped_position(ndrange, groupidx, idx))

# The linear index of a mapped work item is its position in the map
@inline NDIteration.linear_index(ndrange::MappedNDRange, ::MappedIndices, groupidx::CartesianIndex{1}, idx::CartesianIndex{1}) =
    mapped_position(ndrange, groupidx, idx)
