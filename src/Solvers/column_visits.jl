#####
##### A vertical solve together with the work on its columns before and after it, in one launch
#####
##### Kernels before a solve compute its right-hand side at every level, and kernels behind it use the solution at every level. Each of
##### them reads again from memory what the one before has stored. In a visit, a workgroup takes `W` columns up and down once, and the
##### numbers that wait for the way down never leave the chip.
#####
##### Only the elimination and the substitution have to go from level to level. So `P` warps share out the levels, and one more warp
##### solves. In turn `t` of the way up, the `P` warps complete the rows of turn `t - 1` and climb the levels of turn `t`, while the
##### last one eliminates the rows of turn `t - 2`. The way down is alike. Every warp meets the others once per turn, the same number of
##### times for all of them, whether it has work in this turn or not.
#####

"""
    processor_storage(arch)

What the workgroups that run on one processor of `arch` at the same time share, `(; local_memory, reserved, registers)`: the bytes of
`@localmem`, the bytes of it that each workgroup needs for other things, and the number of 32-bit registers. `nothing` if no launch on
`arch` should visit columns.
"""
processor_storage(arch) = nothing

"""
    ColumnVisit{W, P, S, Levels}()

The shape of a workgroup that takes `W` columns up and down with `P` warps for the levels and one for the solve. It keeps `S` numbers for
each of the `Levels` levels besides the solution.
"""
struct ColumnVisit{W, P, S, Levels} end

warps(::ColumnVisit{W, P}) where {W, P} = P + 1
numbers_in_local_memory(::ColumnVisit{W, P, S, Levels}) where {W, P, S, Levels} = W * ((S + 1) * Levels + 4P)

const REGISTERS_OF_A_VISIT = 64      # for each work item. With more, fewer warps fit on a processor, and memory waits for them

"""
    column_visit(storage, ::Type{FT}, W, S, Nz)

The shape of the workgroups that keep `S` numbers of type `FT` at each of `Nz` levels, on a processor with this
[`processor_storage`](@ref). The warps that its registers allow are shared out among four workgroups. Return `nothing` if so many don't fit
into its local memory: fewer of them leave memory without work while their warps wait for each other.
"""
function column_visit(storage, ::Type{FT}, W, S, Nz) where FT
    groups = 4
    P = storage.registers ÷ (W * REGISTERS_OF_A_VISIT * groups) - 1
    visit = ColumnVisit{W, P, S, Nz + 1}()
    bytes = numbers_in_local_memory(visit) * sizeof(FT) + storage.reserved
    return Nz > 1 && P > 0 && groups * bytes ≤ storage.local_memory ? visit : nothing
end

column_visit(::Nothing, FT, W, S, Nz) = nothing

#####
##### What a visit does. `kept` are the numbers that `climb` has returned, as columns that are indexed like fields.
#####

"""
    climb(work, i, j, k, grid)

Return the numbers of level `k` that the rows and the way down need. They may only depend on what is in memory.
"""
function climb end

"""
    factorized_row(work, i, j, k, grid, kept)

Return `(aᵏ⁻¹, βᵏ, fᵏ)`, row `k` of the factorized system for the faces 2 to `Nz`. It may read `kept` at the levels `k - 1` and `k`.
"""
function factorized_row end

"""
    upper_ratio(work, i, j, k, grid)

Return `tᵏ⁺¹`, with which the solution at face `k + 1` is taken off the one at face `k`.
"""
function upper_ratio end

"""
    descend!(work, i, j, k, grid, kept, ϕ)

Use the solution `ϕ` of level `k`, which is known at the faces `k` and `k + 1`. What this stores, no other column may read during the visit.
"""
function descend! end

"""
    is_visited(work, i, j)

Whether this visit takes column `(i, j)`. The columns that it leaves out are for another visit, which has to find in memory what this one read.
"""
@inline is_visited(work, i, j) = true

"""
    works_between(work)

Whether something has to happen to whole columns of `kept` before their rows are complete. Then [`work_between!`](@ref)`(work, i, j, grid,
kept)` does it, all levels are climbed before, and only then the rows begin.
"""
works_between(work) = false
@inline work_between!(work, i, j, grid, kept) = nothing

# The quotient of the elimination
@inline divide_row(work, f, β) = f / β

#####
##### The launch
#####

@inline keep!(kept::Tuple{}, i, j, k, values::Tuple{}) = nothing
@inline function keep!(kept::Tuple, i, j, k, values::Tuple)
    @inbounds first(kept)[i, j, k] = first(values)
    return keep!(Base.tail(kept), i, j, k, Base.tail(values))
end

@kernel function _visit_columns!(work, grid, ::ColumnVisit{W, P, S, Levels}, ::Val{between}) where {W, P, S, Levels, between}
    item, m, j = @index(Global, NTuple)
    lane, warp = mod1(item, W), (item - 1) ÷ W + 1

    @uniform Nz = size(grid, 3)
    @uniform turns = cld(Nz, P)
    scratch = @localmem eltype(grid) (W, Levels, S + 1)
    waiting = @localmem eltype(grid) (W, P, 2, 2)      # a and β on the way up, t on the way down, of this turn and the one before

    # Lanes beyond the end of the grid have no column
    i = min((m - 1) * W + lane, size(grid, 1))
    visited = (m - 1) * W + lane ≤ size(grid, 1) && is_visited(work, i, j)
    solves = visited & (warp == P + 1)
    computes = visited & (warp ≤ P)

    ϕ = ColumnScratch(scratch, lane, 1)
    kept = ntuple(s -> (Base.@_inline_meta; ColumnScratch(scratch, lane, s + 1)), Val(S))

    if between
        if computes
            for k = warp:P:Nz
                keep!(kept, i, j, k, climb(work, i, j, k, grid))
            end
        end
        @synchronize
        solves && work_between!(work, i, j, grid, kept)
        @synchronize
    end

    ϕ⁻ = zero(eltype(scratch))
    for turn = 0:(turns + 1)
        now, before = isodd(turn) + 1, iseven(turn) + 1
        if computes
            k = (turn - 1) * P + warp
            if 2 ≤ k ≤ Nz
                aᵏ⁻¹, βᵏ, fᵏ = factorized_row(work, i, j, k, grid, kept)
                @inbounds ϕ[i, j, k] = fᵏ
                @inbounds waiting[lane, warp, 1, now] = aᵏ⁻¹
                @inbounds waiting[lane, warp, 2, now] = βᵏ
            end
            k += P
            if !between && k ≤ Nz
                keep!(kept, i, j, k, climb(work, i, j, k, grid))
            end
        elseif solves && turn ≥ 2
            for n = 1:P
                k = (turn - 2) * P + n
                if 2 ≤ k ≤ Nz
                    # As in the sweep in global memory, the right-hand side is kept where the system isn't diagonally dominant
                    fᵏ = @inbounds ϕ[i, j, k]
                    aᵏ⁻¹ = @inbounds waiting[lane, n, 1, before]
                    βᵏ = @inbounds waiting[lane, n, 2, before]
                    dominant = abs(βᵏ) > 10 * eps(typeof(βᵏ))
                    ϕ⁻ = ifelse(dominant, divide_row(work, fᵏ - masked_multiply(aᵏ⁻¹, ϕ⁻), βᵏ), fᵏ)
                    @inbounds ϕ[i, j, k] = ϕ⁻
                end
            end
        end
        @synchronize
    end

    if solves
        @inbounds ϕ[i, j, 1] = zero(eltype(scratch))
        @inbounds ϕ[i, j, Nz + 1] = zero(eltype(scratch))
    end

    ϕ⁺ = zero(eltype(scratch))
    for turn = 0:(turns + 1)
        now, before = isodd(turn) + 1, iseven(turn) + 1
        if computes
            k = Nz + 1 - turn * P - warp
            if 2 ≤ k < Nz
                @inbounds waiting[lane, warp, 1, now] = upper_ratio(work, i, j, k, grid)
            end
            k += 2P
            if turn ≥ 2 && k ≥ 1
                descend!(work, i, j, k, grid, kept, ϕ)
            end
        elseif solves && turn ≥ 1
            for n = 1:P
                k = Nz + 1 - (turn - 1) * P - n
                if k ≥ 2
                    ϕ★ = @inbounds ϕ[i, j, k]
                    ϕ⁺ = k == Nz ? ϕ★ : ϕ★ - masked_multiply(@inbounds(waiting[lane, n, 1, before]), ϕ⁺)
                    @inbounds ϕ[i, j, k] = ϕ⁺
                end
            end
        end
        @synchronize
    end
end

"""
    can_visit_columns(grid, S)

Whether [`visit_columns!`](@ref) has a shape for workgroups that keep `S` numbers at each level of `grid`.
"""
can_visit_columns(grid, S) = !isnothing(shape_of_visits(grid, S))

function shape_of_visits(grid, S)
    arch = architecture(grid)
    W = KernelInterface.sub_group_size(device(arch))
    return size(grid, 1) ≥ W ? column_visit(processor_storage(child_architecture(arch)), eltype(grid), W, S, size(grid, 3)) : nothing
end

"""
    visit_columns!(grid, work, ::Val{S}; hints = (;))

Go up and down the columns of `grid` once: [`climb`](@ref) every level, solve the tridiagonal systems whose rows
[`factorized_row`](@ref) returns, and [`descend!`](@ref) with the solution. `climb` returns `S` numbers. `hints` are keywords of
`Utils.with_kernel_hints`. Only for grids for which [`can_visit_columns`](@ref).
"""
visit_columns!(grid, work, ::Val{S}; hints = (;)) where S = launch_visits!(grid, work, shape_of_visits(grid, S), hints)

function launch_visits!(grid, work, visit::ColumnVisit{W}, hints) where W
    Nx, Ny, _ = size(grid)
    items = W * warps(visit)
    kernel! = HintedKernel(_visit_columns!, (; maxregs = REGISTERS_OF_A_VISIT, hints...))
    launch!(architecture(grid), grid, (items, cld(Nx, W), Ny), kernel!, work, grid, visit, Val(works_between(work)); workgroup = Val((items, 1, 1)))
    return nothing
end
