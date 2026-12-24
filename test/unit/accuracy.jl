include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Utils: Utils, @accuracy, Accuracy, approximate_math!, launch!, launch_together!, with_accuracy
using KernelAbstractions: @index, @kernel

@inline all_kinds(x, y) = x / y + sqrt(x) / y + exp(-y)

@kernel function _exactly!(c, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = all_kinds(a[i, j, k], b[i, j, k])
end

@accuracy approximate @kernel function _approximately!(c, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = all_kinds(a[i, j, k], b[i, j, k])
end

@accuracy corrected_divisions @kernel function _corrected!(c, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = all_kinds(a[i, j, k], b[i, j, k])
end

# Merged by hand: each calculation keeps its accuracy, and what has none is exact
@kernel function _all_three!(c₁, c₂, c₃, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds c₁[i, j, k] = all_kinds(a[i, j, k], b[i, j, k])
    @inbounds c₂[i, j, k] = with_accuracy(all_kinds, Accuracy{:approximate}(), a[i, j, k], b[i, j, k])
    value = @accuracy corrected_divisions begin
        @inbounds all_kinds(a[i, j, k], b[i, j, k])
    end
    @inbounds c₃[i, j, k] = value
end

# These leave their calculation before its last line
@accuracy approximate @kernel function _return_at_the_end!(c, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = all_kinds(a[i, j, k], b[i, j, k])
    return nothing
end

@accuracy approximate @kernel function _return_early!(c, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds a[i, j, k] > 3 || return nothing
    @inbounds c[i, j, k] = all_kinds(a[i, j, k], b[i, j, k])
end

# Runs `f` and counts how many calculations are open
const OPEN_CALCULATIONS = Ref(0)
counted(ex) = ex === Utils.begin_accuracy ? (_ -> OPEN_CALCULATIONS[] += 1) : ex === Utils.end_accuracy ? (() -> OPEN_CALCULATIONS[] -= 1) :
              ex isa Expr ? Expr(ex.head, map(counted, ex.args)...) : ex
macro counted(calculation)
    return esc(counted(macroexpand(__module__, calculation; recursive = true)))
end

function leaves(x, how)
    for n in 1:3
        y = @counted @accuracy approximate begin
            how == 1 && return x / n
            how == 2 && n == 2 && continue
            how == 3 && n == 2 && break
            for m in 1:3
                m == 2 && continue
                x > 5 && break
            end
            x / n
        end
        x += y
    end
    return x
end

# What returns from a function that is defined inside doesn't leave the calculation, however it is written
function counts_functions_inside(x)
    @counted @accuracy approximate begin
        short(x) = (x > 3 && return x; -x)
        typed(x)::Float64 = (x > 3 && return x; -x)
        (with_parameter(x::T)::T) where T = (x > 3 && return x; -x)
        open = OPEN_CALCULATIONS[]
        total = short(x) + typed(x) + with_parameter(x)
        still_open = OPEN_CALCULATIONS[]
    end
    return open, still_open
end

@testset "Calculations that end where the code leaves them" begin
    for x in (1, 6)
        OPEN_CALCULATIONS[] = 0
        @test counts_functions_inside(x) == (1, 1) && OPEN_CALCULATIONS[] == 0
    end
    for how in 0:3, x in (1, 6)
        OPEN_CALCULATIONS[] = 0
        leaves(x, how)
        @test OPEN_CALCULATIONS[] == 0
    end
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@accuracy approximate begin; @goto out; end))
end

@testset "Calculations that say how accurate they are" begin
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@accuracy nearly begin x / y end))
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@accuracy exact f(x) = 1 / x))
    @test (@accuracy approximate begin 1 / 3 end) === 1 / 3

    approximate_math!()
    for arch in archs
        grid = RectilinearGrid(arch, Float32; size = (32, 8, 8), extent = (1, 1, 1))
        a, b = CenterField(grid), CenterField(grid)
        set!(a, (x, y, z) -> 1 + 7x + 3y^2 - z)
        set!(b, (x, y, z) -> 1 + abs(sin(100x + 10y + z)))
        bits(c) = reinterpret(UInt32, Array(interior(c)))
        new() = CenterField(grid)

        alone = map((_exactly!, _approximately!, _corrected!)) do kernel!
            c = new()
            launch!(arch, grid, :xyz, kernel!, c, a, b)
            bits(c)
        end
        arch isa CPU ? (@test allequal(alone)) : (@test alone[1] != alone[2])

        merged = (new(), new(), new())
        launch!(arch, grid, :xyz, _all_three!, merged..., a, b)
        @test map(bits, merged) == alone

        together = (new(), new(), new())
        launch_together!(arch, grid, ((:xyz, kernel!, c, a, b) for (kernel!, c) in zip((_exactly!, _approximately!, _corrected!), together))...)
        @test map(bits, together) == alone

        # and what is launched together with them behind them
        for kernel! in (_return_at_the_end!, _return_early!)
            first_one, second = new(), new()
            launch_together!(arch, grid, (:xyz, kernel!, first_one, a, b), (:xyz, _exactly!, second, a, b))
            @test bits(second) == alone[1]
        end
    end
end
