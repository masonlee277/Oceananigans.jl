include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Random: Xoshiro
using Oceananigans.Architectures: array_type
using Oceananigans.Solvers: Solvers, TridiagonalColumns, ZDirection, can_march_columns, march_columns!
using Oceananigans.Utils: AlwaysExact, ExactOrDoubtful, exact_quotient, launch!, reciprocal, reciprocal_is_exact

same_bits(x, y) = reinterpret(UInt32, x) == reinterpret(UInt32, y) || isnan(x) && isnan(y)
other_numbers(x, y) = count(.!same_bits.(Array(x), Array(y)))

@inline marching_test_divisors(i, j, k, grid, ρ) = @inbounds (ρ[i, j, k], 2ρ[i, j, k])
@inline is_marked(i, j, k, grid, marks) = @inbounds marks[i, j, k]

# The systems `columns` with another matrix
struct WithMatrix{A, B} <: Function
    a :: A
    b :: B
end

Adapt.@adapt_structure WithMatrix
@inline (matrix::WithMatrix)(columns) = TridiagonalColumns(matrix.a, matrix.b, columns.c, columns.f, columns.p, columns.args)

# Two systems with random matrices in a march, against the ordinary sweep of each. Return how many numbers are others
function other_numbers_of_march(arch; Nz = 40, coupling, window = 4, limit = 2^14, bad = 0, marked = 0, tell = true, zeros = 0.05, steps = AlwaysExact())
    Nx, Ny = 32, 8
    rng, on_arch = Xoshiro(Nz + window), array_type(arch)
    grid = RectilinearGrid(arch, Float32; size=(Nx, Ny, Nz), extent=(1, 1, 1))
    entries() = [rand(rng) < zeros ? -0f0 : -coupling * rand(rng, Float32) for i = 1:Nx, j = 1:Ny, k = 1:Nz]

    marks = fill(false, Nx, Ny, Nz + 1)
    foreach(n -> marks[rand(rng, 1:Nx), rand(rng, 1:Ny), rand(rng, 2:Nz)] = true, 1:marked)
    simpler_a, c = entries(), entries()
    # Zeros can have another sign in the matrix that is meant, also where nothing is marked
    a = [marks[i, j, k + 1] ? simpler_a[i, j, k] - 0.3f0 : iszero(simpler_a[i, j, k]) ? rand(rng, (0f0, -0f0)) : simpler_a[i, j, k] for i = 1:Nx, j = 1:Ny, k = 1:Nz]
    diagonal(a) = [1 - (k > 1 ? a[i, j, k-1] : 0f0) - (k < Nz ? c[i, j, k] : 0f0) for i = 1:Nx, j = 1:Ny, k = 1:Nz]

    fs = ntuple(_ -> [rand(rng) < 0.2 ? rand(rng, (0f0, -0f0)) : 30 * randn(rng, Float32) for i = 1:Nx, j = 1:Ny, k = 1:(Nz + 1)], 2)
    foreach(n -> fs[1][rand(rng, 1:Nx), rand(rng, 1:Ny), rand(rng, 1:Nz)] = rand(rng, (NaN32, Inf32, 1f6)), 1:bad)
    ρ = rand(rng, Float32, Nx, Ny, Nz) .+ 0.5f0
    nans() = on_arch(fill(NaN32, Nx, Ny, Nz + 1))

    a, b, c, ρ = map(on_arch, (a, diagonal(a), c, ρ))
    fs = map(on_arch, fs)
    ϕ, ratios, quotients = ntuple(_ -> (nans(), nans()), 3)
    question = (on_arch(tell ? marks : fill(false, Nx, Ny, Nz + 1)),)
    different = marked > 0 ? (; simpler = WithMatrix(on_arch(simpler_a), on_arch(diagonal(simpler_a))), differs = is_marked, question) : (;)
    march_columns!(ϕ, map(f -> TridiagonalColumns(a, b, c, f, nothing, ()), fs), grid;
                   ratios, quotients, divisors = marching_test_divisors, arguments = (ρ,), window, limit, steps, different...)

    others = 0
    for n = 1:2
        correct, t = nans(), nans()
        launch!(arch, grid, :xy, Solvers.solve_batched_tridiagonal_system_kernel!, correct, a, b, c, fs[n], t, grid, nothing, (), ZDirection(), nothing)
        others += other_numbers(ϕ[n][:, :, 1:Nz], correct[:, :, 1:Nz]) + other_numbers(quotients[n][:, :, 1:Nz], correct[:, :, 1:Nz] ./ (n .* ρ))
    end
    return others
end

@testset "Exact quotients without a branch" begin
    rng = Xoshiro(1)
    divisors = filter(reciprocal_is_exact, reinterpret(Float32, rand(rng, UInt32, 10^6)))
    @test all(b -> 2f0^-40 ≤ b < 2f0^62, divisors)
    @test !any(reciprocal_is_exact, (0f0, -0f0, -1f0, NaN32, Inf32, 1f-42, prevfloat(2f0^-40), 2f0^62))
    # numerators of all sizes, also those whose quotient is exactly between two subnormal numbers
    halves = [ldexp(b, -149) * rand(rng, 1:2:99) / 2 for b in divisors]
    for numerators in (reinterpret(Float32, rand(rng, UInt32, length(divisors))), halves), steps in (AlwaysExact(), ExactOrDoubtful())
        found = exact_quotient.(numerators, divisors, reciprocal.(divisors, Ref(steps)), Ref(steps))
        q, fails = first.(found), last.(found)
        @test all(@. same_bits(q, numerators / divisors) | !isfinite(q) | fails)
        # The doubt is there only for quotients between two numbers, and not for nothing
        doubtful = steps isa ExactOrDoubtful && numerators === halves
        @test (count(fails) > 0) == (count(@. !same_bits(q, numerators / divisors) & isfinite(q)) > 0) == doubtful
        @test all(@. isfinite(q) | !isfinite(numerators / divisors) | (abs(numerators) ≥ 2f0^63))
    end
end

for arch in archs, steps in (AlwaysExact(), ExactOrDoubtful())
    @testset "Marching up columns has the bits of a sweep [$(typeof(arch)), $(typeof(steps))]" begin
        for coupling in (0f0, 0.05f0, 20f0), window in (2, 4), Nz in (12, 100)
            @test other_numbers_of_march(arch; steps, Nz, coupling, window) == 0
        end

        # Columns that are solved again: with values beyond the interval, with an interval of no width, and where the systems differ
        @test other_numbers_of_march(arch; steps, coupling = 0.3f0, bad = 40) == 0
        @test other_numbers_of_march(arch; steps, coupling = 0.3f0, limit = 0) == 0
        @test other_numbers_of_march(arch; steps, coupling = 0.3f0, limit = 4) == 0
        @test other_numbers_of_march(arch; steps, coupling = 0.3f0, marked = 40) == 0
        @test other_numbers_of_march(arch; steps, coupling = 0.3f0, marked = 40, tell = false) > 0
        # ... also by the sign of a zero, which can only be seen where both entries beside the diagonal are zero
        @test other_numbers_of_march(arch; steps, coupling = 0.3f0, marked = 1, zeros = 0.6) == 0

        # Whoever asks gets the same answer as whoever tries
        for (FT, Nz, answer) in ((Float32, 12, true), (Float32, 11, false), (Float64, 40, false))
            grid = RectilinearGrid(arch, FT; size=(32, 4, Nz), extent=(1, 1, 1))
            a, b, f, ϕ, t = map(x -> array_type(arch)(fill(FT(x), 32, 4, Nz)), (0, 1, 1, 0, 0))
            systems = (TridiagonalColumns(a, b, a, f, nothing, ()),)
            @test can_march_columns((ϕ,), systems, grid; ratios = (t,)) == answer
            answer ? march_columns!((ϕ,), systems, grid; ratios = (t,)) : @test_throws ArgumentError march_columns!((ϕ,), systems, grid; ratios = (t,))
            @test_throws ArgumentError march_columns!((ϕ,), systems, grid; ratios = ())
        end
    end
end
