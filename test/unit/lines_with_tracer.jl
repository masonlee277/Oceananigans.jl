include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: materialize_advection, batched_tracer_flux_divergence!, compute_bounds_preserving_limiters!, update_bounds_preserving_limiter!,
                              BoundsPreservation, BoundsPreservingWENO, WENO, TracerLines, find_lines_with_tracer!, visit_lines,
                              launch_visits_or_batch!, launch_limiter_visits_or_batch!, split_by_lines, holds_something, LINE_LENGTH, OCCUPIED, REACHED
using Oceananigans.BoundaryConditions: fill_bottom_and_top_halo!
using Oceananigans.Grids: horizontally_extended_interior_kernel_parameters
using Oceananigans.TimeSteppers: AdaptiveVerticallyImplicitDiscretization
using CUDA: @allowscalar

# The scheme with lines, whatever `leaves_out_lines` says about this grid
function plain_scheme(grid)
    FT = eltype(grid)
    td = AdaptiveVerticallyImplicitDiscretization(FT; cfl = FT(1//2))
    td.Δt[] = FT(1//20)
    return materialize_advection(WENO(FT; order = 5, bounds = (zero(FT), FT(Inf)), time_discretization = td), grid)
end

function scheme_with_lines(grid)
    FT, scheme = eltype(grid), plain_scheme(grid)
    b = scheme.bounds
    bounds = BoundsPreservation(b.minimum_value, b.maximum_value, b.maximum_courant_number, b.limiter, TracerLines(grid))
    N, WCT = 3, typeof(scheme).parameters[3]
    return WENO{N, FT, WCT}(bounds, scheme.boundary_extrapolation, scheme.advecting_velocity_scheme, scheme.time_discretization)
end

test_grid(arch, FT; topology = (Periodic, Periodic, Bounded), Nz = 70) =
    RectilinearGrid(arch, FT; size = (3LINE_LENGTH, 8, Nz), halo = (6, 6, 6), topology,
                    x = (0, 1), y = (0, 1), z = [(k / Nz)^(11//10) for k in 0:Nz])

function winds(grid)
    U = (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
    set!(U.u, (x, y, z) -> sin(2π * x) * cos(2π * y) - z / 5)
    set!(U.v, (x, y, z) -> -cos(4π * x) * sin(2π * y) + z / 3)
    set!(U.w, (x, y, z) -> 2sin(π * z) * (sin(6π * x) + cos(2π * y)))
    foreach(fill_halo_regions!, U)
    return U
end

# A tracer that is zero but for some cells
function tracer(grid, values)
    c = CenterField(grid)
    a = zeros(eltype(grid), size(grid))
    foreach(((I, value),) -> a[I...] = value, values)
    set!(c, a)
    fill_halo_regions!(c)
    return c
end

const Nx, Ny, Nz = 3LINE_LENGTH, 8, 70
const L = LINE_LENGTH

# Where a tracer comes into a line from, and what a line can look like
somewhere = Dict("nowhere" => (), "one cell" => ((50, 4, 30) => 1,), "a negative cell" => ((50, 4, 30) => -1,),
                 "first cell of a line, last of another" => ((L + 1, 3, 20) => 2, (2L, 5, 40) => 3),
                 "one cell wide, all levels" => Tuple((40, 4, k) => k for k in 1:Nz),
                 "one line wide" => Tuple((i, 4, 30) => i for i in L+1:2L),
                 "the seams" => ((1, 1, 10) => 1, (Nx, Ny, 20) => 2, (1, Ny, 40) => 3, (Nx, 1, 50) => 4),
                 "bottom and top" => ((10, 2, 1) => 1, (70, 6, Nz) => 2),
                 "between two words of bits" => ((10, 2, 32) => 1, (70, 6, 33) => 2, (40, 4, 64) => 3),
                 "-0 in one cell" => ((50, 4, 30) => -0.0f0,),
                 "tiny" => ((50, 4, 30) => 1.0f-45,),
                 "everywhere" => Tuple((i, j, k) => 1 + i * j / k for i in 1:Nx, j in 1:Ny, k in 1:Nz))

# From the definition, cell by cell
function lines_by_definition(grid, c)
    a = Array(parent(c))
    Hx, Hy, Hz = halo_size(grid)
    held(i, j, k) = 1 <= k <= size(grid, 3) && holds_something(a[i + Hx, j + Hy, k + Hz])
    occupied = [any(held(i, j, k) for i in L*(line-1)+1:L*line) for k in 1:Nz, line in 1:Nx÷L, j in 1:Ny]
    beside(i, j, k) = any(held(i + s, j, k) | held(i, j + s, k) | held(i, j, k + s) for s in (-1, 1))
    reached = [any(held(i, j, k) || beside(i, j, k) for i in L*(line-1)+1:L*line) for k in 1:Nz, line in 1:Nx÷L, j in 1:Ny]
    return occupied, reached
end

unpacked(bits) = (b = Array(bits); [(b[(k - 1) ÷ 32 + 1, line, j] >> ((k - 1) % 32)) & 1 == 1 for k in 1:Nz, line in axes(b, 2), j in axes(b, 3)])

for arch in archs, FT in (Float32,)
    grid = test_grid(arch, FT)
    U = winds(grid)
    ρ = CenterField(grid)
    set!(ρ, (x, y, z) -> exp(-z) * (1 + x / 10))
    wˢ = ZFaceField(grid)
    set!(wˢ, (x, y, z) -> -1 - x)
    foreach(fill_halo_regions!, (ρ, wˢ))

    # What is written of the limiter: all levels with the first halo cells at the sides, and one level of halo below and
    # above the interior. Where these two halos meet, nobody writes
    with_first_halo(θ) = vcat(vec(Array(view(parent(θ), 6:Nx+7, 6:Ny+7, 7:Nz+6))),
                              vec(Array(view(parent(θ), 7:Nx+6, 7:Ny+6, 6:6))), vec(Array(view(parent(θ), 7:Nx+6, 7:Ny+6, Nz+7:Nz+7))))

    function limiter_and_tendency(c, scheme, plain; counts = nothing)
        find_lines_with_tracer!((scheme.bounds.lines,), grid, (c,))
        isnothing(counts) || copyto!(scheme.bounds.lines.counts, UInt32[counts, counts])
        lines, θ, G = scheme.bounds.lines, scheme.bounds.limiter, CenterField(grid)
        fill!(parent(θ), NaN); fill!(parent(G), NaN)
        launch_limiter_visits_or_batch!(horizontally_extended_interior_kernel_parameters(grid), (θ,), grid, (scheme,), (c,), (lines,))
        fill_bottom_and_top_halo!((θ,))
        launch_visits_or_batch!(arch, grid, (G,), (scheme,), U, (c,), ρ, wˢ, (lines,), Val(-1), Val(false))

        G₀ = CenterField(grid)
        fill!(parent(plain.bounds.limiter), NaN)
        compute_bounds_preserving_limiters!((plain,), grid, (c,))
        fill_bottom_and_top_halo!((plain.bounds.limiter,))
        batched_tracer_flux_divergence!((G₀,), grid, (plain,), U, (c,); density = ρ, vertical_velocity_offset = wˢ)
        return with_first_halo(θ), with_first_halo(plain.bounds.limiter), Array(interior(G)), Array(interior(G₀))
    end
    # On a CPU the two forms are free to fuse other products, so there the last digit may differ. Where nothing comes, both have to be zero
    same(a, b) = arch isa GPU ? all(a .== b) : all((a .== 0) .== (b .== 0)) && isapprox(a, b; rtol = 1e-5)

    scheme, plain = scheme_with_lines(grid), plain_scheme(grid)

    @testset "Lines with tracer [$(typeof(arch)), $FT]: $name" for (name, values) in somewhere
        c = tracer(grid, values)
        find_lines_with_tracer!((scheme.bounds.lines,), grid, (c,))
        lines = scheme.bounds.lines
        occupied, reached = lines_by_definition(grid, c)
        @test unpacked(lines.occupied) == occupied
        @test all(unpacked(lines.reached) .>= reached)              # never too few
        @test unpacked(lines.reached) == reached                    # and not more than needed
        @test Array(lines.counts) == [count(occupied), count(reached)]

        θ, θ₀, G, G₀ = limiter_and_tendency(c, scheme, plain)
        @test !any(isnan, θ) && !any(isnan, G)
        @test same(θ, θ₀)
        @test same(G, G₀)
    end

    @testset "One of the two forms runs [$(typeof(arch)), $FT]" begin
        c = tracer(grid, somewhere["the seams"])
        all_lines = 3Ny * Nz
        for counts in (0, 60all_lines ÷ 100, 60all_lines ÷ 100 + 1, 75all_lines ÷ 100, 75all_lines ÷ 100 + 1, all_lines)
            θ, θ₀, G, G₀ = limiter_and_tendency(c, scheme, plain; counts)
            @test !any(isnan, θ) && !any(isnan, G)
            @test same(θ, θ₀) && same(G, G₀)
        end
        count_pair(occupied, reached) = UInt32[occupied, reached]
        @test visit_lines((count_pair(0, 75all_lines ÷ 100),), Val(REACHED), grid)
        @test !visit_lines((count_pair(0, 75all_lines ÷ 100 + 1),), Val(REACHED), grid)
        # Two tracers are visited alone only if both together have few lines
        @test !visit_lines((count_pair(all_lines, 0), count_pair(all_lines, 0)), Val(OCCUPIED), grid)
        @test visit_lines((count_pair(all_lines, 0), count_pair(0, 0)), Val(OCCUPIED), grid)
    end

    @testset "A line that dries out keeps nothing of the last stage [$(typeof(arch)), $FT]" begin
        wet, dry = tracer(grid, somewhere["everywhere"]), tracer(grid, somewhere["one cell"])
        lines, θ, G = scheme.bounds.lines, scheme.bounds.limiter, CenterField(grid)
        for c in (wet, dry)         # the outputs of the first stage are in place when the second one begins
            find_lines_with_tracer!((lines,), grid, (c,))
            launch_limiter_visits_or_batch!(horizontally_extended_interior_kernel_parameters(grid), (θ,), grid, (scheme,), (c,), (lines,))
            fill_bottom_and_top_halo!((θ,))
            launch_visits_or_batch!(arch, grid, (G,), (scheme,), U, (c,), ρ, wˢ, (lines,), Val(-1), Val(false))
        end
        θ₁, θ₀, G₁, G₀ = limiter_and_tendency(dry, scheme, plain)
        @test any(!iszero, G₀) && same(Array(interior(G)), G₀)
        @test same(with_first_halo(θ), θ₀)
    end

    @testset "The limiter of a single tracer finds its lines, too [$(typeof(arch)), $FT]" begin
        find_lines_with_tracer!((scheme.bounds.lines,), grid, (tracer(grid, ()),))
        c = tracer(grid, somewhere["the seams"])
        update_bounds_preserving_limiter!(scheme, grid, c)
        @test unpacked(scheme.bounds.lines.reached) == last(lines_by_definition(grid, c))
    end

    # Fails if a value for a whole block of levels is computed at the block's first level: here that level isn't visited. The
    # tracer moves through the last face of a warp, where a thread has no neighbor to take a value from
    @testset "Levels that begin no block of 8 or 32 [$(typeof(arch)), $FT]" for k in (4, 15, 22, 30, 38, 46, 54, 62, 68)
        c = tracer(grid, ((L, 4, k) => 1, (L + 1, 4, k) => 2))
        find_lines_with_tracer!((scheme.bounds.lines,), grid, (c,))
        visited = findall(unpacked(scheme.bounds.lines.reached)[:, 1, 4])
        @test visited == k-1:k+1 && !any(k -> k % 8 == 1, visited)
        θ, θ₀, G, G₀ = limiter_and_tendency(c, scheme, plain)
        @test any(!iszero, G₀[L, 4, visited]) && same(G, G₀)
    end

    @testset "Tracers with and without lines don't share a batch [$(typeof(arch)), $FT]" begin
        mixed = (scheme, plain, scheme)
        with, without = split_by_lines(mixed, (1, 2, 3), (:a, :b, :c))
        @test with == ((1, 3), (:a, :c)) && without == ((2,), (:b,))
        @test split_by_lines((), ()) == (((),), ((),))
        # All tendencies arrive where they belong, with one offset for all and with one for each
        cs = Tuple(tracer(grid, somewhere[name]) for name in ("the seams", "everywhere", "one line wide"))
        for offsets in (wˢ, (wˢ, nothing, wˢ))
            Gs, G₀s = ntuple(_ -> CenterField(grid), 3), ntuple(_ -> CenterField(grid), 3)
            schemes, plains = (scheme_with_lines(grid), plain_scheme(grid), scheme_with_lines(grid)), ntuple(_ -> plain_scheme(grid), 3)
            for (s, G) in ((schemes, Gs), (plains, G₀s))
                fill_bottom_and_top_halo!(compute_bounds_preserving_limiters!(s, grid, cs))
                batched_tracer_flux_divergence!(G, grid, s, U, cs; density = ρ, vertical_velocity_offset = offsets)
            end
            @test all(same(Array(interior(G)), Array(interior(G₀))) for (G, G₀) in zip(Gs, G₀s))
        end
    end

    @testset "A line that the map forgets is found by these tests [$(typeof(arch)), $FT]" begin
        c = tracer(grid, somewhere["one cell"])
        find_lines_with_tracer!((scheme.bounds.lines,), grid, (c,))
        lines, G, G₀ = scheme.bounds.lines, CenterField(grid), CenterField(grid)
        compute_bounds_preserving_limiters!((plain,), grid, (c,))
        fill_bottom_and_top_halo!((plain.bounds.limiter,))
        copyto!(parent(scheme.bounds.limiter), parent(plain.bounds.limiter))
        @allowscalar lines.reached[1, 2, 5] = 0                     # the row north of the cell
        launch_visits_or_batch!(arch, grid, (G,), (scheme,), U, (c,), ρ, wˢ, (lines,), Val(-1), Val(false))
        batched_tracer_flux_divergence!((G₀,), grid, (plain,), U, (c,); density = ρ, vertical_velocity_offset = wˢ)
        @test !same(Array(interior(G)), Array(interior(G₀)))
    end

    @testset "Nothing is known about what lies beyond a wall [$(typeof(arch)), $FT]" begin
        channel = test_grid(arch, FT; topology = (Bounded, Bounded, Bounded))
        lines = TracerLines(channel)
        find_lines_with_tracer!((lines,), channel, (tracer(channel, ()),))
        reached = unpacked(lines.reached)
        @test all(reached[:, [1, 3], :]) && all(reached[:, :, [1, Ny]]) && !any(reached[:, 2, 2:Ny-1])
        @test !any(unpacked(lines.occupied))
    end

    @testset "What a halo cell below or above holds can come in [$(typeof(arch)), $FT]" begin
        c = tracer(grid, ())
        @allowscalar (c[40, 3, 0] = 1; c[70, 6, Nz + 1] = 1)
        find_lines_with_tracer!((scheme.bounds.lines,), grid, (c,))
        reached = findall(unpacked(scheme.bounds.lines.reached))
        @test reached == [CartesianIndex(1, 2, 3), CartesianIndex(Nz, 3, 6)]
    end
end
