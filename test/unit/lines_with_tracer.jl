include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: materialize_advection, batched_tracer_flux_divergence!, compute_bounds_preserving_limiters!, update_bounds_preserving_limiter!,
                              BoundsPreservation, BoundsPreservingWENO, WENO, TracerLines, visit_lines,
                              launch_visits_or_batch!, split_by_lines, holds_something, LINE_LENGTH, limit_and_mark_lines!, limit_halo_cells!,
                              find_reached_lines!, lines_reached_by_any!, tracer_lines
using Oceananigans.Utils: configure_kernel, switched_on
using KernelAbstractions: KernelAbstractions
using Adapt: Adapt
using Oceananigans.BoundaryConditions: fill_bottom_and_top_halo!
using Oceananigans.TimeSteppers: AdaptiveVerticallyImplicitDiscretization
using CUDA: @allowscalar
using Oceananigans: Advection

# Stands for the conversion of a launch, and shows which array a field got
struct Wrapping end
struct Wrapped{A}
    array :: A
end
Adapt.adapt_storage(::Wrapping, a::AbstractArray) = Wrapped(a)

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
    bounds = BoundsPreservation(b.minimum_value, b.maximum_value, b.maximum_courant_number; b.limiter, lines=TracerLines(grid))
    N, WCT = 3, typeof(scheme).parameters[3]
    return WENO{N, FT, WCT}(bounds, scheme.boundary_extrapolation, scheme.advecting_velocity_scheme, scheme.time_discretization)
end

# The kernel that computes the limiter finds the lines
function limit!(scheme, grid, c)
    compute_bounds_preserving_limiters!((scheme,), grid, (c,))
    fill_bottom_and_top_halo!((scheme.bounds.limiter,))
    return nothing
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
    Nz = size(grid, 3)
    held(i, j, k) = 1 <= k <= Nz && holds_something(a[i + Hx, j + Hy, k + Hz])
    occupied = [any(held(i, j, k) for i in L*(line-1)+1:L*line) for k in 1:Nz, line in 1:Nx÷L, j in 1:Ny]
    beside(i, j, k) = any(held(i + s, j, k) | held(i, j + s, k) | held(i, j, k + s) for s in (-1, 1))
    reached = [any(held(i, j, k) || beside(i, j, k) for i in L*(line-1)+1:L*line) for k in 1:Nz, line in 1:Nx÷L, j in 1:Ny]
    return occupied, reached
end

# A scheme that two kernels calculate with to the last digit. On a processor the default division of the weights is a fast one, which a compiler puts
# together in another way in each kernel: there the weights get ordinary divisions
same_in_each_kernel(::GPU, scheme) = scheme
same_in_each_kernel(::CPU, scheme::WENO{N, FT}) where {N, FT} =
    WENO{N, FT, Oceananigans.Utils.NormalDivision}(scheme.bounds, scheme.boundary_extrapolation, scheme.advecting_velocity_scheme, scheme.time_discretization)

# A warp of a processor has one thread and is never a line, so a kernel that marks lines says that something is everywhere, and its words show no
# fault. During `f` each thread stands for its line
with_threads_as_lines(f, ::GPU) = f()
function with_threads_as_lines(f, ::CPU)
    Core.eval(Advection, :(@inline has_one_line(i::Int, ::Val{true}) = true))
    try
        return Base.invokelatest(f)
    finally
        Base.delete_method(Base.invokelatest(which, Advection.has_one_line, (Int, Val{true})))
    end
end

# The visits level by level, each asking for its own bit: what the words of bits have to give
KernelAbstractions.@kernel function visit_level_by_level!(G, grid, scheme, ρ, u, v, w, offset, c, reached, sign, accumulate)
    i, j = KernelAbstractions.@index(Global, NTuple)
    line = Advection.line_index(i)
    below, F = -1, zero(grid)
    for k in 1:size(grid, 3)
        if (@inbounds(reached[(k - 1) ÷ 32 + 1, line, j]) >> ((k - 1) % 32)) & 1 != 0
            F = Advection.visit_flux_divergence!(i, j, k, G, grid, scheme, ρ, u, v, w, offset, c, sign, accumulate, F, below != k - 1)
            below = k
        elseif accumulate isa Val{false}
            Advection.store_flux_divergence!(G, i, j, k, zero(grid), sign, Val(false))
        end
    end
end

unpacked(bits, Nz = Nz) = (b = Array(bits); [(b[(k - 1) ÷ 32 + 1, line, j] >> ((k - 1) % 32)) & 1 == 1 for k in 1:Nz, line in axes(b, 2), j in axes(b, 3)])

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

    function limiter_and_tendency(c, scheme, plain)
        lines, θ, G = scheme.bounds.lines, scheme.bounds.limiter, CenterField(grid)
        fill!(parent(θ), NaN); fill!(parent(G), NaN)
        limit!(scheme, grid, c)
        launch_visits_or_batch!(arch, grid, (G,), (scheme,), U, (c,), ρ, wˢ, (lines,), Val(-1), Val(false))

        G₀ = CenterField(grid)
        fill!(parent(plain.bounds.limiter), NaN)
        compute_bounds_preserving_limiters!((plain,), grid, (c,))
        fill_bottom_and_top_halo!((plain.bounds.limiter,))
        # (against the kernel for whole columns, as on a large grid. The one that goes cell by cell rounds other last digits)
        Advection.ZSTREAM_ON_EVERY_GRID[] = true
        batched_tracer_flux_divergence!((G₀,), grid, (plain,), U, (c,); density = ρ, vertical_velocity_offset = wˢ)
        Advection.ZSTREAM_ON_EVERY_GRID[] = false
        return with_first_halo(θ), with_first_halo(plain.bounds.limiter), Array(interior(G)), Array(interior(G₀))
    end
    # On a CPU the two forms are free to fuse other products, so there the last digit may differ. Where nothing comes, both have to be zero
    same(a, b) = arch isa GPU ? all(a .== b) : all((a .== 0) .== (b .== 0)) && isapprox(a, b; rtol = 1e-5)

    scheme, plain = scheme_with_lines(grid), plain_scheme(grid)

    @testset "Lines with tracer [$(typeof(arch)), $FT]: $name" for (name, values) in somewhere
        c = tracer(grid, values)
        lines = scheme.bounds.lines
        occupied, reached = lines_by_definition(grid, c)
        limit!(scheme, grid, c)
        @test unpacked(lines.occupied) == occupied
        @test all(unpacked(lines.reached) .>= reached)              # never too few
        @test unpacked(lines.reached) == reached                    # and not more than needed
        @test Array(lines.counts) == [count(reached)]

        θ, θ₀, G, G₀ = limiter_and_tendency(c, scheme, plain)
        @test !any(isnan, θ) && !any(isnan, G)
        @test same(θ, θ₀)
        @test same(G, G₀)
    end

    @testset "One of the two forms runs [$(typeof(arch)), $FT]" begin
        cs = (tracer(grid, somewhere["the seams"]), tracer(grid, somewhere["one line wide"]))
        all_lines = 3Ny * Nz
        for counts in ((0, 0), (all_lines, 0), (75all_lines ÷ 100, 75all_lines ÷ 100), (all_lines, all_lines ÷ 2 + 1), (all_lines, all_lines))
            schemes, plains = map(_ -> scheme_with_lines(grid), cs), map(_ -> plain_scheme(grid), cs)
            foreach((s, c) -> limit!(s, grid, c), schemes, cs)
            fill_bottom_and_top_halo!(compute_bounds_preserving_limiters!(plains, grid, cs))
            all_of_them = map(s -> s.bounds.lines, schemes)
            foreach((lines, n) -> copyto!(lines.counts, UInt32[n]), all_of_them, counts)
            Gs, G₀s = map(_ -> CenterField(grid), cs), map(_ -> CenterField(grid), cs)
            foreach(G -> fill!(parent(G), NaN), Gs)
            launch_visits_or_batch!(arch, grid, Gs, schemes, U, cs, ρ, wˢ, all_of_them, Val(-1), Val(false))
            batched_tracer_flux_divergence!(G₀s, grid, plains, U, cs; density = ρ, vertical_velocity_offset = wˢ)
            @test all(same(Array(interior(G)), Array(interior(G₀))) for (G, G₀) in zip(Gs, G₀s))
        end
        # Two tracers are visited alone only if both together have few lines
        @test visit_lines((UInt32[75all_lines ÷ 100], UInt32[75all_lines ÷ 100]), grid)
        @test !visit_lines((UInt32[75all_lines ÷ 100 + 1], UInt32[75all_lines ÷ 100 + 1]), grid)
        @test visit_lines((UInt32[all_lines], UInt32[0]), grid)
        @test !visit_lines((UInt32[all_lines], UInt32[all_lines]), grid)
        @test visit_lines((UInt32[all_lines],), grid)               # one always is
    end

    @testset "A line that dries out keeps nothing of the last stage [$(typeof(arch)), $FT]" begin
        wet, dry = tracer(grid, somewhere["everywhere"]), tracer(grid, somewhere["one cell"])
        lines, θ, G = scheme.bounds.lines, scheme.bounds.limiter, CenterField(grid)
        for c in (wet, dry)         # the outputs of the first stage are in place when the second one begins
            limit!(scheme, grid, c)
            launch_visits_or_batch!(arch, grid, (G,), (scheme,), U, (c,), ρ, wˢ, (lines,), Val(-1), Val(false))
        end
        θ = with_first_halo(θ)
        θ₁, θ₀, G₁, G₀ = limiter_and_tendency(dry, scheme, plain)
        @test any(!iszero, G₀) && same(Array(interior(G)), G₀)
        @test same(θ, θ₀)
    end

    @testset "The limiter of a single tracer finds its lines, too [$(typeof(arch)), $FT]" begin
        limit!(scheme, grid, tracer(grid, ()))
        c = tracer(grid, somewhere["the seams"])
        update_bounds_preserving_limiter!(scheme, grid, c)
        @test unpacked(scheme.bounds.lines.reached) == last(lines_by_definition(grid, c))
    end

    # Fails if a value for a whole block of levels is computed at the block's first level: here that level isn't visited. The
    # tracer moves through the last face of a warp, where a thread has no neighbor to take a value from
    @testset "Levels that begin no block of 8 or 32 [$(typeof(arch)), $FT]" for k in (4, 15, 22, 30, 38, 46, 54, 62, 68)
        c = tracer(grid, ((L, 4, k) => 1, (L + 1, 4, k) => 2))
        limit!(scheme, grid, c)
        visited = findall(unpacked(scheme.bounds.lines.reached)[:, 1, 4])
        @test visited == k-1:k+1 && !any(k -> k % 8 == 1, visited)
        θ, θ₀, G, G₀ = limiter_and_tendency(c, scheme, plain)
        @test any(!iszero, G₀[L, 4, visited]) && same(G, G₀)
    end

    # Through the functions that a model calls, with the column kernels, as on a large grid. Between the two rounds the tracers
    # change places, so that lines of the first round would be wrong ones in the second
    function tendencies_of_a_model(schemes, rounds; offsets = wˢ, after_limiters = () -> nothing)
        Advection.ZSTREAM_ON_EVERY_GRID[] = true
        Gs = map(_ -> CenterField(grid), schemes)
        states() = [s.bounds.lines.owner.state for s in schemes if !isnothing(s.bounds.lines)]
        try
            for cs in rounds
                fill_bottom_and_top_halo!(compute_bounds_preserving_limiters!(schemes, grid, cs))
                @test all(==(Advection.CURRENT), states())
                after_limiters()
                visited = all(==(Advection.CURRENT), states())
                batched_tracer_flux_divergence!(Gs, grid, schemes, U, cs; density = ρ, vertical_velocity_offset = offsets)
                @test all(==(visited && switched_on("F164") ? Advection.USED : Advection.OLD), states())   # so the launch that visits lines was made, or wasn't
            end
        finally
            Advection.ZSTREAM_ON_EVERY_GRID[] = false
        end
        return map(G -> Array(interior(G)), Gs)
    end
    cs = Tuple(tracer(grid, somewhere[name]) for name in ("the seams", "one line wide", "between two words of bits", "one cell wide, all levels"))
    rounds = (cs, reverse(cs))

    @testset "Batches of tracers with (+) and without (-) lines [$(typeof(arch)), $FT]: $pattern" for pattern in ("+", "-+", "+-", "+-+", "-+-+", "++--", "--++", "++++")
        n = length(pattern)
        scheme_of(sign) = sign == '+' ? scheme_with_lines(grid) : plain_scheme(grid)
        schemes, plains = map(scheme_of, Tuple(pattern)), ntuple(_ -> plain_scheme(grid), n)
        cases = map(cs -> cs[1:n], rounds)
        @test all(map(same, tendencies_of_a_model(schemes, cases), tendencies_of_a_model(plains, cases)))
        @test all(any(!iszero, G) for G in tendencies_of_a_model(plains, cases))
    end

    @testset "Each warp has one line [$(typeof(arch)), $FT]" begin
        loop, _ = configure_kernel(arch, grid, Val(:xy), Advection._limit_and_mark!; workgroup = Advection.GROUP_OF_LINES)
        @test KernelAbstractions.NDIteration.get(KernelAbstractions.workgroupsize(loop)) == (LINE_LENGTH, 8)

        # Two tracers in a batch, with old bits before each launch. If a warp doesn't have one line, it says that
        # something is everywhere. (In groups of 48 x 5 some warps have one, and some don't.) Without warps the shape doesn't matter
        values = (1.0f-3, -1.0f-6, -0.0f0, 1.0f-45, 1.0f2)
        scattered = Tuple((rand(1:Nx), rand(1:Ny), rand(1:Nz)) => rand(values) for _ in 1:200)
        cs = (tracer(grid, scattered), tracer(grid, somewhere["the seams"]))
        for shape in ((LINE_LENGTH, 8), (64, 4), (16, 8), (48, 5))
            schemes, plains = map(_ -> scheme_with_lines(grid), cs), map(_ -> plain_scheme(grid), cs)
            all_lines, θs = map(s -> s.bounds.lines, schemes), map(s -> s.bounds.limiter, schemes)
            for lines in all_lines, name in (:occupied, :reached, :first_cells, :last_cells, :beyond)
                bits = getfield(lines, name)
                copyto!(bits, rand(eltype(bits), size(bits)))
            end
            limit_and_mark_lines!(θs, grid, schemes, cs, all_lines; workgroup = Val(shape))
            limit_halo_cells!(θs, grid, schemes, cs)
            find_reached_lines!(all_lines, grid)
            compute_bounds_preserving_limiters!(plains, grid, cs)
            for (c, lines, θ, plain) in zip(cs, all_lines, θs, plains)
                occupied, reached = lines_by_definition(grid, c)
                if arch isa CPU || shape[1] % LINE_LENGTH == 0
                    @test unpacked(lines.occupied) == occupied && unpacked(lines.reached) == reached
                elseif shape[1] == 16
                    @test all(unpacked(lines.reached))
                else
                    @test all(unpacked(lines.reached) .>= reached)
                end
                @test Array(lines.counts) == [count(unpacked(lines.reached))]
                @test same(Array(interior(θ)), Array(interior(plain.bounds.limiter)))
            end
            # A thread for each row of lines counts the same
            counts = map(lines -> Array(lines.counts), all_lines)
            foreach(lines -> lines.owner.state = Advection.MARKED, all_lines)
            withenv(() -> find_reached_lines!(all_lines, grid), "AEOLUS_INFRA_DISABLE" => get(ENV, "AEOLUS_INFRA_DISABLE", "") * ",F159")
            @test map(lines -> Array(lines.counts), all_lines) == counts
        end
    end

    # A launch on a GPU takes these types apart and builds them anew, and one on a CPU doesn't. So this is done here
    @testset "Each field arrives in a kernel under its own name [$(typeof(arch)), $FT]" begin
        lines = TracerLines(grid)
        in_a_kernel = Adapt.adapt(Wrapping(), lines)
        @test all(getfield(in_a_kernel, name).array === getfield(lines, name) for name in fieldnames(TracerLines) if name !== :owner)
        @test isnothing(in_a_kernel.owner)

        bounds = BoundsPreservation(FT(1), FT(2), FT(1//3); limiter=[FT(4)], lines)
        in_a_kernel = Adapt.adapt(Wrapping(), bounds)
        @test all(getfield(in_a_kernel, name) === getfield(bounds, name) for name in fieldnames(BoundsPreservation) if name ∉ (:limiter, :lines))
        @test allunique(getfield(bounds, name) for name in fieldnames(BoundsPreservation) if name ∉ (:limiter, :lines))
        @test in_a_kernel.limiter.array === bounds.limiter
        @test isnothing(in_a_kernel.lines)
    end

    # A step of a model isn't recorded as a graph if a time series could hide somewhere in its type
    @testset "A model with lines can be recorded [$(typeof(arch)), $FT]" begin
        could_hide_a_time_series = Oceananigans.OutputReaders.has_field_time_series
        @test !could_hide_a_time_series(typeof(scheme_with_lines(grid)))
        @test could_hide_a_time_series(typeof(Ref{Any}(1)))         # as the guard once was
    end

    @testset "Old lines are never believed [$(typeof(arch)), $FT]" begin
        expected = tendencies_of_a_model((plain_scheme(grid),), map(cs -> cs[1:1], rounds))
        s = scheme_with_lines(grid)
        lines = s.bounds.lines
        first_round, second_round = first(rounds)[1:1], last(rounds)[1:1]
        @test all(map(same, tendencies_of_a_model((s,), (first_round, second_round)), expected))
        compute_bounds_preserving_limiters!((s,), grid, first_round)
        @test Advection.are_current(lines, first(first_round))
        @test !Advection.are_current(lines, first(second_round))    # they are of another field
        @allowscalar Advection.launch_limiter_batch!((s, plain_scheme(grid)), grid, (first(second_round), first(second_round)))
        @test lines.owner.state === Advection.OLD                   # this batch marks nothing

        # The fault: somebody computes the limiter without marking. The bits are those of the first round then
        tendencies_of_a_model((s,), (first_round,))
        old_bits = map(copy, (lines.reached, lines.counts))
        bits_of_the_first_round() = foreach(copyto!, (lines.reached, lines.counts), old_bits)
        forget() = (bits_of_the_first_round(); Advection.forget_lines!(lines))
        believe() = (bits_of_the_first_round(); lines.owner.state = Advection.CURRENT)
        @test all(map(same, tendencies_of_a_model((s,), (second_round,); after_limiters = forget), expected))
        @test !all(map(same, tendencies_of_a_model((s,), (second_round,); after_limiters = believe), expected))
    end

    @testset "The kernel behind the fluxes gets the lines of all tracers together [$(typeof(arch)), $FT]" begin
        withenv("AEOLUS_INFRA_ENABLE" => "F164") do
            n = 3
            schemes = ntuple(_ -> scheme_with_lines(grid), n)
            all_lines = map(tracer_lines, schemes)
            Gs = ntuple(_ -> CenterField(grid), n)
            function fluxes!(cs, accumulate = Val(false); on_every_grid = true)
                fill_bottom_and_top_halo!(compute_bounds_preserving_limiters!(schemes, grid, cs))
                Advection.ZSTREAM_ON_EVERY_GRID[] = on_every_grid
                batched_tracer_flux_divergence!(Gs, grid, schemes, U, cs; density = ρ, vertical_velocity_offset = wˢ, accumulate)
                Advection.ZSTREAM_ON_EVERY_GRID[] = false
            end
            tracers, others = map(cs -> cs[1:n], rounds)
            fluxes!(tracers)
            together = lines_reached_by_any!(all_lines, tracers, grid)
            reached = [last(lines_by_definition(grid, c)) for c in tracers]
            @test unpacked(together) == reduce((a, b) -> a .| b, reached)
            @test any(unpacked(together) .!= first(reached))
            # Where no line is reached, everything that the kernel behind the fluxes could ask for is zero
            dry = repeat(permutedims(.!unpacked(together), (2, 3, 1)), inner = (LINE_LENGTH, 1, 1))
            @test any(dry) && all(iszero(Array(interior(f))[dry]) for f in (tracers..., Gs...))

            @test isnothing(lines_reached_by_any!(all_lines, tracers, grid))              # they are given away once
            fluxes!(tracers)
            @test isnothing(lines_reached_by_any!(all_lines, others, grid))               # these are other fields
            fluxes!(tracers, Val(true))
            @test isnothing(lines_reached_by_any!(all_lines, tracers, grid))              # something else is in the tendencies
            fluxes!(tracers; on_every_grid = false)
            @test isnothing(lines_reached_by_any!(all_lines, tracers, grid))              # the fluxes didn't use them
            fill_bottom_and_top_halo!(compute_bounds_preserving_limiters!(schemes, grid, tracers))
            @test isnothing(lines_reached_by_any!(all_lines, tracers, grid))              # there are no fluxes yet
            fluxes!(tracers)
            @test isnothing(lines_reached_by_any!((all_lines[1], nothing), tracers[1:2], grid))  # one of them has no lines
        end
        # Without the switch, lines that were used don't hold on to their field
        s, c = scheme_with_lines(grid), first(cs)
        tendencies_of_a_model((s,), ((c,),))
        @test isnothing(s.bounds.lines.owner.field)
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
        limit!(scheme, grid, c)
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
        scheme = scheme_with_lines(channel)
        limit!(scheme, channel, tracer(channel, ()))
        lines = scheme.bounds.lines
        reached = unpacked(lines.reached)
        @test all(reached[:, [1, 3], :]) && all(reached[:, :, [1, Ny]]) && !any(reached[:, 2, 2:Ny-1])
        @test !any(unpacked(lines.occupied))
    end

    # A halo can end three levels above the column, and a block of levels must not be read beyond it. (The larger halo of these
    # tests would hide that, because nobody uses what is read there)
    @testset "No level above the last one is loaded [$FT]" begin
        levels = reshape(FT.(1:30), 1, 1, :)      # each holds its own number
        for last in 9:22, k in 1:last
            @test Advection.load_levels(levels, 1, 1, Int32(k), Int32(last), Val(8)) == ntuple(n -> FT(min(k + n - 1, last)), 8)
        end
    end

    # Dry and wet blocks of 8 levels in any order, in columns that end after each number of levels of a block, or at the end of a word of
    # bits. All bits above the last level have to be zero, or the counts are wrong
    @testset "A column of $height levels [$(typeof(arch)), $FT]" for height in (4, 7, 8, 9, 10, 11, 13, 14, 16, 31, 32, 33, 40, 63, 64, 65, 98, 100, 103)
        column_grid = test_grid(arch, FT; Nz = height)
        for wet_blocks in (0.0, 0.2, 0.6, 1.0), wet_levels in (0.2, 1.0)
            values = [(i, j, k) => rand((1, -2, 1.0f-30, -0.0f0)) for line in 0:Nx÷L-1, j in 1:Ny for block in 0:(height - 1)÷8 if rand() < wet_blocks
                      for k in 8block+1:min(8block + 8, height) if rand() < wet_levels for i in L * line .+ (rand(1:L), rand((1, L)))]
            c, s, p = tracer(column_grid, values), scheme_with_lines(column_grid), plain_scheme(column_grid)
            lines = s.bounds.lines
            for name in (:occupied, :reached, :first_cells, :last_cells, :beyond)
                bits = getfield(lines, name)
                copyto!(bits, rand(eltype(bits), size(bits)))
            end
            foreach(scheme -> fill!(parent(scheme.bounds.limiter), NaN), (s, p))
            foreach(scheme -> compute_bounds_preserving_limiters!((scheme,), column_grid, (c,)), (s, p))
            with_rim(θ) = Array(view(parent(θ), 6:Nx+7, 6:Ny+7, 7:height+6))
            @test same(with_rim(s.bounds.limiter), with_rim(p.bounds.limiter))

            @test all(isnan, Array(parent(s.bounds.limiter))[:, :, [1:6; height+7:height+12]])      # and nothing above or below
            occupied, reached = lines_by_definition(column_grid, c)
            @test unpacked(lines.occupied, height) == occupied && unpacked(lines.reached, height) == reached
            a = holds_something.(Array(interior(c)))
            @test unpacked(lines.first_cells, height) == [a[L*(line-1)+1, j, k] for k in 1:height, line in 1:Nx÷L, j in 1:Ny]
            @test unpacked(lines.last_cells, height) == [a[L*line, j, k] for k in 1:height, line in 1:Nx÷L, j in 1:Ny]
            @test sum(count_ones, Array(lines.occupied)) == count(occupied)
        end
    end

    # A word of bits says at once which levels get a zero and which are visited. (The last level of a word, columns that end within one or
    # with one, and nothing above the last level.) Between walls and in a periodic box, and with tendencies that are there already
    @testset "Visits of $height levels [$(typeof(arch)), $T, $(nameof(z_topology)) in z]" for T in (Float32, Float64), z_topology in (Bounded, Periodic),
                                                                                     height in (1, 2, 3, 4, 7, 8, 9, 31, 32, 33, 40, 63, 64, 65, 100)
        z_topology === Periodic && height < 6 && continue      # (a periodic halo can't be larger than the grid)
        g = test_grid(arch, T; Nz = height, topology = (Periodic, Periodic, z_topology))
        V, density, fall = winds(g), CenterField(g), ZFaceField(g)
        set!(density, (x, y, z) -> exp(-z) * (1 + x / 10)); set!(fall, (x, y, z) -> -1 - x); foreach(fill_halo_regions!, (density, fall))
        c = tracer(g, Tuple((i, j, k) => 1 + rand() for i in 1:Nx, j in 1:Ny, k in 1:height))
        s = same_in_each_kernel(arch, scheme_with_lines(test_grid(arch, T; Nz = height)))      # (only a grid with walls has lines of its own)
        parent(s.bounds.limiter) .= on_architecture(arch, rand(T, size(parent(s.bounds.limiter))))
        reached, counts, workgroup = s.bounds.lines.reached, (s.bounds.lines.counts,), Advection.advection_workgroup(arch)
        below_the_top(word) = ~UInt32(0) >> (32 - min(32, height - 32(word - 1)))
        maps = Any[(word, line, j) -> UInt32(0), (word, line, j) -> ~UInt32(0), (word, line, j) -> rand(UInt32), (word, line, j) -> rand(UInt32) & rand(UInt32) & rand(UInt32)]
        for level in (1, 8, 9, 32, 33, height)
            push!(maps, (word, line, j) -> word == (level - 1) ÷ 32 + 1 ? one(UInt32) << ((level - 1) % 32) : UInt32(0))
        end
        for bits in maps, accumulate in (false, true)
            copyto!(reached, [bits(word, line, j) & below_the_top(word) for word in axes(reached, 1), line in axes(reached, 2), j in axes(reached, 3)])
            results = map((visit_level_by_level!, Advection._visit_flux_divergence!, Advection._visit_words_of_lines!)) do kernel!
                G = CenterField(g); fill!(parent(G), accumulate ? 3 : NaN)
                asks_counts = kernel! === visit_level_by_level! ? () : (counts,)
                launch!(arch, g, :xy, kernel!, G, g, s, density, V.u, V.v, V.w, fall, c, reached, asks_counts..., Val(-1), Val(accumulate); workgroup)
                Array(parent(G))
            end
            @test isequal(results[1], results[2])      # (also in the halos, where nothing is written)
            @test isequal(results[1], results[3])
        end
    end

    # The kernel whose levels load their stencils by address, against the one that hands values on: the limiter, and every bit of the map. (Where a
    # processor has no warps, each thread answers for itself. With `Val(true)` it stores the bits that it finds, too)
    with_threads_as_lines(arch) do
    @testset "The limiter by address, $height levels [$(typeof(arch)), $T, $(nameof(z_topology)) in z]" for T in (Float32, Float64), z_topology in (Bounded, Periodic),
                                                                                                   height in (1, 2, 3, 4, 7, 8, 9, 31, 32, 33, 40, 63, 64, 65, 98, 100, 103, 104)
        z_topology === Periodic && height < 6 && continue
        g = test_grid(arch, T; Nz = height, topology = (Periodic, Periodic, z_topology))
        Advection.reads_whole_blocks(g) || (@test height in (1, 9, 33, 65); continue)      # (these end more than six levels, the halo of this grid, before the end of a block)
        some = (T(1), T(-2), T(1.0f-30), T(-0.0f0), T(NaN), T(3.0f5))
        contents = Any[(), Tuple((i, j, k) => 1 + rand(T) for i in 1:Nx, j in 1:Ny, k in 1:height), Tuple((rand(1:Nx), rand(1:Ny), rand(1:height)) => rand(some) for _ in 1:300),
                       Tuple((rand(1:Nx), rand(1:Ny), rand(1:height)) => rand(T) for _ in 1:20)]
        foreach(level -> level <= height && push!(contents, ((L, 3, level) => T(1), (L + 1, 5, level) => T(2), (50, 4, level) => T(1e-20))), unique((1, 8, 9, 32, 33, height)))
        some_bits = 0
        for (n, content) in enumerate(contents), maximum in (Inf, 4), warps in (Val(false), Val(true))
            c = tracer(g, content)
            n == 1 && (view(parent(c), 12, 9, height + 7) .= 1; view(parent(c), 70, 8, 6) .= 1)      # (nothing but in the halos above and below)
            results = map((Advection._limit_and_mark!, Advection._limit_and_mark_by_address!)) do kernel!
                s = same_in_each_kernel(arch, scheme_with_lines(test_grid(arch, T; Nz = height))); b = s.bounds
                bounds = BoundsPreservation(b.minimum_value, T(maximum), b.maximum_courant_number; b.limiter, b.lines)
                s = WENO{3, T, typeof(s).parameters[3]}(bounds, s.boundary_extrapolation, s.advecting_velocity_scheme, s.time_discretization)
                launched = kernel! === Advection._limit_and_mark! ? s : Advection.without_infinite_maximum(s)
                fill!(parent(b.limiter), 7)
                names = (:occupied, :first_cells, :last_cells, :beyond)
                foreach(name -> fill!(getfield(b.lines, name), 0xaaaaaaaa), names)
                launch!(arch, g, :xy, kernel!, b.limiter, g, launched, c, b.lines, warps, Val(8); workgroup = Advection.GROUP_OF_LINES)
                (Array(parent(b.limiter)), map(name -> Array(getfield(b.lines, name)), names))
            end
            (θ, words), (θ′, words′) = results
            @test isequal(θ, θ′)
            @test words == words′
            warps === Val(true) && (some_bits += count(word -> count_ones(word) in 1:min(height, 32)-1, first(words)))      # (of the words of the occupied lines)
        end
        @test height == 1 || some_bits > 0
    end
    end

    @testset "An infinite maximum leaves the launch, and a finite one stays [$(typeof(arch)), $FT]" begin
        with(maximum) = (b = scheme.bounds; WENO{3, FT, typeof(scheme).parameters[3]}(BoundsPreservation(b.minimum_value, FT(maximum), b.maximum_courant_number; b.limiter, b.lines),
                                                                                    scheme.boundary_extrapolation, scheme.advecting_velocity_scheme, scheme.time_discretization))
        @test Advection.without_infinite_maximum(with(Inf)).bounds isa Advection.BoundsPreservationFromBelow
        @test Advection.without_infinite_maximum(with(1)) === with(1) && Advection.without_infinite_maximum(with(-Inf)) === with(-Inf)
        @test Advection.reads_whole_blocks(test_grid(arch, FT; Nz = 100)) && !Advection.reads_whole_blocks(test_grid(arch, FT; Nz = 97))
        arch isa CPU && @test !Advection.has_one_line(1, Val(true))      # (`with_threads_as_lines` is over)
    end

    # The rim is copied where both directions are periodic, and computed elsewhere
    @testset "The limiter of the first halo cells [$(typeof(arch)), $FT]: $topology" for topology in ((Periodic, Periodic, Bounded), (Periodic, Bounded, Bounded), (Bounded, Periodic, Bounded), (Bounded, Bounded, Bounded))
        other_grid = test_grid(arch, FT; topology)
        rim_and_interior(θ) = Array(view(parent(θ), 6:Nx+7, 6:Ny+7, 7:Nz+6))
        for name in ("the seams", "everywhere", "first cell of a line, last of another")
            s, p, c = scheme_with_lines(other_grid), plain_scheme(other_grid), tracer(other_grid, somewhere[name])
            foreach(scheme -> fill!(parent(scheme.bounds.limiter), NaN), (s, p))
            foreach(scheme -> compute_bounds_preserving_limiters!((scheme,), other_grid, (c,)), (s, p))
            @test same(rim_and_interior(s.bounds.limiter), rim_and_interior(p.bounds.limiter))
        end
    end

    @testset "What a halo cell below or above holds can come in [$(typeof(arch)), $FT]" begin
        c = tracer(grid, ())
        @allowscalar (c[40, 3, 0] = 1; c[70, 6, Nz + 1] = 1)
        limit!(scheme, grid, c)
        reached = findall(unpacked(scheme.bounds.lines.reached))
        @test reached == [CartesianIndex(1, 2, 3), CartesianIndex(Nz, 3, 6)]
    end
end
