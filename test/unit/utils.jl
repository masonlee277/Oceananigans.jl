include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Utils: TabulatedFunction, foreach_name, SumOfArrays,
    TunedLaunchConfig, autotune_mode, set_autotune_mode!,
    load_autotune_cache!, save_autotune_cache, clear_autotune_cache!,
    autotune_cache, autotune_measurements, autotuner_config

struct AutotuneMutableBox{A}
    buffer :: A
end

Adapt.adapt_structure(to, box::AutotuneMutableBox) = AutotuneMutableBox(Adapt.adapt(to, box.buffer))

@kernel function _autotune_test_3d!(output, scale, input)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = scale * input[i, j, k] + Float32(i) + Float32(2) * Float32(j) + Float32(3) * Float32(k)
end

@kernel function _autotune_test_accumulate!(output, increment)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] += increment[i, j, k]
end

@kernel function _autotune_test_2d!(output, input)
    i, j = @index(Global, NTuple)
    @inbounds output[i, j, 1] = input[i, j, 1] + Float32(i) * Float32(4) + Float32(j)
end

@kernel function _autotune_test_mapped!(output, input)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = input[i, j, k] * Float32(2) + Float32(i + j + k)
end

@kernel function _autotune_test_miss!(output, input)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = input[i, j, k] - Float32(1)
end

@kernel function _autotune_test_apply!(output, transform, input)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = transform(input[i, j, k])
end

@kernel function _autotune_test_typed!(output, ::Type{FT}, input) where FT
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = Float32(FT(input[i, j, k]) + one(FT))
end

@kernel function _autotune_test_subnormal!(output, input)
    i, j, k = @index(Global, NTuple)
    @inbounds output[i, j, k] = input[i, j, k] / Float32(2)
end

@kernel function _autotune_test_box_and_fields!(box, binary_op, zero_field, constant_field, aliased_view)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        value = binary_op[i, j, k] + zero_field[i, j, k] + constant_field[i, j, k]
        box.buffer[i, j, k] += value
        aliased_view[i, j, k] += Float32(0.5) * value
    end
end

@kernel function _autotune_test_disjoint_slices!(first_slice, second_slice, increment)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        delta = increment[i, j, k]
        first_slice[i, j, k] += delta
        second_slice[i, j, k] += Float32(2) * delta
    end
end

@kernel function _autotune_test_4d!(output, input)
    i, j, k, l = @index(Global, NTuple)
    @inbounds output[i, j, k, l] = input[i, j, k, l] + Float32(i + 2j + 3k + 4l)
end

@kernel function _autotune_test_high_register!(output, input)
    i, j, k = @index(Global, NTuple)
    x = @inbounds input[i, j, k]
    s1 = sin(x + Float32(0.1));  c1 = cos(x + Float32(0.1))
    s2 = sin(x + Float32(0.2));  c2 = cos(x + Float32(0.2))
    s3 = sin(x + Float32(0.3));  c3 = cos(x + Float32(0.3))
    s4 = sin(x + Float32(0.4));  c4 = cos(x + Float32(0.4))
    s5 = sin(x + Float32(0.5));  c5 = cos(x + Float32(0.5))
    s6 = sin(x + Float32(0.6));  c6 = cos(x + Float32(0.6))
    s7 = sin(x + Float32(0.7));  c7 = cos(x + Float32(0.7))
    s8 = sin(x + Float32(0.8));  c8 = cos(x + Float32(0.8))
    s9 = sin(x + Float32(0.9));  c9 = cos(x + Float32(0.9))
    s10 = sin(x + Float32(1.0)); c10 = cos(x + Float32(1.0))
    s11 = sin(x + Float32(1.1)); c11 = cos(x + Float32(1.1))
    s12 = sin(x + Float32(1.2)); c12 = cos(x + Float32(1.2))
    s13 = sin(x + Float32(1.3)); c13 = cos(x + Float32(1.3))
    s14 = sin(x + Float32(1.4)); c14 = cos(x + Float32(1.4))
    s15 = sin(x + Float32(1.5)); c15 = cos(x + Float32(1.5))
    s16 = sin(x + Float32(1.6)); c16 = cos(x + Float32(1.6))
    a1 = exp(Float32(0.05) * (s1 + c2)) + log(Float32(2) + abs(s3 - c4))
    a2 = exp(Float32(0.05) * (s5 + c6)) + log(Float32(2) + abs(s7 - c8))
    a3 = exp(Float32(0.05) * (s9 + c10)) + log(Float32(2) + abs(s11 - c12))
    a4 = exp(Float32(0.05) * (s13 + c14)) + log(Float32(2) + abs(s15 - c16))
    b1 = atan(s1 * c16, c1 * s16 + Float32(1)) + atan(s2 * c15, c2 * s15 + Float32(1))
    b2 = atan(s3 * c14, c3 * s14 + Float32(1)) + atan(s4 * c13, c4 * s13 + Float32(1))
    b3 = atan(s5 * c12, c5 * s12 + Float32(1)) + atan(s6 * c11, c6 * s11 + Float32(1))
    b4 = atan(s7 * c10, c7 * s10 + Float32(1)) + atan(s8 * c9, c8 * s9 + Float32(1))
    @inbounds output[i, j, k] = (a1 * b4 + a2 * b3 + a3 * b2 + a4 * b1) +
                                (s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 +
                                 s9 + s10 + s11 + s12 + s13 + s14 + s15 + s16) *
                                (c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 +
                                 c9 + c10 + c11 + c12 + c13 + c14 + c15 + c16)
end

function launch_autotune_3d!(arch, grid, output, scale, input)
    launch!(arch, grid, :xyz, _autotune_test_3d!, output, scale, input)
    return nothing
end

launch_autotune_3d_allocations(arch, grid, output, scale, input) =
    @allocated launch_autotune_3d!(arch, grid, output, scale, input)

function run_autotune_variants(arch, grid, input, active_map, kernel_parameters; include_miss = true)
    output_3d = CenterField(grid)
    output_2d = CenterField(grid)
    output_offset = CenterField(grid)
    output_interior = CenterField(grid)
    output_mapped = CenterField(grid)
    output_accumulated = CenterField(grid)
    output_miss = CenterField(grid)
    fill!(parent(output_accumulated), Float32(1))
    launch_autotune_3d!(arch, grid, output_3d, Float32(2.5), input)
    launch!(arch, grid, :xy, _autotune_test_2d!, output_2d, input)
    launch!(arch, grid, kernel_parameters, _autotune_test_3d!, output_offset, Float32(1.5), input)
    launch!(arch, grid, :xyz, _autotune_test_3d!, output_interior, Float32(1.25), input; exclude_periphery = true)
    launch!(arch, grid, active_map, _autotune_test_mapped!, output_mapped, input)
    launch!(arch, grid, :xyz, _autotune_test_accumulate!, output_accumulated, input)
    include_miss && launch!(arch, grid, :xyz, _autotune_test_miss!, output_miss, input)
    sync_device!(arch)
    return (output_3d, output_2d, output_offset, output_interior, output_mapped, output_accumulated, output_miss)
end

record_name!(visited, ::Val{n}, ::Val{name}) where {n, name} = push!(visited, (n, name))

function add_name_index!(counts, weights, ::Val{n}, ::Val{name}) where {n, name}
    counts[n] += weights[name]
    return nothing
end

foreach_name_allocations(counts, weights, names) =
    @allocated foreach_name((n, name) -> add_name_index!(counts, weights, n, name), names)

@testset "Utils" begin
    @testset "prettytime" begin
        @test prettytime(0) == "0 seconds"
        @test prettytime(35e-15) == "3.500e-14 seconds"

        @test prettytime(1e-9) == "1 ns"
        @test prettytime(1e-6) == "1 μs"
        @test prettytime(1e-3) == "1 ms"

        @test prettytime(second) == "1 second"
        @test prettytime(minute) == "1 minute"
        @test prettytime(hour) == "1 hour"
        @test prettytime(day) == "1 day"

        @test prettytime(2second) == "2 seconds"
        @test prettytime(4minute) == "4 minutes"
        @test prettytime(8hour) == "8 hours"
        @test prettytime(16day) == "16 days"

        @test prettytime(13.7seconds) == "13.700 seconds"
        @test prettytime(6.666minutes) == "6.666 minutes"
        @test prettytime(1.234hour) == "1.234 hours"
        @test prettytime(40.5days) == "40.500 days"
    end

    @testset "prettysummary" begin
        f4905(x::Integer) = 0
        f4905(x::String) = ""
        f4905(x::AbstractFloat) = 0.0

        @test prettysummary(f4905, false) == "f4905"
        @test prettysummary(f4905, true) == "f4905 (generic function with 3 methods)"
        @test prettysummary(prettysummary, false) == "prettysummary"
        @test contains(prettysummary(prettysummary, true), r"^prettysummary \(generic function with \d+ methods\)$")
        @test contains(prettysummary(x -> x, true), r"^#\d+ \(generic function with 1 method\)$")
    end

    @testset "foreach_name" begin
        visited = Tuple{Int, Symbol}[]
        foreach_name((n, name) -> record_name!(visited, n, name), Val((:a, :b, :c, :d)))
        @test visited == [(1, :a), (2, :b), (3, :c), (4, :d)]

        empty!(visited)
        @test foreach_name((n, name) -> record_name!(visited, n, name), Val(())) === nothing
        @test isempty(visited)

        # Four names: a recursion over `Val`-wrapped names is widened from its third level on
        names   = Val((:a, :b, :c, :d))
        counts  = zeros(Int, 4)
        weights = (a=1, b=2, c=3, d=4)
        foreach_name_allocations(counts, weights, names)
        @test foreach_name_allocations(counts, weights, names) == 0
        @test counts == 2 .* [1, 2, 3, 4]

        # A `NamedTuple` is iterated over its property names
        empty!(visited)
        @test foreach_name((n, name) -> record_name!(visited, n, name), (a=1, b=2, c=3, d=4)) === nothing
        @test visited == [(1, :a), (2, :b), (3, :c), (4, :d)]

        empty!(visited)
        @test foreach_name((n, name) -> record_name!(visited, n, name), NamedTuple()) === nothing
        @test isempty(visited)

        counts .= 0
        foreach_name_allocations(counts, weights, weights)
        @test foreach_name_allocations(counts, weights, weights) == 0
        @test counts == 2 .* [1, 2, 3, 4]
    end

    @testset "SumOfArrays" begin
        a, b, c, d = rand(3), rand(3), rand(3), rand(3)
        for s in (SumOfArrays{2}(a, b), SumOfArrays{3}(a, b, c), SumOfArrays{4}(a, b, c, d))
            # Adapting must be inferable to run inside kernels, e.g. for `@Const` arguments
            adapted = @inferred Adapt.adapt(Array, s)
            @test adapted[2] == s[2]
        end
    end

    @testset "TabulatedFunction" begin
        GC.gc()

        #####
        ##### 1D TabulatedFunction
        #####

        @testset "1D TabulatedFunction" begin
            # Test basic construction and evaluation
            f = TabulatedFunction(sin; range=(0, 2π), points=1000)
            @test f isa TabulatedFunction{1}
            @test abs(f(π/4) - sin(π/4)) < 0.001
            @test abs(f(π/2) - sin(π/2)) < 0.001
            @test abs(f(π) - sin(π)) < 0.001

            # Test with anonymous function
            g = TabulatedFunction(x -> x^2; range=(-5, 5), points=500)
            @test g isa TabulatedFunction{1}
            @test abs(g(2.0) - 4.0) < 0.01
            @test abs(g(-3.0) - 9.0) < 0.01

            # Test clamping at boundaries
            h = TabulatedFunction(identity; range=(0, 1), points=100)
            @test h(-0.5) ≈ 0.0  # Clamped to x_min
            @test h(1.5) ≈ 1.0   # Clamped to x_max

            # Test with Float32
            f32 = TabulatedFunction(cos, CPU(), Float32; range=(0, π), points=100)
            @test eltype(f32.table) == Float32
            @test abs(f32(π/2) - cos(Float32(π/2))) < 0.01

            # Test expensive function (what it's designed for)
            expensive_func(x) = log(1 + exp(x)) + sqrt(abs(x))
            t = TabulatedFunction(expensive_func; range=(-10, 10), points=10000)
            @test abs(t(0.0) - expensive_func(0.0)) < 0.1  # sqrt has a singularity at 0
            @test abs(t(5.0) - expensive_func(5.0)) < 0.01

            # Test summary/show
            @test contains(summary(f), "TabulatedFunction{1}")
            @test contains(summary(f), "1000 points")

            # Test exact values at grid points
            f_lin = TabulatedFunction(identity; range=(0, 10), points=11)
            for i in 0:10
                @test f_lin(Float64(i)) ≈ Float64(i)
            end

            # Test internal structure
            @test length(f.range) == 1
            @test length(f.inverse_Δ) == 1
            @test f.range[1][1] ≈ 0.0
            @test f.range[1][2] ≈ 2π
        end

        #####
        ##### 2D TabulatedFunction (bilinear interpolation)
        #####

        @testset "2D TabulatedFunction" begin
            g2d(x, y) = sin(x) * cos(y)
            f2d = TabulatedFunction(g2d; range=((0, π), (0, 2π)), points=(100, 200))
            @test f2d isa TabulatedFunction{2}
            @test size(f2d.table) == (100, 200)

            # Test accuracy
            @test abs(f2d(π/4, π/4) - g2d(π/4, π/4)) < 0.01
            @test abs(f2d(π/2, π) - g2d(π/2, π)) < 0.01

            # Test with scalar points (broadcast to both dimensions)
            f2d_scalar = TabulatedFunction(g2d; range=((0, π), (0, 2π)), points=50)
            @test size(f2d_scalar.table) == (50, 50)

            # Test clamping in 2D
            h2d(x, y) = x + y
            t2d = TabulatedFunction(h2d; range=((0, 1), (0, 1)), points=100)
            @test t2d(-0.5, 0.5) ≈ 0.5  # x clamped to 0
            @test t2d(0.5, 1.5) ≈ 1.5   # y clamped to 1
            @test t2d(1.5, 1.5) ≈ 2.0   # both clamped

            # Test summary for 2D
            @test contains(summary(f2d), "TabulatedFunction{2}")
            @test contains(summary(f2d), "100×200")

            # Test exact values at grid points (linear function should be exact)
            f2d_lin = TabulatedFunction((x, y) -> x + y; range=((0, 1), (0, 1)), points=(11, 11))
            for i in 0:10, j in 0:10
                x, y = i/10, j/10
                @test f2d_lin(x, y) ≈ x + y atol=1e-10
            end

            # Test Float32 for 2D
            f2d_32 = TabulatedFunction(g2d, CPU(), Float32; range=((0, π), (0, 2π)), points=(50, 50))
            @test eltype(f2d_32.table) == Float32

            # Test internal structure
            @test length(f2d.range) == 2
            @test length(f2d.inverse_Δ) == 2
            @test f2d.range[1][1] ≈ 0.0
            @test f2d.range[1][2] ≈ π
            @test f2d.range[2][1] ≈ 0.0
            @test f2d.range[2][2] ≈ 2π

            # Test asymmetric points
            f2d_asym = TabulatedFunction(g2d; range=((0, 1), (0, 2)), points=(10, 50))
            @test size(f2d_asym.table) == (10, 50)
        end

        #####
        ##### 3D TabulatedFunction (trilinear interpolation)
        #####

        @testset "3D TabulatedFunction" begin
            g3d(x, y, z) = x^2 + y^2 + z^2
            f3d = TabulatedFunction(g3d; range=((-1, 1), (-1, 1), (-1, 1)), points=(20, 20, 20))
            @test f3d isa TabulatedFunction{3}
            @test size(f3d.table) == (20, 20, 20)

            # Test accuracy
            @test abs(f3d(0.0, 0.0, 0.0) - g3d(0.0, 0.0, 0.0)) < 0.01
            @test abs(f3d(0.5, 0.5, 0.5) - g3d(0.5, 0.5, 0.5)) < 0.05

            # Test with scalar points (broadcast to all dimensions)
            f3d_scalar = TabulatedFunction(g3d; range=((-1, 1), (-1, 1), (-1, 1)), points=15)
            @test size(f3d_scalar.table) == (15, 15, 15)

            # Test clamping in 3D
            h3d(x, y, z) = x * y * z
            t3d = TabulatedFunction(h3d; range=((0, 1), (0, 1), (0, 1)), points=50)
            @test t3d(0.5, 0.5, 0.5) ≈ 0.125 atol=0.01

            # Test clamping at all boundaries
            @test t3d(-1, 0.5, 0.5) ≈ 0.0 atol=0.01  # x clamped to 0
            @test t3d(0.5, -1, 0.5) ≈ 0.0 atol=0.01  # y clamped to 0
            @test t3d(0.5, 0.5, -1) ≈ 0.0 atol=0.01  # z clamped to 0
            @test t3d(2, 0.5, 0.5) ≈ 0.25 atol=0.01  # x clamped to 1
            @test t3d(0.5, 2, 0.5) ≈ 0.25 atol=0.01  # y clamped to 1
            @test t3d(0.5, 0.5, 2) ≈ 0.25 atol=0.01  # z clamped to 1

            # Test summary for 3D
            @test contains(summary(f3d), "TabulatedFunction{3}")
            @test contains(summary(f3d), "20×20×20")

            # Test exact values at grid points (linear function should be exact)
            f3d_lin = TabulatedFunction((x, y, z) -> x + y + z; range=((0, 1), (0, 1), (0, 1)), points=(11, 11, 11))
            for i in 0:10, j in 0:10, k in 0:10
                x, y, z = i/10, j/10, k/10
                @test f3d_lin(x, y, z) ≈ x + y + z atol=1e-10
            end

            # Test Float32 for 3D
            f3d_32 = TabulatedFunction(g3d, CPU(), Float32; range=((-1, 1), (-1, 1), (-1, 1)), points=10)
            @test eltype(f3d_32.table) == Float32

            # Test internal structure
            @test length(f3d.range) == 3
            @test length(f3d.inverse_Δ) == 3

            # Test asymmetric points
            f3d_asym = TabulatedFunction(g3d; range=((-1, 1), (-1, 1), (-1, 1)), points=(10, 20, 30))
            @test size(f3d_asym.table) == (10, 20, 30)
        end

        #####
        ##### 4D TabulatedFunction (quadrilinear interpolation)
        #####

        @testset "4D TabulatedFunction" begin
            g4d(x, y, z, w) = x^2 + y^2 + z^2 + w^2
            f4d = TabulatedFunction(g4d; range=((-1, 1), (-1, 1), (-1, 1), (-1, 1)), points=(10, 10, 10, 10))
            @test f4d isa TabulatedFunction{4}
            @test size(f4d.table) == (10, 10, 10, 10)

            # Test accuracy
            @test abs(f4d(0.0, 0.0, 0.0, 0.0) - g4d(0.0, 0.0, 0.0, 0.0)) < 0.1
            @test abs(f4d(0.5, 0.5, 0.5, 0.5) - g4d(0.5, 0.5, 0.5, 0.5)) < 0.1

            # Test with scalar points (broadcast to all dimensions)
            f4d_scalar = TabulatedFunction(g4d; range=((-1, 1), (-1, 1), (-1, 1), (-1, 1)), points=8)
            @test size(f4d_scalar.table) == (8, 8, 8, 8)

            # Test clamping in 4D
            h4d(x, y, z, w) = x * y * z * w
            t4d = TabulatedFunction(h4d; range=((0, 1), (0, 1), (0, 1), (0, 1)), points=20)
            @test t4d(0.5, 0.5, 0.5, 0.5) ≈ 0.0625 atol=0.01

            # Test clamping at all boundaries
            @test t4d(-1, 0.5, 0.5, 0.5) ≈ 0.0 atol=0.01  # x clamped to 0
            @test t4d(0.5, -1, 0.5, 0.5) ≈ 0.0 atol=0.01  # y clamped to 0
            @test t4d(0.5, 0.5, -1, 0.5) ≈ 0.0 atol=0.01  # z clamped to 0
            @test t4d(0.5, 0.5, 0.5, -1) ≈ 0.0 atol=0.01  # w clamped to 0
            @test t4d(2, 0.5, 0.5, 0.5) ≈ 0.125 atol=0.01 # x clamped to 1
            @test t4d(0.5, 2, 0.5, 0.5) ≈ 0.125 atol=0.01 # y clamped to 1
            @test t4d(0.5, 0.5, 2, 0.5) ≈ 0.125 atol=0.01 # z clamped to 1
            @test t4d(0.5, 0.5, 0.5, 2) ≈ 0.125 atol=0.01 # w clamped to 1

            # Test summary for 4D
            @test contains(summary(f4d), "TabulatedFunction{4}")
            @test contains(summary(f4d), "10×10×10×10")

            # Test exact values at grid points (linear function should be exact)
            f4d_lin = TabulatedFunction((x, y, z, w) -> x + y + z + w;
                                        range=((0, 1), (0, 1), (0, 1), (0, 1)), points=(4, 4, 4, 4))
            for i in 0:3, j in 0:3, k in 0:3, l in 0:3
                x, y, z, w = i/3, j/3, k/3, l/3
                @test f4d_lin(x, y, z, w) ≈ x + y + z + w atol=1e-10
            end

            # Test Float32 for 4D
            f4d_32 = TabulatedFunction(g4d, CPU(), Float32;
                                       range=((-1, 1), (-1, 1), (-1, 1), (-1, 1)), points=5)
            @test eltype(f4d_32.table) == Float32

            # Test internal structure
            @test length(f4d.range) == 4
            @test length(f4d.inverse_Δ) == 4

            # Test asymmetric points
            f4d_asym = TabulatedFunction(g4d; range=((-1, 1), (-1, 1), (-1, 1), (-1, 1)), points=(5, 10, 15, 20))
            @test size(f4d_asym.table) == (5, 10, 15, 20)
        end

        #####
        ##### 5D TabulatedFunction (quintilinear interpolation)
        #####

        # NOTE: The 5D TabulatedFunction tests are temporarily disabled. The fully
        # unrolled 32-term 5D interpolation / `build_table` kernel blows up LLVM during
        # compilation and OOMs CI (segfault / lost agent). Tests cover up to 4D until
        # higher-dimensional interpolation is reworked to avoid the compile blowup.
        # See https://github.com/CliMA/Oceananigans.jl/pull/5705
        #=
        @testset "5D TabulatedFunction" begin
            g5d(a, b, c, d, e) = a^2 + b^2 + c^2 + d^2 + e^2
            f5d = TabulatedFunction(g5d; range=((-1, 1), (-1, 1), (-1, 1), (-1, 1), (-1, 1)),
                                    points=(6, 6, 6, 6, 6))
            @test f5d isa TabulatedFunction{5}
            @test size(f5d.table) == (6, 6, 6, 6, 6)

            # Test accuracy
            @test abs(f5d(0.0, 0.0, 0.0, 0.0, 0.0) - g5d(0.0, 0.0, 0.0, 0.0, 0.0)) < 0.2
            @test abs(f5d(0.5, 0.5, 0.5, 0.5, 0.5) - g5d(0.5, 0.5, 0.5, 0.5, 0.5)) < 0.2

            # Test with scalar points (broadcast to all dimensions)
            f5d_scalar = TabulatedFunction(g5d; range=((-1,1), (-1,1), (-1,1), (-1,1), (-1,1)), points=4)
            @test size(f5d_scalar.table) == (4, 4, 4, 4, 4)

            # Test clamping in 5D
            h5d(a, b, c, d, e) = a * b * c * d * e
            t5d = TabulatedFunction(h5d; range=((0,1), (0,1), (0,1), (0,1), (0,1)), points=10)
            @test t5d(0.5, 0.5, 0.5, 0.5, 0.5) ≈ 0.03125 atol=0.01

            # Test clamping at boundaries
            @test t5d(-1, 0.5, 0.5, 0.5, 0.5) ≈ 0.0 atol=0.01   # dim 1 clamped to 0
            @test t5d(0.5, 0.5, 0.5, 0.5, -1) ≈ 0.0 atol=0.01   # dim 5 clamped to 0
            @test t5d(2, 0.5, 0.5, 0.5, 0.5) ≈ 0.0625 atol=0.01 # dim 1 clamped to 1

            # Test summary for 5D
            @test contains(summary(f5d), "TabulatedFunction{5}")
            @test contains(summary(f5d), "6×6×6×6×6")

            # Test exact values at grid points (linear function should be exact)
            f5d_lin = TabulatedFunction((a, b, c, d, e) -> a + b + c + d + e;
                                        range=((0,1), (0,1), (0,1), (0,1), (0,1)),
                                        points=(3, 3, 3, 3, 3))
            for i in 0:2, j in 0:2, k in 0:2, l in 0:2, m in 0:2
                a, b, c, d, e = i/2, j/2, k/2, l/2, m/2
                @test f5d_lin(a, b, c, d, e) ≈ a + b + c + d + e atol=1e-10
            end

            # Test Float32 for 5D
            f5d_32 = TabulatedFunction(g5d, CPU(), Float32;
                                       range=((-1,1), (-1,1), (-1,1), (-1,1), (-1,1)), points=4)
            @test eltype(f5d_32.table) == Float32

            # Test internal structure
            @test length(f5d.range) == 5
            @test length(f5d.inverse_Δ) == 5

            # Test asymmetric points
            f5d_asym = TabulatedFunction(g5d; range=((-1,1), (-1,1), (-1,1), (-1,1), (-1,1)),
                                          points=(3, 4, 5, 6, 7))
            @test size(f5d_asym.table) == (3, 4, 5, 6, 7)
        end
        =#

        #####
        ##### Architecture and Adapt tests
        #####

        @testset "Architecture and Adapt" begin
            using Oceananigans.Architectures: on_architecture
            using Adapt

            # Test on_architecture for 1D
            f1 = TabulatedFunction(sin; range=(0, 2π), points=100)
            f1_cpu = on_architecture(CPU(), f1)
            @test f1_cpu.table isa Vector
            @test f1_cpu(π/2) ≈ f1(π/2)

            # Test on_architecture for 2D
            f2 = TabulatedFunction((x, y) -> x * y; range=((0, 1), (0, 1)), points=50)
            f2_cpu = on_architecture(CPU(), f2)
            @test f2_cpu.table isa Matrix
            @test f2_cpu(0.5, 0.5) ≈ f2(0.5, 0.5)

            # Test on_architecture for 3D
            f3 = TabulatedFunction((x, y, z) -> x + y + z; range=((0, 1), (0, 1), (0, 1)), points=20)
            f3_cpu = on_architecture(CPU(), f3)
            @test f3_cpu.table isa Array{Float64, 3}
            @test f3_cpu(0.5, 0.5, 0.5) ≈ f3(0.5, 0.5, 0.5)

            # Test on_architecture for 4D
            f4 = TabulatedFunction((x, y, z, w) -> x + y + z + w;
                                    range=((0, 1), (0, 1), (0, 1), (0, 1)), points=10)
            f4_cpu = on_architecture(CPU(), f4)
            @test f4_cpu.table isa Array{Float64, 4}
            @test f4_cpu(0.5, 0.5, 0.5, 0.5) ≈ f4(0.5, 0.5, 0.5, 0.5)

            # A reshaped host array moves its parent and is reshaped again
            reshaped = reshape(view(collect(1.0:8.0), 1:6), 2, 3)
            @test reshaped isa Base.ReshapedArray
            @test on_architecture(CPU(), reshaped) == reshaped

            # Test Adapt.adapt_structure (used for GPU kernels)
            # When adapted, func should be replaced with nothing
            f1_adapted = Adapt.adapt_structure(nothing, f1)
            @test f1_adapted.func === nothing
            @test f1_adapted.range == f1.range
            @test f1_adapted.inverse_Δ == f1.inverse_Δ

            f2_adapted = Adapt.adapt_structure(nothing, f2)
            @test f2_adapted.func === nothing
            @test f2_adapted isa TabulatedFunction{2}

            f3_adapted = Adapt.adapt_structure(nothing, f3)
            @test f3_adapted.func === nothing
            @test f3_adapted isa TabulatedFunction{3}

            f4_adapted = Adapt.adapt_structure(nothing, f4)
            @test f4_adapted.func === nothing
            @test f4_adapted isa TabulatedFunction{4}

            # Test on_architecture for 5D (temporarily disabled — see 5D compile-time note above)
            #=
            f5 = TabulatedFunction((a, b, c, d, e) -> a + b + c + d + e;
                                    range=((0,1), (0,1), (0,1), (0,1), (0,1)), points=4)
            f5_cpu = on_architecture(CPU(), f5)
            @test f5_cpu.table isa Array{Float64, 5}
            @test f5_cpu(0.5, 0.5, 0.5, 0.5, 0.5) ≈ f5(0.5, 0.5, 0.5, 0.5, 0.5)

            f5_adapted = Adapt.adapt_structure(nothing, f5)
            @test f5_adapted.func === nothing
            @test f5_adapted isa TabulatedFunction{5}
            =#
        end

        #####
        ##### Edge cases and special values
        #####

        @testset "Edge cases" begin
            # Test with very small range
            f_small = TabulatedFunction(sin; range=(0, 1e-10), points=100)
            @test f_small(0.5e-10) isa Float64

            # Test evaluation at exact min/max
            f = TabulatedFunction(identity; range=(0, 1), points=101)
            @test f(0.0) ≈ 0.0
            @test f(1.0) ≈ 1.0

            # Test with negative range
            f_neg = TabulatedFunction(identity; range=(-10, -5), points=100)
            @test f_neg(-7.5) ≈ -7.5 atol=0.1

            # Test with 2 points (minimum for interpolation)
            f_min = TabulatedFunction(identity; range=(0, 1), points=2)
            @test f_min(0.0) ≈ 0.0
            @test f_min(1.0) ≈ 1.0
            @test f_min(0.5) ≈ 0.5

            # Test that show works with nothing func (after adapt)
            f_adapted = Adapt.adapt_structure(nothing, TabulatedFunction(sin; range=(0, 1)))
            @test contains(summary(f_adapted), "TabulatedFunction{1}")
            io = IOBuffer()
            show(io, f_adapted)
            @test length(String(take!(io))) > 0
        end

        #####
        ##### Type alias tests
        #####

        @testset "Type aliases" begin
            using Oceananigans.Utils: TabulatedFunction1D, TabulatedFunction2D, TabulatedFunction3D, TabulatedFunction4D, TabulatedFunction5D

            f1 = TabulatedFunction(sin; range=(0, 1))
            @test f1 isa TabulatedFunction1D

            f2 = TabulatedFunction((x, y) -> x + y; range=((0, 1), (0, 1)))
            @test f2 isa TabulatedFunction2D

            f3 = TabulatedFunction((x, y, z) -> x + y + z; range=((0, 1), (0, 1), (0, 1)))
            @test f3 isa TabulatedFunction3D

            f4 = TabulatedFunction((x, y, z, w) -> x + y + z + w; range=((0, 1), (0, 1), (0, 1), (0, 1)))
            @test f4 isa TabulatedFunction4D

            # 5D temporarily disabled — see 5D compile-time note above
            #=
            f5 = TabulatedFunction((a, b, c, d, e) -> a + b + c + d + e; range=((0,1), (0,1), (0,1), (0,1), (0,1)))
            @test f5 isa TabulatedFunction5D
            =#
        end
    end

    @testset "Launch autotuner" begin
        saved_mode = autotune_mode()
        saved_2d = copy(autotuner_config.candidates_2d)
        saved_1d = copy(autotuner_config.candidates_1d)
        saved_maxregs = copy(autotuner_config.maxregs_candidates)
        saved_min_blocks = copy(autotuner_config.min_blocks_candidates)
        saved_threshold = autotuner_config.maxregs_register_threshold
        saved_warmup = autotuner_config.warmup_launches
        saved_timed = autotuner_config.timed_launches

        try
            @test autotune_mode() === :off
            @test set_autotune_mode!(:replay) === :replay
            @test set_autotune_mode!(:tune) === :tune
            @test set_autotune_mode!(:off) === :off
            @test_throws ArgumentError set_autotune_mode!(:invalid)

            @testset "Portable TOML cache and environment loading" begin
                mktempdir() do temporary_directory
                    input_cache_path = joinpath(temporary_directory, "input.toml")
                    roundtrip_cache_path = joinpath(temporary_directory, "roundtrip.toml")
                    write(input_cache_path, """
                    # Leading file comment
                    version = 1 # inline header comment
                    generator = "unit-test"

                    [[entries]] # first entry
                    gpu_name = "Tesla T4" # quoted string with inline comment
                    compute_capability = '7.5' # literal string
                    kernel_key = "TestMod._kernel_3d!::Float32[ai=1,fm=0,sig=0123456789abcdef]"
                    worksize = [128, 128, 64] # 3D worksize
                    workgroup_x = 32
                    workgroup_y = 4
                    maxregs = 80
                    min_blocks = 0

                    [[entries]]
                    gpu_name = "NVIDIA H100 \\"SXM\\""
                    compute_capability = "9.0"
                    kernel_key = 'TestMod._kernel_4d!::Float64[ai=1,fm=1,sig=fedcba9876543210]'
                    worksize = [4, 4, 4, 5]
                    workgroup_x = 16
                    workgroup_y = 16
                    maxregs = 0
                    min_blocks = 2
                    """)

                    key_t4 = ("Tesla T4", "7.5", "TestMod._kernel_3d!::Float32[ai=1,fm=0,sig=0123456789abcdef]", [128, 128, 64])
                    key_h100 = ("NVIDIA H100 \"SXM\"", "9.0", "TestMod._kernel_4d!::Float64[ai=1,fm=1,sig=fedcba9876543210]", [4, 4, 4, 5])

                    clear_autotune_cache!()
                    @test load_autotune_cache!(input_cache_path) == 2
                    loaded_snapshot = autotune_cache()
                    @test loaded_snapshot[key_t4] == TunedLaunchConfig(32, 4, 80, 0)
                    @test loaded_snapshot[key_h100] == TunedLaunchConfig(16, 16, 0, 2)

                    # Mutating the returned copy must not mutate internal cache state
                    delete!(loaded_snapshot, key_t4)
                    @test haskey(autotune_cache(), key_t4)

                    save_autotune_cache(roundtrip_cache_path)
                    clear_autotune_cache!()
                    @test isempty(autotune_cache())
                    @test load_autotune_cache!(roundtrip_cache_path) == 2
                    @test autotune_cache()[key_t4] == TunedLaunchConfig(32, 4, 80, 0)
                    @test autotune_cache()[key_h100] == TunedLaunchConfig(16, 16, 0, 2)

                    # ENV["OCEANANIGANS_AUTOTUNE_CACHE"] auto-loading
                    clear_autotune_cache!()
                    set_autotune_mode!(:off)
                    withenv("OCEANANIGANS_AUTOTUNE_CACHE" => roundtrip_cache_path) do
                        Oceananigans.Utils.__init__()
                    end
                    @test autotune_mode() === :replay
                    @test length(autotune_cache()) == 2

                    clear_autotune_cache!()
                    set_autotune_mode!(:off)
                    missing_env_path = joinpath(temporary_directory, "nonexistent.toml")
                    withenv("OCEANANIGANS_AUTOTUNE_CACHE" => missing_env_path) do
                        @test_logs (:warn, r"OCEANANIGANS_AUTOTUNE_CACHE") Oceananigans.Utils.__init__()
                    end
                    @test autotune_mode() === :off
                    @test isempty(autotune_cache())

                    # Validation of malformed TOML cache files
                    invalid_files = [
                        ("bad_version.toml", "version = 99\n"),
                        ("missing_key.toml", "version = 1\n[[entries]]\ngpu_name = \"Tesla T4\"\n"),
                        ("empty_entry.toml", "version = 1\n[[entries]]\n"),
                        ("no_equals.toml", "version = 1\nnot_a_key_value_line\n"),
                        ("empty_worksize.toml", "version = 1\n[[entries]]\ngpu_name = \"T4\"\ncompute_capability = \"7.5\"\nkernel_key = \"k\"\nworksize = []\nworkgroup_x = 16\nworkgroup_y = 16\n"),
                        ("zero_worksize.toml", "version = 1\n[[entries]]\ngpu_name = \"T4\"\ncompute_capability = \"7.5\"\nkernel_key = \"k\"\nworksize = [16, 0]\nworkgroup_x = 16\nworkgroup_y = 16\n"),
                        ("zero_workgroup.toml", "version = 1\n[[entries]]\ngpu_name = \"T4\"\ncompute_capability = \"7.5\"\nkernel_key = \"k\"\nworksize = [16, 16]\nworkgroup_x = 0\nworkgroup_y = 16\n"),
                        ("negative_maxregs.toml", "version = 1\n[[entries]]\ngpu_name = \"T4\"\ncompute_capability = \"7.5\"\nkernel_key = \"k\"\nworksize = [16, 16]\nworkgroup_x = 16\nworkgroup_y = 16\nmaxregs = -1\n"),
                        ("rank_1d_with_wy.toml", "version = 1\n[[entries]]\ngpu_name = \"T4\"\ncompute_capability = \"7.5\"\nkernel_key = \"k\"\nworksize = [128]\nworkgroup_x = 64\nworkgroup_y = 16\n"),
                        ("rank_2d_with_zero_wy.toml", "version = 1\n[[entries]]\ngpu_name = \"T4\"\ncompute_capability = \"7.5\"\nkernel_key = \"k\"\nworksize = [32, 32]\nworkgroup_x = 64\nworkgroup_y = 0\n"),
                        ("embedded_quote_junk.toml", "version = 1\n[[entries]]\ngpu_name = \"foo\" junk \"bar\"\ncompute_capability = \"7.5\"\nkernel_key = \"k\"\nworksize = [16, 16]\nworkgroup_x = 16\nworkgroup_y = 16\n"),
                        ("embedded_single_quote.toml", "version = 1\n[[entries]]\ngpu_name = 'foo' junk 'bar'\ncompute_capability = \"7.5\"\nkernel_key = \"k\"\nworksize = [16, 16]\nworkgroup_x = 16\nworkgroup_y = 16\n"),
                        ("unterminated_escape.toml", "version = 1\n[[entries]]\ngpu_name = \"foo\\\"\ncompute_capability = \"7.5\"\nkernel_key = \"k\"\nworksize = [16, 16]\nworkgroup_x = 16\nworkgroup_y = 16\n"),
                    ]
                    for (filename, contents) in invalid_files
                        invalid_path = joinpath(temporary_directory, filename)
                        write(invalid_path, contents)
                        @test_throws ArgumentError load_autotune_cache!(invalid_path)
                    end
                    clear_autotune_cache!()
                end
            end

            for arch in archs
                @testset "Architecture $(typeof(arch))" begin
                    grid = RectilinearGrid(arch, Float32; size=(32, 32, 8), extent=(1, 1, 1),
                                           topology=(Periodic, Periodic, Bounded))
                    input = CenterField(grid)
                    set!(input, (x, y, z) -> Float32(x + 2y + 3z))

                    output_off = CenterField(grid)
                    set_autotune_mode!(:off)
                    @inferred launch_autotune_3d!(arch, grid, output_off, Float32(2.5), input)
                    sync_device!(arch)
                    allocations_off = launch_autotune_3d_allocations(arch, grid, output_off, Float32(2.5), input)
                    sync_device!(arch)

                    if arch isa CPU
                        @test allocations_off == 0
                        output_cpu = CenterField(grid)
                        set_autotune_mode!(:replay)
                        launch_autotune_3d!(arch, grid, output_cpu, Float32(2.5), input)
                        @test Array(interior(output_cpu)) == Array(interior(output_off))
                        set_autotune_mode!(:tune)
                        launch_autotune_3d!(arch, grid, output_cpu, Float32(2.5), input)
                        @test Array(interior(output_cpu)) == Array(interior(output_off))
                        set_autotune_mode!(:off)
                    else
                        autotuner_config.candidates_2d = [(16, 16), (32, 4), (32, 8), (64, 4), (2048, 1), (64, 64)]
                        autotuner_config.candidates_1d = [32, 64, 128, 256, 4096]
                        autotuner_config.maxregs_candidates = Int[]
                        autotuner_config.min_blocks_candidates = Int[]
                        autotuner_config.warmup_launches = 1
                        autotuner_config.timed_launches = 3

                        kernel_parameters = KernelParameters((16, 16, 4), (4, 4, 2))
                        active_map = on_architecture(arch, [(i, j, k) for k in 1:4 for j in 1:16 for i in 1:16])

                        set_autotune_mode!(:off)
                        reference_outputs = run_autotune_variants(arch, grid, input, active_map, kernel_parameters)

                        clear_autotune_cache!()
                        set_autotune_mode!(:tune)
                        tuned_outputs = run_autotune_variants(arch, grid, input, active_map, kernel_parameters; include_miss = false)
                        @test length(autotune_cache()) >= 5
                        @test length(autotune_measurements()) == length(autotune_cache())
                        @test all(Array(interior(tuned_outputs[1])) .=== Array(interior(reference_outputs[1])))
                        @test all(Array(interior(tuned_outputs[6])) .=== Array(interior(reference_outputs[6])))

                        mktempdir() do temporary_directory
                            cache_file = joinpath(temporary_directory, "gpu_autotune.toml")
                            saved_count = length(autotune_cache())
                            save_autotune_cache(cache_file)
                            clear_autotune_cache!()
                            @test load_autotune_cache!(cache_file) == saved_count

                            set_autotune_mode!(:replay)
                            replayed_outputs = run_autotune_variants(arch, grid, input, active_map, kernel_parameters)
                            launch_autotune_3d!(arch, grid, replayed_outputs[1], Float32(2.5), input)
                            sync_device!(arch)
                            allocations_replay = launch_autotune_3d_allocations(arch, grid, replayed_outputs[1], Float32(2.5), input)
                            sync_device!(arch)
                            allocations_replay_second = launch_autotune_3d_allocations(arch, grid, replayed_outputs[1], Float32(2.5), input)
                            sync_device!(arch)
                            @test allocations_replay == allocations_replay_second
                            @test allocations_replay <= allocations_off + 256
                            for (actual, expected) in zip(replayed_outputs, reference_outputs)
                                @test all(Array(parent(actual)) .=== Array(parent(expected)))
                            end

                            # Replay inside CUDA stream capture; :tune inside capture must throw
                            if arch isa GPU{<:CUDA.CUDABackend}
                                captured_output = CenterField(grid)
                                graph = CUDA.capture() do
                                    launch_autotune_3d!(arch, grid, captured_output, Float32(2.5), input)
                                end
                                CUDA.instantiate(graph) |> CUDA.launch
                                sync_device!(arch)
                                @test all(Array(interior(captured_output)) .=== Array(interior(reference_outputs[1])))

                                set_autotune_mode!(:tune)
                                uncached_output = CenterField(grid)
                                @test_throws ArgumentError CUDA.capture() do
                                    launch!(arch, grid, :xyz, _autotune_test_miss!, uncached_output, input)
                                end
                                set_autotune_mode!(:off)
                            end
                        end

                        @testset "Specializations, 4D worksizes, mutable structs, fastmath, and register hints" begin
                            # Distinct specializations (identity vs sin, and Type args Float32 vs Float64)
                            clear_autotune_cache!()
                            set_autotune_mode!(:off)
                            ref_identity = CenterField(grid)
                            ref_sin = CenterField(grid)
                            ref_f32 = CenterField(grid)
                            ref_f64 = CenterField(grid)
                            launch!(arch, grid, :xyz, _autotune_test_apply!, ref_identity, identity, input)
                            launch!(arch, grid, :xyz, _autotune_test_apply!, ref_sin, sin, input)
                            launch!(arch, grid, :xyz, _autotune_test_typed!, ref_f32, Float32, input)
                            launch!(arch, grid, :xyz, _autotune_test_typed!, ref_f64, Float64, input)
                            sync_device!(arch)

                            set_autotune_mode!(:tune)
                            tuned_identity = CenterField(grid)
                            tuned_sin = CenterField(grid)
                            tuned_f32 = CenterField(grid)
                            tuned_f64 = CenterField(grid)
                            launch!(arch, grid, :xyz, _autotune_test_apply!, tuned_identity, identity, input)
                            launch!(arch, grid, :xyz, _autotune_test_apply!, tuned_sin, sin, input)
                            launch!(arch, grid, :xyz, _autotune_test_typed!, tuned_f32, Float32, input)
                            launch!(arch, grid, :xyz, _autotune_test_typed!, tuned_f64, Float64, input)
                            sync_device!(arch)
                            @test length(autotune_cache()) == 4

                            set_autotune_mode!(:replay)
                            replay_identity = CenterField(grid)
                            replay_sin = CenterField(grid)
                            replay_f32 = CenterField(grid)
                            replay_f64 = CenterField(grid)
                            launch!(arch, grid, :xyz, _autotune_test_apply!, replay_identity, identity, input)
                            launch!(arch, grid, :xyz, _autotune_test_apply!, replay_sin, sin, input)
                            launch!(arch, grid, :xyz, _autotune_test_typed!, replay_f32, Float32, input)
                            launch!(arch, grid, :xyz, _autotune_test_typed!, replay_f64, Float64, input)
                            sync_device!(arch)
                            @test all(Array(interior(replay_identity)) .=== Array(interior(ref_identity)))
                            @test all(Array(interior(replay_sin)) .=== Array(interior(ref_sin)))
                            @test all(Array(interior(replay_f32)) .=== Array(interior(ref_f32)))
                            @test all(Array(interior(replay_f64)) .=== Array(interior(ref_f64)))

                            # BinaryOperation, ZeroField, ConstantField, custom mutable-CuArray struct, and reshaped alias
                            clear_autotune_cache!()
                            second_input = CenterField(grid)
                            set!(second_input, (x, y, z) -> Float32(0.25) * Float32(x + y))
                            binary_op = input + second_input
                            zero_field = ZeroField(Float32)
                            constant_field = ConstantField(Float32(3))

                            set_autotune_mode!(:off)
                            ref_box_buffer = on_architecture(arch, fill(Float32(10), size(grid)))
                            ref_alias_base = on_architecture(arch, fill(Float32(5), prod(size(grid))))
                            ref_alias_view = reshape(ref_alias_base, size(grid))
                            launch!(arch, grid, :xyz, _autotune_test_box_and_fields!,
                                    AutotuneMutableBox(ref_box_buffer), binary_op, zero_field, constant_field, ref_alias_view)
                            sync_device!(arch)

                            set_autotune_mode!(:tune)
                            tuned_box_buffer = on_architecture(arch, fill(Float32(10), size(grid)))
                            tuned_alias_base = on_architecture(arch, fill(Float32(5), prod(size(grid))))
                            tuned_alias_view = reshape(tuned_alias_base, size(grid))
                            launch!(arch, grid, :xyz, _autotune_test_box_and_fields!,
                                    AutotuneMutableBox(tuned_box_buffer), binary_op, zero_field, constant_field, tuned_alias_view)
                            sync_device!(arch)
                            @test all(Array(tuned_box_buffer) .=== Array(ref_box_buffer))
                            @test all(Array(tuned_alias_base) .=== Array(ref_alias_base))

                            # Disjoint CuArray slices sharing one underlying allocation must both be snapshotted
                            clear_autotune_cache!()
                            total_cells = prod(size(grid))
                            set_autotune_mode!(:off)
                            ref_disjoint_base = on_architecture(arch, fill(Float32(3), 2 * total_cells))
                            ref_first_slice = reshape(view(ref_disjoint_base, 1:total_cells), size(grid))
                            ref_second_slice = reshape(view(ref_disjoint_base, (total_cells + 1):(2 * total_cells)), size(grid))
                            launch!(arch, grid, :xyz, _autotune_test_disjoint_slices!, ref_first_slice, ref_second_slice, input)
                            sync_device!(arch)

                            set_autotune_mode!(:tune)
                            tuned_disjoint_base = on_architecture(arch, fill(Float32(3), 2 * total_cells))
                            tuned_first_slice = reshape(view(tuned_disjoint_base, 1:total_cells), size(grid))
                            tuned_second_slice = reshape(view(tuned_disjoint_base, (total_cells + 1):(2 * total_cells)), size(grid))
                            launch!(arch, grid, :xyz, _autotune_test_disjoint_slices!, tuned_first_slice, tuned_second_slice, input)
                            sync_device!(arch)
                            @test all(Array(tuned_disjoint_base) .=== Array(ref_disjoint_base))

                            # 4D worksizes (4, 4, 4, 2) vs (4, 4, 4, 5) must not collide
                            clear_autotune_cache!()
                            set_autotune_mode!(:tune)
                            input_4d_short = on_architecture(arch, fill(Float32(1), (4, 4, 4, 2)))
                            output_4d_short = on_architecture(arch, zeros(Float32, (4, 4, 4, 2)))
                            input_4d_long = on_architecture(arch, fill(Float32(1), (4, 4, 4, 5)))
                            output_4d_long = on_architecture(arch, zeros(Float32, (4, 4, 4, 5)))
                            launch!(arch, grid, (4, 4, 4, 2), _autotune_test_4d!, output_4d_short, input_4d_short)
                            launch!(arch, grid, (4, 4, 4, 5), _autotune_test_4d!, output_4d_long, input_4d_long)
                            sync_device!(arch)
                            @test length(autotune_cache()) == 2
                            @test Set(key[4] for key in keys(autotune_cache())) == Set([[4, 4, 4, 2], [4, 4, 4, 5]])

                            # fastmath = true vs fastmath = false separation (Float32 subnormal probe)
                            if arch isa GPU{<:CUDA.CUDABackend} && hasfield(CUDA.CUDABackend, :fastmath)
                                clear_autotune_cache!()
                                arch_strict = GPU(CUDA.CUDABackend(; always_inline = true, fastmath = false))
                                arch_fast = GPU(CUDA.CUDABackend(; always_inline = true, fastmath = true))
                                subnormal_input = CenterField(grid)
                                fill!(parent(subnormal_input), Float32(1e-40))

                                set_autotune_mode!(:tune)
                                strict_output = CenterField(grid)
                                fast_output = CenterField(grid)
                                launch!(arch_strict, grid, :xyz, _autotune_test_subnormal!, strict_output, subnormal_input)
                                launch!(arch_fast, grid, :xyz, _autotune_test_subnormal!, fast_output, subnormal_input)
                                sync_device!(arch)
                                @test length(autotune_cache()) == 2

                                set_autotune_mode!(:replay)
                                replay_strict = CenterField(grid)
                                replay_fast = CenterField(grid)
                                launch!(arch_strict, grid, :xyz, _autotune_test_subnormal!, replay_strict, subnormal_input)
                                launch!(arch_fast, grid, :xyz, _autotune_test_subnormal!, replay_fast, subnormal_input)
                                sync_device!(arch)
                                @test all(>(Float32(0)), Array(interior(replay_strict)))
                                @test all(==(Float32(0)), Array(interior(replay_fast)))
                            end

                            # Stage-2 maxregs and min_blocks sweep on a high-register kernel
                            clear_autotune_cache!()
                            autotuner_config.candidates_2d = [(16, 16), (32, 8)]
                            autotuner_config.maxregs_candidates = [64, 96]
                            autotuner_config.min_blocks_candidates = [2]
                            autotuner_config.maxregs_register_threshold = 0
                            set_autotune_mode!(:off)
                            ref_high_register = CenterField(grid)
                            launch!(arch, grid, :xyz, _autotune_test_high_register!, ref_high_register, input)
                            sync_device!(arch)

                            set_autotune_mode!(:tune)
                            tuned_high_register = CenterField(grid)
                            launch!(arch, grid, :xyz, _autotune_test_high_register!, tuned_high_register, input)
                            sync_device!(arch)
                            @test length(autotune_measurements()) == 1
                            measurement = first(values(autotune_measurements()))
                            @test measurement.candidates_tested >= 3

                            set_autotune_mode!(:replay)
                            replay_high_register = CenterField(grid)
                            launch!(arch, grid, :xyz, _autotune_test_high_register!, replay_high_register, input)
                            sync_device!(arch)
                            @test all(Array(interior(replay_high_register)) .=== Array(interior(ref_high_register)))
                            set_autotune_mode!(:off)
                        end
                    end
                end
            end
        finally
            set_autotune_mode!(saved_mode)
            clear_autotune_cache!()
            autotuner_config.candidates_2d = saved_2d
            autotuner_config.candidates_1d = saved_1d
            autotuner_config.maxregs_candidates = saved_maxregs
            autotuner_config.min_blocks_candidates = saved_min_blocks
            autotuner_config.maxregs_register_threshold = saved_threshold
            autotuner_config.warmup_launches = saved_warmup
            autotuner_config.timed_launches = saved_timed
        end
    end
end
