include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using KernelAbstractions: KernelAbstractions, @kernel, @index, @localmem, @synchronize
using Oceananigans.Architectures: convert_to_device
using Oceananigans.Utils: KernelParameters, configure_kernel, TabulatedFunction, PreparedInterpolation, prepare_interpolation,
                          StaticStridesOffsetArray, foreach_name, SumOfArrays, kernel_backend, with_kernel_hints, join_backends, with_accuracy,
                          GraphCache, execute_captured!, supports_graphs, invalidate_graph_caches!,
                          without_graph_capture, sync_device!,
                          MultiRegionObject, isregional, apply_regionally!,
                          TunedLaunchConfig, autotune_mode, set_autotune_mode!,
                          load_autotune_cache!, save_autotune_cache, clear_autotune_cache!,
                          autotune_cache, autotune_measurements, autotuner_config,
                          with_l2_persistence,
                          supports_warp_compaction, warp_ballot, warp_maximum, atomic_increment!,
                          LineWords, line_word, store_line_word!, bound_code, bound_from_code, pack_bounds, line_bound, list_active_warps!, list_workgroup_size

@kernel function _evaluate_tabulated_kernel!(out, f, coords)
    i = @index(Global)
    @inbounds out[i] = f(coords[i]...)
end

@kernel function _evaluate_tabulated_4d_kernel!(out_scalar, out_packed, f_scalar, f_packed, coords)
    i = @index(Global)
    @inbounds begin
        x, y, z, w = coords[i]
        p = prepare_interpolation(f_scalar, x, y, z, w)
        out_scalar[i] = f_scalar(p)
        out_packed[i] = f_packed(p)
    end
end

@kernel function _evaluate_tabulated_5d_kernel!(out_packed, f_packed, coords)
    i = @index(Global)
    @inbounds begin
        x₁, x₂, x₃, x₄, x₅ = coords[i]
        p = prepare_interpolation(f_packed, x₁, x₂, x₃, x₄, x₅)
        out_packed[i] = f_packed(p)
    end
end

function _ptx_probe_packed_4d_kernel!(out, f2, f4, coords)
    i = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= length(out)
        @inbounds begin
            x, y, z, w = coords[i]
            p = prepare_interpolation(f4, x, y, z, w)
            a = f2(p)
            b = f4(p)
            out[i] = a[1] + a[2] + b[1] + b[2] + b[3] + b[4]
        end
    end
    return nothing
end

@kernel function _graph_axpy!(y, x, Δτ)
    i, j, k = @index(Global, NTuple)
    @inbounds y[i, j, k] += Δτ * x[i, j, k]
end

@kernel function _visit_list!(visited, groups, list, entries)
    n, group = @index(Global), @index(Group)
    @inbounds groups[group] = 1
    @inbounds n <= entries[1] && (visited[list[n]] += 1)
end

# the lengths of two lists that are visited by turns, as steps of two models
function visit_lists!(cache, arch, grid, lists, lengths; collect_garbage = false)
    for (visited, groups, list, entries) in lists, n in lengths
        foreach(a -> fill!(a, 0), (visited, groups))
        fill!(entries, n)
        collect_garbage && GC.gc(true)      # (a recorded graph has to keep all that it needs)
        execute_captured!(cache, arch, visited) do
            launch!(arch, grid, KernelParameters(size(list), (0,)), _visit_list!, visited, groups, list, entries; entries)
        end
        @test Array(visited) == [i > length(list) - n for i in 1:length(list)]
        if arch isa GPU
            # All groups of 256 start but in a recorded graph, which the first two calls with a list don't launch
            found, needed, all_groups = sum(Array(groups)), max(1, cld(n, 256)), cld(length(list), 256)
            @test found == needed || (found == all_groups && (n != last(lengths) || !Oceananigans.Utils.may_start_needed_groups_only()))
        end
    end
    return nothing
end

function run_graph_step!(cache, arch, grid, y, x, Δτ, substeps)
    execute_captured!(cache, arch, (y, x, Δτ, substeps)) do
        for _ in 1:substeps
            launch!(arch, grid, :xyz, _graph_axpy!, y, x, Δτ)
        end
    end
    return nothing
end

@kernel function _divide_twice!(c, d, a, b, accuracy_of_c, accuracy_of_d)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = with_accuracy(/, accuracy_of_c, a[i, j, k], b[i, j, k])
    @inbounds d[i, j, k] = with_accuracy(/, accuracy_of_d, a[i, j, k], b[i, j, k])
end

@kernel function _hint_div_kernel!(out, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds out[i, j, k] = a[i, j, k] / b[i, j, k]
end

@kernel function _hint_register_heavy_kernel!(out, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        x = a[i, j, k]
        y = b[i, j, k]
        v01 = sin(x + 1 * y);  v02 = cos(x + 2 * y)
        v03 = sin(x + 3 * y);  v04 = cos(x + 4 * y)
        v05 = sin(x + 5 * y);  v06 = cos(x + 6 * y)
        v07 = sin(x + 7 * y);  v08 = cos(x + 8 * y)
        v09 = sin(x + 9 * y);  v10 = cos(x + 10 * y)
        v11 = sin(x + 11 * y); v12 = cos(x + 12 * y)
        v13 = sin(x + 13 * y); v14 = cos(x + 14 * y)
        v15 = sin(x + 15 * y); v16 = cos(x + 16 * y)
        v17 = exp(v01 + v02);  v18 = exp(v03 + v04)
        v19 = exp(v05 + v06);  v20 = exp(v07 + v08)
        v21 = exp(v09 + v10);  v22 = exp(v11 + v12)
        v23 = exp(v13 + v14);  v24 = exp(v15 + v16)
        out[i, j, k] = (v01 * v17 + v02 * v18) + (v03 * v19 + v04 * v20) +
                       (v05 * v21 + v06 * v22) + (v07 * v23 + v08 * v24) +
                       (v09 * v17 + v10 * v18) + (v11 * v19 + v12 * v20) +
                       (v13 * v21 + v14 * v22) + (v15 * v23 + v16 * v24)
    end
end

@kernel function _hint_trait!(out, a, b)
    i, j, k = @index(Global, NTuple)
    @inbounds out[i, j, k] = a[i, j, k] / b[i, j, k]
end

@kernel function _hint_dynamic_1d!(out)
    i = @index(Global, Linear)
    @inbounds out[i] = Float32(i)
end

Oceananigans.Utils.kernel_backend(arch, grid, ::typeof(_hint_trait!)) = with_kernel_hints(device(arch); always_inline=false, maxregs=32)

graph_replay_allocations(cache, arch, grid, y, x, Δτ, substeps) = @allocated run_graph_step!(cache, arch, grid, y, x, Δτ, substeps)

_region_noop(args...; kwargs...) = nothing
_region_first_scaled(x; scale=1) = scale * first(x)
_set_region_scaled!(r, x; scale=1) = (r[] = scale * x; nothing)
isregional_allocations(x) = @allocated isregional(x)
apply_regionally_allocations(f::F, x) where F = @allocated apply_regionally!(f, x)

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

@kernel function _test_warp_compact_kernel!(masks, count)
    i, j = @index(Global, NTuple)
    lane = @index(Local, NTuple)[1]
    predicate = j == 1 ? isodd(lane) : (j == 2 ? (lane > 16) : false)
    mask = warp_ballot(predicate)
    if lane == 1 && mask != UInt32(0)
        slot = atomic_increment!(count)
        @inbounds masks[slot] = (UInt32(j), mask)
    end
end

@inline row_and_mask(n, mask, first_row) = (UInt32(first_row + n - 1), mask)

# The warps of a workgroup, one for each row, list themselves together. Lane `n` of row `j` has work if bit `n - 1` of `works[j]` is set
@kernel function _test_list_warps_together_kernel!(list, count, works, ::Val{rows}) where rows
    i, j = @index(Global, NTuple)
    lane, row = @index(Local, NTuple)
    masks = @localmem UInt32 (rows,)
    mask = warp_ballot(@inbounds(works[j] >>> (lane - 1)) & UInt32(1) != UInt32(0))
    lane == 1 && (@inbounds masks[row] = mask)
    @synchronize()
    if lane == 1 && row == 1
        list_active_warps!(row_and_mask, list, count, masks, 1:min(rows, length(works) - j + 1), j)
    end
end

record_name!(visited, ::Val{n}, ::Val{name}) where {n, name} = push!(visited, (n, name))

function add_name_index!(counts, weights, ::Val{n}, ::Val{name}) where {n, name}
    counts[n] += weights[name]
    return nothing
end

foreach_name_allocations(counts, weights, names) =
    @allocated foreach_name((n, name) -> add_name_index!(counts, weights, n, name), names)

# Counts the visits of every cell and records the linear index of the work item that visited it
@kernel function _record_mapped_visit!(visits, positions)
    i, j, k = @index(Global, NTuple)
    @inbounds visits[i, j, k] += 1
    @inbounds positions[i, j, k] = @index(Global, Linear)
end

@kernel function _store_one!(a)
    i, j, k = @index(Global, NTuple)
    @inbounds a[i, j, k] = 1
end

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

    # A kernel can need a shape for its result: a warp of 32 threads only has a row of 32 cells in some groups
    @testset "A launch gets the workgroup that it asks for [$(summary(arch))]" for arch in archs
        grid = RectilinearGrid(arch, size=(64, 16, 4), extent=(1, 1, 1))
        for workspec in (:xyz, KernelParameters((64, 16, 4), (0, 0, 0)), KernelParameters((64, 16, 6), (0, 0, -1))), shape in ((32, 8, 1), (64, 4, 1), (16, 16, 1))
            spec = workspec isa Symbol ? Val(workspec) : workspec
            loop, _ = configure_kernel(arch, grid, spec, _store_one!; workgroup = Val(shape))
            @test KernelAbstractions.NDIteration.get(KernelAbstractions.workgroupsize(loop)) == shape
        end
    end

    @testset "Launching over an active cells map [$(summary(arch))]" for arch in archs
        Nx, Ny, Nz = 20, 10, 4
        grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(1, 1, 1))

        # More than one workgroup of 256 work items, the last one only partially filled
        listed = [(i, j, k) for i in 1:Nx, j in 1:Ny, k in 1:Nz if isodd(i + j + k)]
        map = shuffle(Random.Xoshiro(1), [UInt8.(index) for index in listed])
        @test length(map) == 400

        visits = on_architecture(arch, zeros(Int, Nx, Ny, Nz))
        positions = on_architecture(arch, zeros(Int, Nx, Ny, Nz))
        launch!(arch, grid, on_architecture(arch, map), _record_mapped_visit!, visits, positions)

        visits = Array(visits)
        positions = Array(positions)
        is_listed = falses(Nx, Ny, Nz)
        foreach(index -> is_listed[index...] = true, listed)
        @test all(visits[is_listed] .== 1)
        @test all(visits[.!is_listed] .== 0)
        @test [positions[index...] for index in map] == 1:length(map)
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
            @test f1_cpu.table isa StaticStridesOffsetArray
            @test parent(f1_cpu.table) isa Vector
            @test f1_cpu(π/2) ≈ f1(π/2)

            # Test on_architecture for 2D
            f2 = TabulatedFunction((x, y) -> x * y; range=((0, 1), (0, 1)), points=50)
            f2_cpu = on_architecture(CPU(), f2)
            @test f2_cpu.table isa StaticStridesOffsetArray
            @test parent(f2_cpu.table) isa Matrix
            @test f2_cpu(0.5, 0.5) ≈ f2(0.5, 0.5)

            # Test on_architecture for 3D
            f3 = TabulatedFunction((x, y, z) -> x + y + z; range=((0, 1), (0, 1), (0, 1)), points=20)
            f3_cpu = on_architecture(CPU(), f3)
            @test f3_cpu.table isa StaticStridesOffsetArray
            @test parent(f3_cpu.table) isa Array{Float64, 3}
            @test f3_cpu(0.5, 0.5, 0.5) ≈ f3(0.5, 0.5, 0.5)

            # Test on_architecture for 4D
            f4 = TabulatedFunction((x, y, z, w) -> x + y + z + w;
                                    range=((0, 1), (0, 1), (0, 1), (0, 1)), points=10)
            f4_cpu = on_architecture(CPU(), f4)
            @test f4_cpu.table isa StaticStridesOffsetArray
            @test parent(f4_cpu.table) isa Array{Float64, 4}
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

        #####
        ##### PreparedInterpolation, precomputed arrays, and tuple-valued tables
        #####

        @testset "PreparedInterpolation and packed tuple-valued tables" begin
            for FT in float_types
                rtol = 2eps(FT)

                # 1D–4D callable tuple-valued & NamedTuple-valued tables match scalar tables
                f1_a = TabulatedFunction(sin, CPU(), FT; range=(0, 2π), points=64)
                f1_b = TabulatedFunction(cos, CPU(), FT; range=(0, 2π), points=64)
                f1_tup = TabulatedFunction(x -> (sin(x), cos(x)), CPU(), FT; range=(0, 2π), points=64)
                f1_nt = TabulatedFunction(x -> (s = sin(x), c = cos(x)), CPU(), FT; range=(0, 2π), points=64)

                for x in FT.((-0.5, 0.0, 0.7, π, 2π, 7.0))
                    p = prepare_interpolation(f1_a, x)
                    @test p isa PreparedInterpolation{1, Int32, FT}
                    @test f1_a(p) ≈ f1_a(x) rtol=rtol
                    @test f1_b(p) ≈ f1_b(x) rtol=rtol
                    t1, t2 = f1_tup(p)
                    @test t1 ≈ f1_a(x) rtol=rtol
                    @test t2 ≈ f1_b(x) rtol=rtol
                    nt = f1_nt(p)
                    @test nt.s ≈ f1_a(x) rtol=rtol
                    @test nt.c ≈ f1_b(x) rtol=rtol
                end

                # NaN propagates cleanly without out-of-bounds access
                @test isnan(f1_a(FT(NaN)))
                @test all(isnan, f1_tup(FT(NaN)))

                # Callable singleton axes (points = 1)
                f1_const = TabulatedFunction(sin, CPU(), FT; range=(0.5, 1.5), points=1)
                @test f1_const(FT(0.5)) ≈ sin(FT(0.5)) rtol=rtol
                @test f1_const(FT(2.0)) ≈ sin(FT(0.5)) rtol=rtol
                @test isnan(f1_const(FT(NaN)))

                f2_singleton = TabulatedFunction((x, y) -> x + 2y, CPU(), FT; range=((0.5, 1.5), (0, 4)), points=(1, 5))
                @test f2_singleton(FT(0.75), FT(2.5)) ≈ FT(5.5) rtol=rtol

                # 2D and 3D PreparedInterpolation + clamping
                f2_a = TabulatedFunction((x, y) -> 2x + 3y, CPU(), FT; range=((-1, 2), (0, 4)), points=(7, 9))
                f2_b = TabulatedFunction((x, y) -> x - y, CPU(), FT; range=((-1, 2), (0, 4)), points=(7, 9))
                for (x, y) in ((FT(-2), FT(2)), (FT(-1), FT(0)), (FT(0.35), FT(1.7)), (FT(2), FT(4)), (FT(5), FT(6)))
                    p = prepare_interpolation(f2_a, x, y)
                    @test f2_a(p) ≈ f2_a(x, y) rtol=rtol
                    @test f2_b(p) ≈ f2_b(x, y) rtol=rtol
                end
                @test isnan(f2_a(FT(NaN), FT(1)))

                f3_a = TabulatedFunction((x, y, z) -> x + 2y + 3z, CPU(), FT;
                                         range=((0, 1), (0, 2), (0, 3)), points=(5, 6, 7))
                f3_b = TabulatedFunction((x, y, z) -> 3x - y + z, CPU(), FT;
                                         range=((0, 1), (0, 2), (0, 3)), points=(5, 6, 7))
                for pt in ((FT(-1), FT(0.5), FT(1.5)), (FT(0.4), FT(1.1), FT(2.2)), (FT(2), FT(3), FT(4)))
                    p = prepare_interpolation(f3_a, pt...)
                    @test f3_a(p) ≈ f3_a(pt...) rtol=rtol
                    @test f3_b(p) ≈ f3_b(pt...) rtol=rtol
                end

                # Input validation: invalid dims, mismatched range, empty axes
                @test_throws ArgumentError TabulatedFunction(zeros(FT, 2, 2, 2, 2, 2, 2); range=ntuple(_ -> (0, 1), 6))
                @test_throws ArgumentError TabulatedFunction(zeros(FT, 3, 4); range=(0, 1))
                @test_throws ArgumentError TabulatedFunction(zeros(FT, 0, 4); range=((0, 1), (0, 1)))
                @test_throws ArgumentError TabulatedFunction(sin; range=(0, 1), points=0)

                data_1pt = FT[42]
                f_1pt = TabulatedFunction(data_1pt; range=(0, 1))
                @test f_1pt(FT(0.5)) == FT(42)
                @test isnan(f_1pt(FT(NaN)))

                data_singleton_2d = reshape(FT[1, 2, 3, 4, 5], 1, 5)
                f_singleton_2d = TabulatedFunction(data_singleton_2d; range=((0, 1), (0, 4)))
                @test f_singleton_2d(FT(0.5), FT(2.5)) ≈ FT(3.5) rtol=rtol
                @test f_singleton_2d(FT(0.5), FT(4.0)) ≈ FT(5) rtol=rtol

                f_conv = TabulatedFunction(Float64[0, 1, 2], CPU(), FT; range=(0, 2))
                @test eltype(f_conv.table) === FT
                @test f_conv(FT(0.5)) ≈ FT(0.5) rtol=rtol

                # Heterogeneous tuple elements are promoted/converted to homogeneous NTuple{M, FT}
                f_het = TabulatedFunction([(0.0, 0.0f0), (2.0, 4.0f0)], CPU(), FT; range=(0, 1))
                @test eltype(f_het.table) === NTuple{2, FT}
                @test f_het(FT(0.5))[1] ≈ FT(1) rtol=rtol
                @test f_het(FT(0.5))[2] ≈ FT(2) rtol=rtol

                f_het_default = TabulatedFunction([(0.0, 0.0f0), (2.0, 4.0f0)]; range=(0, 1))
                @test eltype(f_het_default.table) === NTuple{2, Float64}

                dims4 = (6, 4, 4, 5)
                ranges4 = ((FT(0), FT(1)), (FT(-1), FT(1)), (FT(0), FT(2)), (FT(1), FT(5)))
                grid4 = [ntuple(d -> ranges4[d][1] + (I[d] - 1) * (ranges4[d][2] - ranges4[d][1]) / (dims4[d] - 1), 4)
                         for I in CartesianIndices(dims4)]
                s1 = [FT(x[1] + 2x[2] + 3x[3] + 4x[4]) for x in grid4]
                s2 = [FT(2x[1] - x[2] + x[3] + 0.5 * x[4]) for x in grid4]
                s3 = [FT(x[1] + x[2] - 2x[3] + x[4]) for x in grid4]
                s4 = [FT(3x[1] + x[2] + x[3] - x[4]) for x in grid4]
                packed4_data = [(s1[I], s2[I], s3[I], s4[I]) for I in CartesianIndices(dims4)]
                packed2_data = [(s1[I], s2[I]) for I in CartesianIndices(dims4)]

                tf4_s1 = TabulatedFunction(s1; range=ranges4)
                tf4_s2 = TabulatedFunction(s2; range=ranges4)
                tf4_s3 = TabulatedFunction(s3; range=ranges4)
                tf4_s4 = TabulatedFunction(s4; range=ranges4)
                tf4_p4 = TabulatedFunction(packed4_data; range=ranges4)
                tf4_p2 = TabulatedFunction(packed2_data; range=ranges4)

                test_pts4 = [
                    (FT(-1), FT(0), FT(1), FT(3)),
                    (FT(0), FT(-1), FT(0), FT(1)),
                    (FT(0.37), FT(0.25), FT(1.13), FT(2.75)),
                    (FT(1), FT(1), FT(2), FT(5)),
                    (FT(2), FT(3), FT(5), FT(9)),
                ]
                for pt in test_pts4
                    p = prepare_interpolation(tf4_s1, pt...)
                    expected4 = (tf4_s1(pt...), tf4_s2(pt...), tf4_s3(pt...), tf4_s4(pt...))
                    for m in 1:4
                        @test tf4_p4(p)[m] ≈ expected4[m] rtol=rtol
                        @test tf4_p4(pt...)[m] ≈ expected4[m] rtol=rtol
                    end
                    for m in 1:2
                        @test tf4_p2(p)[m] ≈ expected4[m] rtol=rtol
                    end
                end
                @test all(isnan, tf4_p4(FT(NaN), FT(0), FT(1), FT(3)))

                # 5D precomputed packed 2-tuple table
                dims5 = (3, 4, 2, 2, 5)
                ranges5 = ntuple(d -> (FT(0), FT(d)), 5)
                coeffs5 = FT.((1, 2, 3, 4, 5))
                exact5(x) = sum(c * xi for (c, xi) in zip(coeffs5, x))
                data5_a = [FT(exact5(ntuple(d -> ranges5[d][1] + (I[d] - 1) * (ranges5[d][2] - ranges5[d][1]) / (dims5[d] - 1), 5)))
                           for I in CartesianIndices(dims5)]
                data5_2 = [(data5_a[I], FT(2) * data5_a[I]) for I in CartesianIndices(dims5)]
                tf5_2 = TabulatedFunction(data5_2; range=ranges5)

                test_pts5 = [
                    (FT(0), FT(2), FT(1.5), FT(4 / 3), FT(2.5)),
                    (FT(0.4), FT(1.1), FT(0.75), FT(2.9), FT(4.2)),
                    (FT(10), FT(-5), FT(0.75), FT(2.9), FT(4.2)),
                ]
                for pt in test_pts5
                    clamped = ntuple(d -> clamp(pt[d], ranges5[d][1], ranges5[d][2]), 5)
                    p = prepare_interpolation(tf5_2, pt...)
                    v1, v2 = tf5_2(p)
                    @test v1 ≈ exact5(clamped)
                    @test v2 ≈ 2 * exact5(clamped)
                end

                # Kernel execution on active architecture(s) (1D–5D, NaN safety, vectorized CUDA loads)
                for arch in archs
                    dev = device(arch)
                    k_eval! = _evaluate_tabulated_kernel!(dev, 16)

                    # 1D, 2D, 3D + NaN on device
                    pts1 = [(FT(0.7),), (FT(NaN),)]
                    out1 = on_architecture(arch, zeros(FT, 2))
                    k_eval!(out1, on_architecture(arch, f1_a), on_architecture(arch, pts1); ndrange=2)
                    out1_host = Array(out1)
                    @test out1_host[1] ≈ f1_a(FT(0.7)) rtol=rtol
                    @test isnan(out1_host[2])

                    pts2 = [(FT(0.35), FT(1.7)), (FT(NaN), FT(1))]
                    out2 = on_architecture(arch, zeros(FT, 2))
                    k_eval!(out2, on_architecture(arch, f2_a), on_architecture(arch, pts2); ndrange=2)
                    out2_host = Array(out2)
                    @test out2_host[1] ≈ f2_a(FT(0.35), FT(1.7)) rtol=rtol
                    @test isnan(out2_host[2])

                    pts3 = [(FT(0.4), FT(1.1), FT(2.2)), (FT(0.4), FT(NaN), FT(2.2))]
                    out3 = on_architecture(arch, zeros(FT, 2))
                    k_eval!(out3, on_architecture(arch, f3_a), on_architecture(arch, pts3); ndrange=2)
                    out3_host = Array(out3)
                    @test out3_host[1] ≈ f3_a(FT(0.4), FT(1.1), FT(2.2)) rtol=rtol
                    @test isnan(out3_host[2])

                    tf4_s1_dev = on_architecture(arch, tf4_s1)
                    tf4_p4_dev = on_architecture(arch, tf4_p4)
                    tf4_p2_dev = on_architecture(arch, tf4_p2)
                    tf5_2_dev  = on_architecture(arch, tf5_2)

                    coords4_dev = on_architecture(arch, test_pts4)
                    out_s = on_architecture(arch, zeros(FT, length(test_pts4)))
                    out_p4 = on_architecture(arch, fill(ntuple(_ -> zero(FT), 4), length(test_pts4)))
                    out_p2 = on_architecture(arch, fill((zero(FT), zero(FT)), length(test_pts4)))

                    k4! = _evaluate_tabulated_4d_kernel!(dev, 16)
                    k4!(out_s, out_p4, tf4_s1_dev, tf4_p4_dev, coords4_dev; ndrange=length(test_pts4))
                    k4!(out_s, out_p2, tf4_s1_dev, tf4_p2_dev, coords4_dev; ndrange=length(test_pts4))

                    out_s_host = Array(out_s)
                    out_p4_host = Array(out_p4)
                    out_p2_host = Array(out_p2)
                    for (idx, pt) in enumerate(test_pts4)
                        @test out_s_host[idx] ≈ tf4_s1(pt...) rtol=rtol
                        @test out_p4_host[idx][1] ≈ tf4_s1(pt...) rtol=rtol
                        @test out_p4_host[idx][2] ≈ tf4_s2(pt...) rtol=rtol
                        @test out_p4_host[idx][3] ≈ tf4_s3(pt...) rtol=rtol
                        @test out_p4_host[idx][4] ≈ tf4_s4(pt...) rtol=rtol
                        @test out_p2_host[idx][1] ≈ tf4_s1(pt...) rtol=rtol
                        @test out_p2_host[idx][2] ≈ tf4_s2(pt...) rtol=rtol
                    end

                    coords5_dev = on_architecture(arch, test_pts5)
                    out_5 = on_architecture(arch, fill((zero(FT), zero(FT)), length(test_pts5)))
                    k5! = _evaluate_tabulated_5d_kernel!(dev, 16)
                    k5!(out_5, tf5_2_dev, coords5_dev; ndrange=length(test_pts5))
                    out_5_host = Array(out_5)
                    for (idx, pt) in enumerate(test_pts5)
                        v1, v2 = tf5_2(pt...)
                        @test out_5_host[idx][1] ≈ v1 rtol=rtol
                        @test out_5_host[idx][2] ≈ v2 rtol=rtol
                    end

                    # Verify CUDA emits read-only cached vector loads for packed Float32 tuples
                    if arch isa GPU && FT === Float32 && CUDA.functional()
                        probe_out = CUDA.zeros(Float32, length(test_pts4))
                        probe_args = (probe_out, tf4_p2_dev, tf4_p4_dev, coords4_dev)
                        ptx = sprint(io -> CUDA.code_ptx(io, _ptx_probe_packed_4d_kernel!,
                                                         Tuple{map(typeof ∘ CUDA.cudaconvert, probe_args)...};
                                                         kernel=true))
                        @test count("ld.global.nc.b64", ptx) == 16
                        @test count("ld.global.nc.v4.b32", ptx) == 16
                    end
                end
            end
        end
    end

    @testset "Per-kernel compile hints" begin
        for arch in archs
            grid = RectilinearGrid(arch, Float32; size = (4, 4, 4), extent = (1, 1, 1))
            a = CenterField(grid)
            b = CenterField(grid)
            out_default = CenterField(grid)
            out_hinted = CenterField(grid)
            set!(a, (x, y, z) -> Float32(0.1) + Float32(0.2) * x)
            set!(b, (x, y, z) -> Float32(1.5) + Float32(0.3) * y)

            dev = device(arch)
            @test with_kernel_hints(dev) === dev
            @test kernel_backend(arch, grid, _hint_div_kernel!) === dev

            for bad_maxregs in (0, -1, false, true)
                @test_throws ArgumentError with_kernel_hints(dev; maxregs = bad_maxregs)
            end

            launch!(arch, grid, :xyz, _hint_div_kernel!, out_default, a, b)
            launch!(arch, grid, :xyz, _hint_div_kernel!, out_hinted, a, b; always_inline = false, maxregs = 32)
            @test Array(interior(out_hinted)) == Array(interior(out_default))

            launch!(arch, grid, :xyz, _hint_trait!, out_hinted, a, b)
            @test Array(interior(out_hinted)) == Array(interior(out_default))

            launch!(arch, grid, :xyz, _hint_register_heavy_kernel!, out_default, a, b)
            launch!(arch, grid, :xyz, _hint_register_heavy_kernel!, out_hinted, a, b; always_inline = false, maxregs = 32)
            @test Array(interior(out_hinted)) == Array(interior(out_default))

            # KernelParameters launch with hints
            fill!(out_default, 0)
            fill!(out_hinted, 0)
            launch!(arch, grid, KernelParameters(1:4, 1:4, 1:4), _hint_div_kernel!, out_default, a, b)
            launch!(arch, grid, KernelParameters(1:4, 1:4, 1:4), _hint_div_kernel!, out_hinted, a, b;
                    always_inline = false, maxregs = 32)
            @test Array(interior(out_hinted)) == Array(interior(out_default))

            # ImmersedBoundaryGrid active_cells_map launch with hints
            ibg = ImmersedBoundaryGrid(grid, GridFittedBottom((x, y) -> Float32(0.25)); active_cells_map = true)
            a_ibg = CenterField(ibg); b_ibg = CenterField(ibg)
            out_ibg_default = CenterField(ibg); out_ibg_hinted = CenterField(ibg)
            set!(a_ibg, (x, y, z) -> Float32(0.1) + Float32(0.2) * x)
            set!(b_ibg, (x, y, z) -> Float32(1.5) + Float32(0.3) * y)
            launch!(arch, ibg, :xyz, _hint_div_kernel!, out_ibg_default, a_ibg, b_ibg)
            launch!(arch, ibg, :xyz, _hint_div_kernel!, out_ibg_hinted, a_ibg, b_ibg; always_inline = false, maxregs = 32)
            @test Array(interior(out_ibg_hinted)) == Array(interior(out_ibg_default))

            # One kernel of two that divide in different ways has the bits of both
            backends = (dev, with_kernel_hints(dev; prec_div = 0))
            backend, accuracies = join_backends(backends...)
            alone, joined = (CenterField(grid), CenterField(grid)), (CenterField(grid), CenterField(grid))
            foreach((backend, c) -> _hint_div_kernel!(backend)(c, a, b; ndrange = (4, 4, 4)), backends, alone)
            _divide_twice!(backend)(joined..., a, b, accuracies...; ndrange = (4, 4, 4))
            @test map(Array ∘ interior, joined) == map(Array ∘ interior, alone)

            if arch isa GPU && device(arch) isa CUDA.CUDABackend && CUDA.functional()
                # Options of the compiler that aren't hints of their own
                options_dev = with_kernel_hints(with_kernel_hints(dev; prec_div = 1, lsr = false); prec_div = 0)
                @test options_dev.options == (; prec_div = 0, lsr = false)
                ptx_options = sprint(io -> CUDA.@device_code_ptx io=io _hint_div_kernel!(options_dev)(out_hinted, a, b; ndrange = (4, 4, 4)))
                @test occursin("div.approx.f32", ptx_options) || occursin("rcp.approx.f32", ptx_options)

                limiter! = Oceananigans.Advection._compute_batched_bounds_preserving_limiter!
                @test kernel_backend(arch, grid, limiter!) == dev      # (its accuracy stands in the kernel, see unit/accuracy.jl)
                @test_throws ArgumentError Oceananigans.Utils.approximate_math!()

                noinline_dev = with_kernel_hints(dev; always_inline = false)
                @test noinline_dev isa CUDA.CUDABackend
                @test noinline_dev.always_inline === false

                hint_dev = with_kernel_hints(dev; always_inline = false, maxregs = 32)
                chained_dev = with_kernel_hints(hint_dev; fastmath = true)
                @test chained_dev.fastmath === true
                @test chained_dev.maxregs === 32

                # Backend contract forwarding & dynamic workgroupsize launch (> 1024 items)
                @test KernelAbstractions.functional(hint_dev) === true
                @test KernelAbstractions.synchronize(hint_dev) === nothing
                @test sync_device!(hint_dev) === nothing
                buf = KernelAbstractions.allocate(hint_dev, Float32, (2048,))
                @test buf isa CuArray{Float32, 1}
                _hint_dynamic_1d!(hint_dev)(buf; ndrange = 2048)
                KernelAbstractions.synchronize(hint_dev)
                @test Array(buf) == Float32.(1:2048)

                ptx_default = sprint(io -> CUDA.@device_code_ptx io=io launch!(arch, grid, :xyz, _hint_register_heavy_kernel!, out_default, a, b))
                ptx_capped  = sprint(io -> CUDA.@device_code_ptx io=io launch!(arch, grid, :xyz, _hint_register_heavy_kernel!, out_hinted, a, b; maxregs = 32))
                @test !occursin(".maxnreg", ptx_default)
                @test occursin(".maxnreg 32", ptx_capped)

                ptx_trait = sprint(io -> CUDA.@device_code_ptx io=io launch!(arch, grid, :xyz, _hint_trait!, out_hinted, a, b))
                @test occursin(".maxnreg 32", ptx_trait)

                ptx_ieee = sprint(io -> CUDA.@device_code_ptx io=io launch!(arch, grid, :xyz, _hint_div_kernel!, out_default, a, b; fastmath = false))
                ptx_fast = sprint(io -> CUDA.@device_code_ptx io=io launch!(arch, grid, :xyz, _hint_div_kernel!, out_hinted, a, b; fastmath = true))
                @test occursin("div.rn.f32", ptx_ieee)
                @test occursin("div.approx.ftz.f32", ptx_fast) || occursin("rcp.approx.ftz.f32", ptx_fast)
            end
        end
    end

    @testset "GraphCache and execute_captured! [$(typeof(arch))]" for arch in archs
        FT = Float32
        grid = RectilinearGrid(arch, FT; size=(8, 8, 4), extent=(1, 1, 1))

        cache = GraphCache(2)
        @test summary(cache) == "GraphCache(0/2)"
        @test Adapt.adapt(nothing, cache) === nothing
        @test_throws ArgumentError GraphCache(0)

        x = CenterField(grid)
        y_captured = CenterField(grid)
        y_eager = CenterField(grid)
        set!(x, (x, y, z) -> sin(2π * x) + cos(2π * y) + z)

        Δτ₁ = FT(0.25)
        Δτ₂ = FT(0.75)
        Δτ₃ = FT(1.5)

        # Two-hit admission: one-shot varying keys execute eagerly without populating the cache
        for Δτ in (FT(0.1), FT(0.2), FT(0.3))
            run_graph_step!(cache, arch, grid, y_captured, x, Δτ, 2)
            for _ in 1:2
                launch!(arch, grid, :xyz, _graph_axpy!, y_eager, x, Δτ)
            end
        end
        sync_device!(arch)
        @test all(Array(interior(y_captured)) .=== Array(interior(y_eager)))
        @test length(cache) == 0

        # Call 1 warms/admits to seen, call 2 captures, calls 3..5 replay
        for _ in 1:5
            run_graph_step!(cache, arch, grid, y_captured, x, Δτ₁, 3)
            for _ in 1:3
                launch!(arch, grid, :xyz, _graph_axpy!, y_eager, x, Δτ₁)
            end
        end
        sync_device!(arch)
        @test all(Array(interior(y_captured)) .=== Array(interior(y_eager)))

        if supports_graphs(arch)
            @test length(cache) == 1
            # Steady-state replay allocates zero bytes on host
            @test graph_replay_allocations(cache, arch, grid, y_captured, x, Δτ₁, 3) == 0
            for _ in 1:3
                launch!(arch, grid, :xyz, _graph_axpy!, y_eager, x, Δτ₁)
            end
            sync_device!(arch)
            @test all(Array(interior(y_captured)) .=== Array(interior(y_eager)))
        else
            @test length(cache) == 0
        end

        # Changing array contents between replays uses the updated device values
        set!(x, (x, y, z) -> FT(2) * x - y + FT(3) * z)
        run_graph_step!(cache, arch, grid, y_captured, x, Δτ₁, 3)
        for _ in 1:3
            launch!(arch, grid, :xyz, _graph_axpy!, y_eager, x, Δτ₁)
        end
        sync_device!(arch)
        @test all(Array(interior(y_captured)) .=== Array(interior(y_eager)))

        # Changing scalar Δτ must invalidate/recapture (after 2 hits) and produce a distinct result
        before_step = copy(Array(interior(y_captured)))
        for _ in 1:2
            run_graph_step!(cache, arch, grid, y_captured, x, Δτ₂, 3)
            for _ in 1:3
                launch!(arch, grid, :xyz, _graph_axpy!, y_eager, x, Δτ₂)
            end
        end
        sync_device!(arch)
        after_step = Array(interior(y_captured))
        @test all(after_step .=== Array(interior(y_eager)))
        @test after_step != before_step
        supports_graphs(arch) && @test length(cache) == 2

        # Failed capture when cache is full preserves valid entries and is remembered (no repeated double-execution)
        y_sync = CenterField(grid)
        y_sync_eager = CenterField(grid)
        host_calls = Ref(0)
        for _ in 1:4
            before_calls = host_calls[]
            execute_captured!(cache, arch, (y_sync, x, Δτ₁)) do
                host_calls[] += 1
                launch!(arch, grid, :xyz, _graph_axpy!, y_sync, x, Δτ₁)
                sync_device!(arch)
            end
            launch!(arch, grid, :xyz, _graph_axpy!, y_sync_eager, x, Δτ₁)
            if host_calls[] > 3
                @test host_calls[] - before_calls == 1
            end
        end
        sync_device!(arch)
        @test all(Array(interior(y_sync)) .=== Array(interior(y_sync_eager)))
        if supports_graphs(arch)
            @test length(cache) == 2
            # Both existing entries survived the failed capture on a full cache (0-alloc replay)
            @test graph_replay_allocations(cache, arch, grid, y_captured, x, Δτ₁, 3) == 0
            for _ in 1:3
                launch!(arch, grid, :xyz, _graph_axpy!, y_eager, x, Δτ₁)
            end
            sync_device!(arch)
            @test all(Array(interior(y_captured)) .=== Array(interior(y_eager)))
        end

        # Exceeding capacity with matching topology updates in place, and mismatched topology re-instantiates
        # (Note: Δτ₁ was just promoted to MRU above, so Δτ₂ is evicted and Δτ₁ remains hot!)
        for _ in 1:2
            run_graph_step!(cache, arch, grid, y_captured, x, Δτ₃, 3)
            for _ in 1:3
                launch!(arch, grid, :xyz, _graph_axpy!, y_eager, x, Δτ₃)
            end
        end
        sync_device!(arch)
        @test all(Array(interior(y_captured)) .=== Array(interior(y_eager)))
        @test length(cache) <= 2
        if supports_graphs(arch)
            @test graph_replay_allocations(cache, arch, grid, y_captured, x, Δτ₁, 3) == 0
            for _ in 1:3
                launch!(arch, grid, :xyz, _graph_axpy!, y_eager, x, Δτ₁)
            end
            sync_device!(arch)
            @test all(Array(interior(y_captured)) .=== Array(interior(y_eager)))
        end

        for _ in 1:2
            run_graph_step!(cache, arch, grid, y_captured, x, Δτ₃, 4)
            for _ in 1:4
                launch!(arch, grid, :xyz, _graph_axpy!, y_eager, x, Δτ₃)
            end
        end
        sync_device!(arch)
        @test all(Array(interior(y_captured)) .=== Array(interior(y_eager)))
        @test length(cache) <= 2

        # Changing destination buffer must leave the previous buffer untouched
        y_other = CenterField(grid)
        y_other_eager = CenterField(grid)
        y_prev_snapshot = copy(Array(interior(y_captured)))
        for _ in 1:2
            run_graph_step!(cache, arch, grid, y_other, x, Δτ₃, 2)
            for _ in 1:2
                launch!(arch, grid, :xyz, _graph_axpy!, y_other_eager, x, Δτ₃)
            end
        end
        sync_device!(arch)
        @test all(Array(interior(y_other)) .=== Array(interior(y_other_eager)))
        @test all(Array(interior(y_captured)) .=== y_prev_snapshot)

        # Nested execute_captured! falls back to eager inside capture while supports_graphs stays static
        outer_cache = GraphCache(2)
        inner_cache = GraphCache(2)
        y_nested = CenterField(grid)
        y_nested_eager = CenterField(grid)
        expected_support = supports_graphs(arch)
        observed_static_support = Ref(true)
        for _ in 1:3
            execute_captured!(outer_cache, arch, (y_nested, x, Δτ₁)) do
                observed_static_support[] &= (supports_graphs(arch) == expected_support)
                execute_captured!(inner_cache, arch, (y_nested, x, Δτ₁)) do
                    launch!(arch, grid, :xyz, _graph_axpy!, y_nested, x, Δτ₁)
                end
            end
            launch!(arch, grid, :xyz, _graph_axpy!, y_nested_eager, x, Δτ₁)
        end
        sync_device!(arch)
        @test observed_static_support[]
        @test all(Array(interior(y_nested)) .=== Array(interior(y_nested_eager)))

        # Non-CUDA Julia exceptions thrown during capture must propagate (even after an invalidating sync)
        error_cache = GraphCache(2)
        call_number = Ref(0)
        function throw_on_capture()
            call_number[] += 1
            launch!(arch, grid, :xyz, _graph_axpy!, y_sync, x, Δτ₁)
            if call_number[] == 3
                try
                    sync_device!(arch)
                catch
                end
                error("user boom")
            end
            return nothing
        end
        execute_captured!(throw_on_capture, error_cache, arch, :err_key)
        if supports_graphs(arch)
            @test_throws ErrorException("user boom") execute_captured!(throw_on_capture, error_cache, arch, :err_key)
        end

        # CUDA capture errors (CaptureError on CUDA 6.6+, ERROR_CAPTURED_EVENT on CUDA 6+)
        # fall back to eager execution and mark the key uncapturable rather than rethrowing.
        if supports_graphs(arch)
            capture_errors = Any[]
            isdefined(CUDA, :CaptureError) && push!(capture_errors, CUDA.CaptureError("simulated capture error"))
            isdefined(CUDA, :ERROR_CAPTURED_EVENT) && push!(capture_errors, CUDA.CuError(CUDA.ERROR_CAPTURED_EVENT))
            for (error_index, capture_error) in enumerate(capture_errors)
                capture_error_cache = GraphCache(2)
                capture_error_calls = Ref(0)
                function throw_capture_error_during_record()
                    capture_error_calls[] += 1
                    Oceananigans.Utils.is_capturing_graph(arch) && throw(capture_error)
                    launch!(arch, grid, :xyz, _graph_axpy!, y_sync, x, Δτ₁)
                    return nothing
                end
                for _ in 1:3
                    execute_captured!(throw_capture_error_during_record, capture_error_cache, arch, (:capture_error_key, error_index))
                end
                @test length(capture_error_cache) == 0
                @test capture_error_calls[] == 4
                @test length(capture_error_cache.uncapturable) == 1
            end
        end

        # without_graph_capture suspends both capture and replay, nests cleanly, and restores on throw
        suspended_cache = GraphCache(2)
        y_suspended = CenterField(grid)
        y_suspended_eager = CenterField(grid)
        without_graph_capture() do
            without_graph_capture() do
                for _ in 1:3
                    run_graph_step!(suspended_cache, arch, grid, y_suspended, x, Δτ₁, 2)
                    for _ in 1:2
                        launch!(arch, grid, :xyz, _graph_axpy!, y_suspended_eager, x, Δτ₁)
                    end
                end
            end
        end
        sync_device!(arch)
        @test length(suspended_cache) == 0
        @test all(Array(interior(y_suspended)) .=== Array(interior(y_suspended_eager)))

        @test_throws ErrorException("suspended boom") without_graph_capture() do
            error("suspended boom")
        end

        # Capture resumes cleanly after without_graph_capture exits, and without_graph_capture bypasses cached entries
        for _ in 1:2
            run_graph_step!(suspended_cache, arch, grid, y_suspended, x, Δτ₁, 2)
            for _ in 1:2
                launch!(arch, grid, :xyz, _graph_axpy!, y_suspended_eager, x, Δτ₁)
            end
        end
        @test length(suspended_cache) == (supports_graphs(arch) ? 1 : 0)

        eager_calls = Ref(0)
        without_graph_capture() do
            execute_captured!(suspended_cache, arch, (y_suspended, x, Δτ₁, 2)) do
                eager_calls[] += 1
            end
        end
        @test eager_calls[] == 1

        # invalidate_graph_caches! returns nothing, flushes stale entries on next execute_captured!, and re-captures cleanly
        @test invalidate_graph_caches!() === nothing
        run_graph_step!(suspended_cache, arch, grid, y_suspended, x, Δτ₁, 2)
        for _ in 1:2
            launch!(arch, grid, :xyz, _graph_axpy!, y_suspended_eager, x, Δτ₁)
        end
        @test length(suspended_cache) == 0
        run_graph_step!(suspended_cache, arch, grid, y_suspended, x, Δτ₁, 2)
        for _ in 1:2
            launch!(arch, grid, :xyz, _graph_axpy!, y_suspended_eager, x, Δτ₁)
        end
        @test length(suspended_cache) == (supports_graphs(arch) ? 1 : 0)

        # Launches for the entries of a list, which is another length in each step. There is room for the graph of one of the two
        # lists, so each graph has to make way for the other one, and such a graph can't be updated
        withenv("AEOLUS_INFRA_ENABLE" => "F215") do
            most, lengths = 1000, (300, 1000, 0, 700, 1)
            on_device(a) = on_architecture(arch, collect(Int32, a))
            new_list() = (on_device(zeros(most)), on_device(zeros(most)), on_device(most:-1:1), on_device([0]))      # (a CPU has more groups)
            two_lists = (new_list(), new_list())
            cache = GraphCache(1)
            foreach(_ -> visit_lists!(cache, arch, grid, two_lists, lengths), 1:2)
            visit_lists!(GraphCache(1), arch, grid, two_lists, lengths; collect_garbage = true)      # as after a restart
            @test isempty(cache.uncapturable) && length(cache) == (supports_graphs(arch) ? 1 : 0)
        end

        if supports_graphs(arch)
            @test graph_replay_allocations(suspended_cache, arch, grid, y_suspended, x, Δτ₁, 2) == 0
            for _ in 1:2
                launch!(arch, grid, :xyz, _graph_axpy!, y_suspended_eager, x, Δτ₁)
            end
        end
        sync_device!(arch)
        @test all(Array(interior(y_suspended)) .=== Array(interior(y_suspended_eager)))

        empty!(cache)
        @test length(cache) == 0
    end

    @testset "isregional and apply_regionally!" begin
        names40 = ntuple(i -> Symbol(:f, i), Val(40))
        vals40 = ntuple(i -> iseven(i) ? Float64(i) : i, Val(40))
        nt40 = NamedTuple{names40}(vals40)
        nt40_regional = merge(nt40, (; regional = MultiRegionObject((1, 2))))

        @test @inferred(isregional(nt40)) === false
        @test @inferred(isregional(vals40)) === false
        @test @inferred(isregional(nt40_regional)) === true
        @test @inferred(isregional(values(nt40_regional))) === true

        isregional_allocations(nt40)
        isregional_allocations(vals40)
        @test isregional_allocations(nt40) == 0
        @test isregional_allocations(vals40) == 0

        apply_regionally_allocations(_region_noop, nt40)
        @test apply_regionally_allocations(_region_noop, nt40) == 0
        @test apply_regionally!(_region_first_scaled, nt40) == 1
        @test apply_regionally!(_region_first_scaled, nt40; scale=3) == 3

        out = MultiRegionObject((Ref(0), Ref(0)))
        apply_regionally!(_set_region_scaled!, out, MultiRegionObject((2, 5)))
        @test (out.regional_objects[1][], out.regional_objects[2][]) == (2, 5)

        apply_regionally!(_set_region_scaled!, out, MultiRegionObject((2, 5)); scale=MultiRegionObject((3, 4)))
        @test (out.regional_objects[1][], out.regional_objects[2][]) == (6, 20)

        f_mro = MultiRegionObject(((r, x; scale=1) -> (r[] = scale * x + 1; nothing),
                                   (r, x; scale=1) -> (r[] = scale * x + 2; nothing)))
        apply_regionally!(f_mro, out, MultiRegionObject((10, 20)))
        @test (out.regional_objects[1][], out.regional_objects[2][]) == (11, 22)

        apply_regionally!(f_mro, out, MultiRegionObject((10, 20)); scale=MultiRegionObject((2, 3)))
        @test (out.regional_objects[1][], out.regional_objects[2][]) == (21, 62)

        for arch in archs
            @test convert_to_device(arch, nt40) === nt40

            grid = RectilinearGrid(arch; size=(2, 2, 2), extent=(1, 1, 1))
            f_center = CenterField(grid)
            fields40 = NamedTuple{names40}(ntuple(_ -> f_center, Val(40)))
            converted_fields = convert_to_device(arch, fields40)
            converted_single = convert_to_device(arch, f_center)
            @test keys(converted_fields) == names40
            @test typeof(first(converted_fields)) == typeof(converted_single)
            @test typeof(last(converted_fields)) == typeof(converted_single)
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

    @testset "L2 cache persistence" begin
        l2_return_constant() = 42
        l2_allocations(f::F, arch, data) where F = @allocated with_l2_persistence(f, arch, data)

        for arch in archs
            data = on_architecture(arch, zeros(Float32, 64))
            @test with_l2_persistence(l2_return_constant, arch, data) == 42
            @test with_l2_persistence(l2_return_constant, arch, nothing) == 42
            @test with_l2_persistence(l2_return_constant, arch, (data,)) == 42
            @test_throws ErrorException with_l2_persistence(arch, data) do
                error("l2-propagate")
            end
            @test_throws ArgumentError with_l2_persistence(l2_return_constant, arch, data; hit_ratio = -0.1f0)
            @test_throws ArgumentError with_l2_persistence(l2_return_constant, arch, data; hit_ratio = 1.1f0)

            is_cuda_gpu = arch isa GPU && device(arch) isa CUDA.CUDABackend && CUDA.functional()

            if arch isa CPU || (is_cuda_gpu && CUDA.capability(CUDA.device()) < v"8.0")
                l2_allocations(l2_return_constant, arch, data)
                @test l2_allocations(l2_return_constant, arch, data) == 0
            end

            if is_cuda_gpu
                slab = CUDA.zeros(Float32, 64)
                first_half = reshape(view(slab, 1:32), 4, 8)
                second_half = reshape(view(slab, 33:64), 4, 8)
                separate = CUDA.zeros(Float32, 4, 8)
                @test with_l2_persistence(l2_return_constant, arch, (first_half, second_half)) == 42
                @test with_l2_persistence(l2_return_constant, arch, (second_half, first_half)) == 42
                @test with_l2_persistence(l2_return_constant, arch, (first_half, separate)) == 42
                @test with_l2_persistence(l2_return_constant, arch, OffsetArray(slab, -3)) == 42
                @test with_l2_persistence(l2_return_constant, arch, StaticStridesOffsetArray(slab, -3)) == 42

                cuda_ext = Base.get_extension(Oceananigans, :OceananigansCUDAExt)
                @test cuda_ext.l2_persistence_span((first_half, second_half)) == (reinterpret(CUDA.CuPtr{Cvoid}, pointer(slab)), sizeof(slab))
                @test cuda_ext.l2_persistence_span((second_half, first_half)) == (reinterpret(CUDA.CuPtr{Cvoid}, pointer(slab)), sizeof(slab))
                # Overlapping / duplicate slice with a gap to a third slice must not be reported as contiguous
                first_quarter = view(slab, 1:16)
                fourth_quarter = view(slab, 49:64)
                span_ptr, span_bytes = cuda_ext.l2_persistence_span((first_quarter, first_quarter, fourth_quarter))
                @test span_bytes == sizeof(first_quarter)
                @test cuda_ext.l2_persistence_span(OffsetArray(slab, -3)) == (reinterpret(CUDA.CuPtr{Cvoid}, pointer(slab)), sizeof(slab))

                function eval_table_kernel!(dst, table)
                    i = CUDA.threadIdx().x
                    if i <= length(dst)
                        FT = eltype(dst)
                        x = FT(i) / FT(17)
                        @inbounds dst[i] = table(x, FT(0.25), FT(0.5), FT(0.75))
                    end
                    return nothing
                end

                code_ptx_kwargs(ver) = isdefined(CUDA, :with_l2_access_policy) ? (; arch=ver) : (; cap=ver)
                cuda_driver = parentmodule(CUDA.isdone)

                for (FT, sm75_pat, sm90_pat) in ((Float32, r"ld\.global\.nc\.(?:b32|f32)", r"ld\.global\.nc\.L2::cache_hint\.b32"),
                                                 (Float64, r"ld\.global\.nc\.(?:b64|f64)", r"ld\.global\.nc\.L2::cache_hint\.b64"))
                    tf4 = TabulatedFunction((x, y, z, w) -> x + y + z + w, arch, FT;
                                            range=((0, 1), (0, 1), (0, 1), (0, 1)), points=(4, 4, 4, 4))
                    @test with_l2_persistence(l2_return_constant, arch, tf4) == 42

                    out = CUDA.zeros(FT, 16)
                    CUDA.@cuda threads=16 eval_table_kernel!(out, tf4)
                    out_host = Array(out)
                    for i in 1:16
                        @test isapprox(out_host[i], FT(i) / FT(17) + FT(1.5); atol=FT(1e-5))
                    end

                    tf_dev_t = typeof(CUDA.cudaconvert(tf4))
                    ptx_75 = sprint(io -> CUDA.code_ptx(io, eval_table_kernel!,
                                                        Tuple{CUDA.CuDeviceVector{FT, 1}, tf_dev_t};
                                                        code_ptx_kwargs(v"7.5")..., kernel=true, raw=true, dump_module=true))
                    ptx_90 = sprint(io -> CUDA.code_ptx(io, eval_table_kernel!,
                                                        Tuple{CUDA.CuDeviceVector{FT, 1}, tf_dev_t};
                                                        code_ptx_kwargs(v"9.0")..., kernel=true, raw=true, dump_module=true))
                    @test !occursin("L2::cache_hint", ptx_75)
                    @test !occursin("ld.global.nc.b8", ptx_75)
                    @test length(collect(eachmatch(sm75_pat, ptx_75))) == 16
                    @test length(collect(eachmatch(r"createpolicy\.fractional\.L2::evict_last\.b64", ptx_90))) == 1
                    @test length(collect(eachmatch(sm90_pat, ptx_90))) == 16

                    if isdefined(cuda_driver, :CUDA_Compiler) && isdefined(cuda_driver.CUDA_Compiler, :ptxas_path)
                        mktempdir() do dir
                            ptx_file = joinpath(dir, "tab.ptx")
                            cubin_file = joinpath(dir, "tab.cubin")
                            write(ptx_file, ptx_90)
                            buf = IOBuffer()
                            run(pipeline(`$(cuda_driver.CUDA_Compiler.ptxas_path) -arch=sm_90 --verbose $ptx_file -o $cubin_file`;
                                         stdout=buf, stderr=buf))
                            @test occursin("0 bytes spill stores, 0 bytes spill loads", String(take!(buf)))
                        end
                    end
                end
            end
        end
    end

    @testset "Words for lines of 32 cells" begin
        # A code stands for a bound that isn't smaller, and is larger if the number is
        steps = [reinterpret(Float32, (UInt32(983 + c)) << 20) for c in 1:62]
        numbers = sort!([0f0; 1f-45; 1f-38; 1f-10; steps; prevfloat.(steps); nextfloat.(steps); 13.5f0; 100f0; floatmax(Float32)])
        codes, bounds = bound_code.(numbers), bound_from_code.(bound_code.(numbers))
        @test issorted(codes)
        @test all(bounds .>= numbers)
        @test all(b <= 1.125f0 * x for (b, x) in zip(bounds, numbers) if 1/16 <= x <= 13)
        @test bound_code.(steps) == 1:62
        @test bound_code.(-numbers) == codes
        @test bound_code(0f0) == bound_code(-0f0) == 0 && bound_from_code(0x00000000) === 0f0
        @test bound_code(NaN32) == bound_code(-NaN32) == bound_code(Inf32) == 63 && bound_from_code(0x0000003f) === Inf32
        # A Float64 between two Float32 isn't rounded down
        @test bound_from_code(bound_code(nextfloat(1.0)), Float64) > 1

        # Five numbers share a word, and all bits together say "anything" for each of them
        speeds = (0f0, 1f0, NaN32, 12.9f0, 2f-3)
        word = pack_bounds(speeds)
        @test ntuple(n -> line_bound(word, Val(n)), 5) === (0f0, 1f0, Inf32, 13f0, 1f0 / 16)
        @test all(n -> line_bound(typemax(UInt32), Val(n)) === Inf32, 1:5)

        # Two launches with words of their own, one of them written
        grid = RectilinearGrid(size=(64, 3, 5), extent=(64, 3, 5))
        falls, winds = LineWords{2}(CPU(), grid), LineWords{1}(CPU(), grid)
        for k in 1:6, j in 1:3, i in 1:64
            store_line_word!(falls, Val(1), i, j, k, UInt32((i - 1) ÷ 32 + 10j + 100k))
        end
        @test line_word(falls, Val(1), 1, 2, 6) == line_word(falls, Val(1), 32, 2, 6) == 620
        @test line_word(falls, Val(1), 33, 2, 6) == line_word(falls, Val(1), 64, 2, 6) == 621
        @test all(==(typemax(UInt32)), winds.array) && all(line_word(falls, Val(2), i, j, k) == typemax(UInt32) for i in 1:64, j in 1:3, k in 1:6)
        # In memory the words of a line come first, then its levels
        @test size(falls.array) == (2, 6, 2, 3)
        # The first word as an array of its own, for a kernel that knows of no other
        first_word = view(falls.array, 1, :, :, :)
        @test first_word[6, 2, 2] == 621
        Oceananigans.TimeSteppers.fields_were_written!(falls)
        @test all(==(typemax(UInt32)), falls.array)
    end

    @testset "Warp compaction primitives" begin
        @test !supports_warp_compaction(CPU())
        @test warp_ballot(true) === UInt32(1)
        @test warp_ballot(false) === UInt32(0)
        @test warp_maximum(2.5f0) === 2.5f0
        @test isnan(warp_maximum(NaN))

        counter = Int32[0]
        @test atomic_increment!(counter) === Int32(1)
        @test counter[1] === Int32(1)

        # The warps of a group get their entries with one addition. The fourth lies outside of the grid.
        masks, counter, list = UInt32[0x1, 0x0, 0x3, 0x7], Int32[2], zeros(UInt32, 6)
        list_active_warps!((warp, mask, factor) -> UInt32(factor * warp) | mask, list, counter, masks, 1:3, 16)
        @test counter[1] == 4
        @test list == [0x00, 0x00, 0x11, 0x33, 0x00, 0x00]
        list_active_warps!((warp, mask) -> error("No warp has work"), list, counter, zeros(UInt32, 4), 1:4)
        @test counter[1] == 4
        @test list_workgroup_size(device(CPU())) == 256
        # As many as an SM has registers for, at most 512
        for (maxregs, threads) in (64 => 512, 128 => 512, 160 => 256, 255 => 256)
            @test list_workgroup_size(with_kernel_hints(CUDA.CUDABackend(); maxregs)) == threads
        end
        @test list_workgroup_size(CUDA.CUDABackend()) == 256

        for arch in archs
            if supports_warp_compaction(arch)
                masks = on_architecture(arch, Vector{Tuple{UInt32, UInt32}}(undef, 3))
                gpu_count = on_architecture(arch, zeros(Int32, 1))
                kernel! = _test_warp_compact_kernel!(device(arch), (32, 3))
                kernel!(masks, gpu_count; ndrange = (32, 3))
                Oceananigans.Utils.sync_device!(arch)

                @test Array(gpu_count)[1] === Int32(2)
                collected = sort(Array(masks)[1:2]; by = first)
                @test collected == [(UInt32(1), UInt32(0x55555555)), (UInt32(2), UInt32(0xffff0000))]

                # Six rows in groups of four: the last group is half outside, and no row of its other half has work
                for works in (UInt32[0x1, 0x0, 0xf0000000, 0x7, 0x0, 0x80000000], UInt32[0x1, 0x2, 0x3, 0x4, 0x0, 0x0], zeros(UInt32, 6))
                    masks = on_architecture(arch, fill((UInt32(0), UInt32(0)), 7))
                    gpu_count = on_architecture(arch, zeros(Int32, 1))
                    _test_list_warps_together_kernel!(device(arch), (32, 4))(masks, gpu_count, on_architecture(arch, works), Val(4); ndrange = (32, 6))
                    Oceananigans.Utils.sync_device!(arch)
                    expected = [(UInt32(j), work) for (j, work) in enumerate(works) if work != 0]
                    @test Array(gpu_count)[1] == length(expected)
                    @test sort(Array(masks)[1:length(expected)]; by = first) == expected
                    @test all(==((UInt32(0), UInt32(0))), Array(masks)[length(expected)+1:end])
                end
            end
        end
    end
end
