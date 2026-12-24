include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using KernelAbstractions: KernelAbstractions, @index, @kernel
using Oceananigans.Architectures: device
using Oceananigans.TimeSteppers: fields_were_written!, remembers_fields
using Oceananigans.Utils: LineWords, bound_code, bounds_of_line, launch!, line_bound, line_word, store_line_word!, supports_warp_maximum, warp_maximum,
                           highest_level, levels_with_any, lowest_level_has, nonzero_bounds_of_levels, nonzero_codes, number_of_levels, one_level_up
using Oceananigans.Advection: visit_set_levels
using Random: MersenneTwister

# As "word, level, line, row"
in_order(words::LineWords{N, level_last}) where {N, level_last} = level_last ? permutedims(Array(words.array), (1, 4, 2, 3)) : Array(words.array)

# A kernel that computes three fields, and leaves the largest numbers of each line for another one
@kernel function _compute!(fields, new_values, words)
    i, j, k = @index(Global, NTuple)
    numbers = map(new -> @inbounds(new[i, j, k]), new_values)
    for n in 1:3
        @inbounds fields[n][i, j, k] = numbers[n]
    end
    store_line_word!(words, Val(2), i, j, k, bounds_of_line(numbers, i))
end

@testset "Bounds of lines from the kernel that computes a field [$(typeof(arch)), $FT, level last: $level_last]" for arch in archs, FT in (Float32, Float64), level_last in (false, true)
    grid = RectilinearGrid(arch, FT; size = (96, 8, 12), extent = (1, 1, 1))
    fields, new_fields = ntuple(_ -> CenterField(grid), 3), ntuple(_ -> CenterField(grid), 3)
    words = LineWords{2}(arch, grid; level_last)
    @test remembers_fields(words)
    random = MersenneTwister(144)

    # A few numbers of all sizes and signs in half of the lines, so that the largest one can be anywhere in a line
    function random_values()
        values = zeros(FT, size(grid))
        for k in 1:12, j in 1:8, line in 1:3, _ in 1:rand(random, (0, 0, 1, 3))
            values[32line - rand(random, 0:31), j, k] = rand(random, (-1, 1)) * FT(10)^rand(random, -3:2) * rand(random, FT)
        end
        return values
    end

    for workgroup in (nothing, Val((32, 4)), Val((32, 1)), Val((8, 4)), Val((16, 2)), Val((48, 2)))
        for _ in 1:3
            new_values = ntuple(_ -> random_values(), 3)
            foreach((field, values) -> interior(field) .= on_architecture(arch, values), new_fields, new_values)
            launch!(arch, grid, :xyz, _compute!, fields, new_fields, words; workgroup)
            array = in_order(words)
            for n in 1:3
                largest = dropdims(maximum(abs, reshape(new_values[n], 32, 3, 8, 12); dims = 1); dims = 1)
                bounds = [line_bound(array[2, k, line, j], Val(n), FT) for line in 1:3, j in 1:8, k in 1:12]
                @test all(bounds .>= largest)      # in groups of any shape
                codes = [(array[2, k, line, j] >> 6(n - 1)) & 0x3f for line in 1:3, j in 1:8, k in 1:12]
                supports_warp_maximum(architecture(grid)) && workgroup in (Val((32, 4)), Val((32, 1))) && @test codes == bound_code.(largest)
            end
            of_each = [[line_bound(word, Val(n), FT) for word in array[2, 1:12, :, :]] for n in 1:3]
            @test [line_bound(word, (Val(1), Val(2), Val(3)), FT) for word in array[2, 1:12, :, :]] == max.(of_each...)
            @test all(==(typemax(UInt32)), array[1, :, :, :])        # the word of somebody else
            @test all(==(typemax(UInt32)), array[:, 13, :, :])       # and the uppermost faces, which this kernel doesn't compute
        end
    end

    fields_were_written!(words)
    @test all(==(typemax(UInt32)), Array(words.array))
end

@testset "Halo cells have no words [level last: $level_last]" for level_last in (false, true)
    grid = RectilinearGrid(CPU(), size = (64, 2, 4), extent = (1, 1, 1))
    words = LineWords{1}(CPU(), grid; level_last)
    foreach(line -> store_line_word!(words, Val(1), 32line - 31, 1, 1, UInt32(line)), 1:2)
    @test [line_word(words, Val(1), i, 1, 1) for i in (1, 32, 33, 64)] == [1, 1, 2, 2]
    @test line_word(words, Val(1), 1, 1, 5) == typemax(UInt32)      # the level above the uppermost one
    six_levels = LineWords{1}(CPU(), grid; levels_above = 6, level_last)
    @test number_of_levels(words) == 5 && number_of_levels(six_levels) == 10
    @test all(line_word(six_levels, Val(1), 64, 2, k) == typemax(UInt32) for k in 5:10)
    for (i, j, k) in ((0, 1, 1), (-3, 1, 1), (65, 1, 1), (1, 0, 1), (1, 3, 1), (1, 1, 0), (1, 1, 6))
        @test_throws BoundsError line_word(words, Val(1), i, j, k)
    end
end

@kernel _store_largest!(largest, x) = (i = @index(Global); @inbounds largest[i] = warp_maximum(x[i]))

@testset "The largest number of a warp with a zero of the other sign [$(typeof(arch))]" for arch in archs
    x = on_architecture(arch, Float32[isodd(n) ? -0.0 : n for n in 1:32])
    largest = on_architecture(arch, zeros(Float32, 32))
    _store_largest!(device(arch), 32)(largest, x; ndrange = 32)
    KernelAbstractions.synchronize(device(arch))
    @test Array(largest) == (supports_warp_maximum(arch) ? fill(32f0, 32) : Array(x))
end

@testset "Which of six levels have a bound that isn't zero, of the first $M" for M in 1:5
    random = MersenneTwister(232)
    some_word() = rand(random, (0x00000000, 0x00000000, typemax(UInt32), rand(random, UInt32), one(UInt32) << rand(random, 0:31)))
    has(word, n) = (word >> 6(n - 1)) & 0x3f != 0
    for _ in 1:2000
        words = ntuple(_ -> some_word(), 6)
        levels = nonzero_bounds_of_levels(words, Val(M))
        above = one_level_up(levels, Val(M))
        next = highest_level(levels, Val(M))
        same = true
        for n in 1:5, l in 1:6
            same &= lowest_level_has(levels >> (l - 1), Val(n)) == (n <= M && has(words[l], n))
            same &= lowest_level_has(above >> (l - 1), Val(n)) == (n <= M && l > 1 && has(words[max(l - 1, 1)], n))
        end
        same &= all(n -> lowest_level_has(next, Val(n)) == (n <= M && has(words[6], n)), 1:5)
        same &= highest_level(nonzero_codes(words[6], Val(M)), Val(M)) == next
        visited = levels_with_any(levels, Val(M))
        same &= visit_set_levels((k, found) -> (found..., k), (), visited, 12) == Tuple(12 + l for l in 1:6 if any(n -> has(words[l], n), 1:M))
        @test same
    end
end
