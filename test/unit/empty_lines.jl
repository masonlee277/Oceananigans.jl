include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using KernelAbstractions: @index, @kernel
using Oceananigans.TimeSteppers: fields_were_written!
using Oceananigans.Utils: EmptyLines, LineWords, launch!, leave_out_empty_lines, supports_empty_lines
using Random: MersenneTwister

# Rain and snow have a value of +0 where there is nothing, and their speed one of -0
const NOTHING_THERE = (rain = 0, snow = 0, speed = -0.0)

@kernel function _store!(fields, new_values, lines)
    i, j, k = @index(Global, NTuple)
    stores = leave_out_empty_lines(fields, lines, i, j, k)
    @inbounds stores.rain[i, j, k] = new_values.rain[i, j, k]
    @inbounds stores.speed[i, j, k] = -new_values.speed[i, j, k]
    @inbounds stores.snow[i, j, k] = new_values.snow[i, j, k]
    @inbounds stores.air[i, j, k] = stores.rain[i, j, k] + 1        # an array without a book, and a load
end

lines_of(values) = reshape(values, 32, :, size(values, 2), size(values, 3))
bits(x) = reinterpret(Base.uinttype(eltype(x)), x)
holds_something(values, empty) = dropdims(any(bits(lines_of(values)) .!= bits([empty]); dims = 1); dims = 1)      # line, j, k

# Lines are empty in half of the arrays and stages. The others hold a few numbers, or a zero of the other sign
function random_values(random, FT, size, empty)
    values = fill(empty, size)
    for k in 1:size[3], j in 1:size[2], line in 1:size[1] ÷ 32
        cells = view(values, 32line-31:32line, j, k)
        what = rand(random, 1:8)
        what > 6 ? (cells .= rand(random, FT, 32)) : what > 5 ? (cells[rand(random, 1:32)] = rand(random, FT)) : what > 4 && (cells[rand(random, 1:32)] = -empty)
    end
    return values
end

function empty_line_fields(arch, FT; level_last = false)
    grid = RectilinearGrid(arch, FT; size = (96, 8, 12), extent = (1, 1, 1))
    fields = (rain = CenterField(grid), air = CenterField(grid), snow = CenterField(grid), speed = CenterField(grid))
    return grid, fields, EmptyLines(LineWords{2}(arch, grid; level_last), Val(2), NOTHING_THERE)      # the first word is that of somebody else
end

@testset "Lines that stay empty aren't stored again [$(typeof(arch)), $FT, level last: $level_last]" for arch in archs, FT in (Float32, Float64), level_last in (false, true)
    grid, fields, lines = empty_line_fields(arch, FT; level_last)
    leaves_out = supports_empty_lines(arch, grid)
    names, empty_values = keys(NOTHING_THERE), map(FT, NOTHING_THERE)
    new_fields = map(_ -> CenterField(grid), fields)
    values_of(field) = Array(interior(field))

    function stage!(new_values, workgroup)
        foreach(name -> interior(new_fields[name]) .= on_architecture(arch, name == :speed ? -new_values[name] : new_values[name]), names)
        launch!(arch, grid, :xyz, _store!, fields, new_fields, lines; workgroup)
    end

    # Every line that has to be stored holds NaN before: one that held something, and one that will
    function spoil!(held, new_values)
        for (n, name) in enumerate(names)
            has_to_be_stored = held[n] .| holds_something(new_values[name], empty_values[name])
            values = values_of(fields[name])
            lines_of(values) .= ifelse.(reshape(has_to_be_stored, 1, size(has_to_be_stored)...), FT(NaN), lines_of(values))
            interior(fields[name]) .= on_architecture(arch, values)
        end
    end

    in_order(array) = level_last ? permutedims(array, (1, 4, 2, 3)) : array      # word, level, line, row
    book() = in_order(Array(lines.words.array))[2, 1:size(grid, 3), :, :]
    answers(book) = map(n -> permutedims((book .>> (n - 1)) .& 1 .== 1, (2, 3, 1)), 1:3)
    is_right(new_values) = all(name -> bits(values_of(fields[name])) == bits(new_values[name]), names) && values_of(fields.air) == new_values.rain .+ 1

    for workgroup in (nothing, Val((32, 4)), Val((32, 1)), Val((8, 4)), Val((48, 2)))
        random = MersenneTwister(141)
        one_line = leaves_out && workgroup in (Val((32, 4)), Val((32, 1)))
        fields_were_written!(lines)
        @test all(==(typemax(UInt32)), Array(lines.words.array))

        for stage in 1:12
            held = answers(book())
            new_values = map(empty -> random_values(random, FT, size(grid), empty), empty_values)
            spoil!(held, new_values)
            stage!(new_values, workgroup)
            @test is_right(new_values)
            now = answers(book())
            @test all(n -> all(now[n] .>= holds_something(new_values[n], empty_values[n])), 1:3)      # never "empty" where something is
            one_line && @test all(n -> now[n] == holds_something(new_values[n], empty_values[n]), 1:3)
        end
    end

    @test all(==(typemax(UInt32)), Array(lines.words.array)[1, :, :, :])      # the other word is as it was

    @testset "What somebody else writes into an empty line stays, until the book is told" begin
        nothing_there = map(empty -> fill(empty, size(grid)), empty_values)
        fields_were_written!(lines)
        stage!(nothing_there, Val((32, 4)))
        @test is_right(nothing_there)
        interior(fields.rain, 40:40, 3:3, 5:5) .= 7
        stage!(nothing_there, Val((32, 4)))
        @test is_right(nothing_there) == !leaves_out      # this shows that lines are left out, and what goes wrong then
        fields_were_written!(lines)
        stage!(nothing_there, Val((32, 4)))
        @test is_right(nothing_there)

        # A kernel in groups of another shape stores all, and says so to the next one
        something = map(copy, nothing_there)
        something.snow[70, 2, 3] = 1
        stage!(something, Val((8, 4)))
        @test is_right(something)
        stage!(nothing_there, Val((32, 4)))
        @test is_right(nothing_there)
    end

    @testset "Without a book nothing changes" begin
        random = MersenneTwister(5)
        new_values = map(empty -> random_values(random, FT, size(grid), empty), empty_values)
        foreach(name -> interior(new_fields[name]) .= on_architecture(arch, name == :speed ? -new_values[name] : new_values[name]), names)
        foreach(name -> fill!(fields[name], NaN), names)
        launch!(arch, grid, :xyz, _store!, fields, new_fields, nothing)
        @test is_right(new_values)
    end
end

@testset "A book has 32 bits for each line" begin
    grid = RectilinearGrid(CPU(), size = (32, 1, 1), extent = (1, 1, 1))
    names = Tuple(Symbol(:q, n) for n in 1:33)
    words = LineWords{1}(CPU(), grid)
    @test_throws ArgumentError EmptyLines(words, Val(1), NamedTuple{names}(ntuple(_ -> 0, 33)))
    lines = EmptyLines(words, Val(1), NamedTuple{names[1:32]}(ntuple(_ -> 0, 32)))
    @test startswith(summary(lines), "EmptyLines of q1, q2")
    @test !supports_empty_lines(CPU(), grid)
end
