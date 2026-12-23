using Test
using CUDA
using KernelAbstractions: @kernel, @index, @localmem, @synchronize
using Oceananigans
using Oceananigans.Architectures: architecture, device, on_architecture
using Oceananigans.Utils: GraphCache, execute_captured!, supports_graphs, launch_beside!, runs_side_by_side, take_entries!

archs = CUDA.functional() ? (CPU(), GPU()) : (CPU(),)
const GROUP = 64

# Each workgroup takes the next entries of the list and adds one to the place that each entry names
@kernel function _visit_listed!(visits, list, counter)
    first_entry = @localmem Int32 (1,)
    if @index(Local, Linear) == 1
        @inbounds first_entry[1] = take_entries!(counter, GROUP)
    end
    @synchronize()
    n = @inbounds first_entry[1] + @index(Local, Linear)
    if n <= @inbounds counter[1]
        @inbounds visits[list[n]] += one(Int32)
    end
end

@kernel function _double!(b, a)
    n = @index(Global)
    @inbounds b[n] = 2 * a[n]
end

@testset "Launches side by side" begin
    counter = Int32[20, 0]
    @test (take_entries!(counter, 16), take_entries!(counter, 16), take_entries!(counter, 16)) === (Int32(0), Int32(16), Int32(32))
    @test counter == Int32[20, 48]

    for arch in archs
        @testset "[$(summary(arch))]" begin
            places, entries = 2^20, 700_001
            on_device(a) = on_architecture(arch, a)
            list = on_device(Int32.([mod(7n, places) + 1 for n in 1:places]))
            counter, visits = on_device(Int32[entries, 0]), on_device(zeros(Int32, places))
            a, b = on_device(collect(Float32, 1:places)), on_device(zeros(Float32, places))
            visit!, double! = _visit_listed!(device(arch), GROUP, places), _double!(device(arch), GROUP, places)

            launched = Symbol[]
            function both()
                fill!(view(counter, 2:2), Int32(0))
                launch_beside!(() -> (push!(launched, :long); visit!(visits, list, counter)), () -> (push!(launched, :others); double!(b, a)), arch, 64 * places)
                return nothing
            end

            # Every entry is visited once by whichever launch comes first, and never by both
            expected = zeros(Int32, places)
            foreach(n -> expected[mod(7n, places) + 1] += 1, 1:entries)
            both()
            @test Array(visits) == expected
            @test Array(b) == 2 .* (1:places)
            @test launched == (runs_side_by_side(arch, 64 * places) ? [:long, :others, :long] : [:others, :long])
            @test !runs_side_by_side(arch, 1000)

            # The same from a recorded graph
            if supports_graphs(arch)
                cache = GraphCache()
                foreach(_ -> execute_captured!(both, cache, arch, :both), 1:4)
                @test Array(visits) == 5 .* expected
                @test length(cache.entries) == 1
            end
        end
    end
end
