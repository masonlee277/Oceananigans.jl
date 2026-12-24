include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Dates: DateTime, Second
using Oceananigans: AbstractModel, prognostic_state, restore_prognostic_state!
using Oceananigans.Diagnostics: NaNChecker
using Oceananigans.Simulations: TimeStepWizard, stop_iteration_exceeded, stop_time_exceeded, wall_time_limit_exceeded
using Oceananigans.TimeSteppers: LastStep, continues, fields_were_written!, finish_step!, may_write_fields, tick!, update_state!

# A model that remembers: `q` is a copy of `c`, and a cell that held zero and will hold zero isn't written.
# If anybody else writes such a cell of `q`, it stays wrong for ever, unless the model forgets what is empty
mutable struct RememberingModel{A, G, K, F} <: AbstractModel{Nothing, A}
    architecture :: A
    grid :: G
    clock :: K
    c :: F
    q :: F
    empty :: Array{Bool, 3}
    last_step :: LastStep
    forgotten :: Int
end

function RememberingModel(; time = 0.0)
    grid = RectilinearGrid(CPU(), size = (4, 1, 1), extent = (1, 1, 1))
    model = RememberingModel(CPU(), grid, Clock(; time), CenterField(grid), CenterField(grid), fill(false, 4, 1, 1), LastStep(), 0)
    set!(model.c, reshape([0, 0, 1, 0], 4, 1, 1))
    return model
end

Oceananigans.fields(model::RememberingModel) = (; model.c, model.q)
Oceananigans.prognostic_fields(model::RememberingModel) = (; model.c)
Oceananigans.prognostic_state(model::RememberingModel) = (clock = prognostic_state(model.clock), q = prognostic_state(model.q))

function Oceananigans.restore_prognostic_state!(model::RememberingModel, from)
    restore_prognostic_state!(model.clock, from.clock)
    restore_prognostic_state!(model.q, from.q)
    return model
end

function Oceananigans.TimeSteppers.fields_were_written!(model::RememberingModel)
    fill!(model.empty, false)
    model.forgotten += 1
    return nothing
end

function Oceananigans.TimeSteppers.update_state!(model::RememberingModel, callbacks = []; kw...)
    for i in 1:4
        c = model.c[i, 1, 1]
        model.empty[i] && c == 0 || (model.q[i, 1, 1] = c)
        model.empty[i] = c == 0
    end
    return nothing
end

function Oceananigans.TimeSteppers.time_step!(model::RememberingModel, Δt; callbacks = ())
    continues(model.last_step, model.clock) || fields_were_written!(model)
    update_state!(model)
    tick!(model.clock, Δt)
    finish_step!(model.last_step, model.clock)
    return nothing
end

right(model) = interior(model.q) == interior(model.c)
write_into_an_empty_cell!(model::RememberingModel) = (model.q[1, 1, 1] = 7)
write_into_an_empty_cell!(sim) = write_into_an_empty_cell!(sim.model)

@testset "A model that remembers something about its fields" begin
    @testset "The clock at the end of the last step, time of type $(typeof(time))" for (time, Δt) in ((0.0, 1), (0f0, 1), (DateTime(2005, 8, 29), Second(1)))
        clock = Clock(; time)
        last_step = LastStep()
        @test !continues(last_step, clock)
        finish_step!(last_step, clock)
        @test continues(last_step, clock)
        clock.time += Δt
        @test !continues(last_step, clock)
        clock.time -= Δt
        @test continues(last_step, clock)
        clock.iteration += 1
        @test !continues(last_step, clock)
        @test !continues(nothing, clock)
        @test isnothing(finish_step!(nothing, clock))
    end

    @testset "It forgets before its first step and not in the next ones" begin
        model = RememberingModel()
        foreach(_ -> time_step!(model, 1), 1:5)
        @test model.forgotten == 1
        @test right(model)
    end

    @testset "This model notices nothing by itself" begin
        model = RememberingModel()
        time_step!(model, 1)
        write_into_an_empty_cell!(model)
        time_step!(model, 1)
        @test !right(model)      # if this were right, the tests below would show nothing
        fields_were_written!(model)
        time_step!(model, 1)
        @test right(model)
    end

    @testset "The callbacks that each simulation has only read" begin
        @test !any(may_write_fields, (stop_iteration_exceeded, stop_time_exceeded, wall_time_limit_exceeded))
        @test !may_write_fields(Callback(TimeStepWizard(cfl = 0.5)))
        @test !may_write_fields(NaNChecker(fields = (;), erroring = false))
        @test may_write_fields(Callback(write_into_an_empty_cell!))

        model = RememberingModel()
        run!(Simulation(model, Δt = 1, stop_iteration = 6, verbose = false))
        @test model.clock.iteration == 6
        @test model.forgotten == 2      # when the run begins, and before the first step
        @test right(model)
    end

    @testset "It forgets after a callback that may write" begin
        model = RememberingModel()
        simulation = Simulation(model, Δt = 1, stop_iteration = 6, verbose = false)
        add_callback!(simulation, write_into_an_empty_cell!, IterationInterval(3))
        run!(simulation)
        @test model.q[1, 1, 1] == 7     # written after step 6
        time_step!(model, 1)
        @test right(model)
        @test model.forgotten == 4      # when the run begins, before the first step, and after steps 3 and 6
    end

    @testset "It forgets between two runs" begin
        model = RememberingModel()
        simulation = Simulation(model, Δt = 1, stop_iteration = 3, verbose = false)
        run!(simulation)
        write_into_an_empty_cell!(model)
        simulation.stop_iteration = 6
        run!(simulation)
        @test right(model)
    end

    @testset "It forgets after a restart, also at the same time and iteration" for steps_in_between in (0, 2)
        model = RememberingModel()
        simulation = Simulation(model, Δt = 1, stop_iteration = 10, verbose = false)
        foreach(_ -> time_step!(simulation), 1:3)
        write_into_an_empty_cell!(model)
        state = deepcopy(prognostic_state(simulation))
        fields_were_written!(model)
        foreach(_ -> time_step!(simulation), 1:steps_in_between)
        @test steps_in_between == 0 || right(model)
        restore_prognostic_state!(simulation, state)
        @test model.q[1, 1, 1] == 7
        time_step!(simulation)
        @test right(model)
    end

    @testset "It forgets if only the model was restored" begin
        model = RememberingModel()
        foreach(_ -> time_step!(model, 1), 1:3)
        write_into_an_empty_cell!(model)
        state = deepcopy(prognostic_state(model))
        fields_were_written!(model)
        time_step!(model, 1)
        restore_prognostic_state!(model, state)
        time_step!(model, 1)
        @test right(model)
    end
end
