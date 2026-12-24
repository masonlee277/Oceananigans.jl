include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Dates: DateTime, Second
using InteractiveUtils: subtypes
using Oceananigans: AbstractModel, prognostic_state, restore_prognostic_state!
using Oceananigans.Diagnostics: NaNChecker
using Oceananigans.Models.LagrangianParticleTracking: DroguedParticleDynamics, LagrangianParticles
using Oceananigans.Simulations: TimeStepWizard, stop_iteration_exceeded, stop_time_exceeded, wall_time_limit_exceeded
using Oceananigans.TimeSteppers: LastStep, complete_fields!, continues!, fields_were_written!, finish_step!, left_something, may_write_fields, nothing_is_left!,
                                 only_steps_touch_fields, only_steps_write_fields, reads_only_clock, remembers_fields, tick!, update_state!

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

Oceananigans.TimeSteppers.remembers_fields(::RememberingModel) = true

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
    continues!(model.last_step, model) || fields_were_written!(model)
    update_state!(model)
    Δt isa Number && isnan(Δt) && error("a step that ends in the middle")
    tick!(model.clock, Δt)
    finish_step!(model.last_step, model.clock)
    return nothing
end

right(model) = interior(model.q) == interior(model.c)
write_into_an_empty_cell!(model::RememberingModel) = (model.q[1, 1, 1] = 7)
write_into_an_empty_cell!(sim) = write_into_an_empty_cell!(sim.model)

# Writes when a run ends, and never before
struct WritesAtTheEnd end
(::WritesAtTheEnd)(sim) = nothing
Oceananigans.Simulations.finalize!(::WritesAtTheEnd, sim) = write_into_an_empty_cell!(sim)

function writes_and_fails_after_step_3(sim)
    sim.model.clock.iteration == 3 || return nothing      # (each callback is also called before the first step)
    write_into_an_empty_cell!(sim)
    error("a callback that fails after it has written")
end

# A schedule that writes after step 2, and says no. The second one fails then
function writes_and_says_no(model)
    model.clock.iteration == 2 && write_into_an_empty_cell!(model)
    return false
end

writes_and_fails(model) = (writes_and_says_no(model); model.clock.iteration == 2 && error("a schedule that fails after it has written"); false)

struct ScheduleOfAUser <: Oceananigans.Utils.AbstractSchedule end
(::ScheduleOfAUser)(model) = writes_and_says_no(model)

only_asks(model) = model.clock.iteration % 2 == 0
Oceananigans.TimeSteppers.may_write_fields(::typeof(only_asks)) = false

# As a schedule or in a callback. That it doesn't write follows from this
looks_at_the_clock(model_or_simulation) = true
Oceananigans.TimeSteppers.reads_only_clock(::typeof(looks_at_the_clock)) = true

# A model that computes `q` from `c` at the start of a step, or at the end of the last one, if somebody else could read it or change `c`
mutable struct LeavingModel{A, G, K, F} <: AbstractModel{Nothing, A}
    architecture :: A
    grid :: G
    clock :: K
    c :: F
    q :: F
    last_step :: LastStep
    completed :: Int
end

function LeavingModel()
    grid = RectilinearGrid(CPU(), size = (4, 1, 1), extent = (1, 1, 1))
    return LeavingModel(CPU(), grid, Clock(time = 0.0), CenterField(grid), CenterField(grid), LastStep(), 0)
end

Oceananigans.fields(model::LeavingModel) = (; model.c, model.q)
Oceananigans.prognostic_fields(model::LeavingModel) = (; model.c)
Oceananigans.TimeSteppers.update_state!(model::LeavingModel, callbacks = []; kw...) = compute_q!(model)
compute_q!(model) = (parent(model.q) .= 2 .* parent(model.c); nothing)

# (what is missing couldn't be computed any more)
Oceananigans.TimeSteppers.fields_were_written!(model::LeavingModel) =
    left_something(model.last_step) && throw(ArgumentError("somebody wrote before what the last step has left was computed"))

function Oceananigans.TimeSteppers.complete_fields!(model::LeavingModel)
    left_something(model.last_step) || return nothing
    model.completed += 1
    compute_q!(model)
    return nothing_is_left!(model.last_step)
end

function Oceananigans.TimeSteppers.time_step!(model::LeavingModel, Δt; callbacks = ())
    goes_on = continues!(model.last_step, model)
    goes_on || complete_fields!(model)
    left_something(model.last_step) && compute_q!(model)
    Δt isa Number && isnan(Δt) && error("a step that ends in the middle")
    parent(model.c) .+= 1 .+ parent(model.q)
    tick!(model.clock, Δt)
    leaves = only_steps_touch_fields(model)
    leaves ? fill!(parent(model.q), NaN) : compute_q!(model)
    finish_step!(model.last_step, model.clock, leaves)
    return nothing
end

# What a model computes that never leaves anything
function c_after(steps; write_after = 0)
    model = LeavingModel()
    for step in 1:steps
        time_step!(model, 1.0)
        step == write_after && change_c!(model)
    end
    return Array(interior(model.c))
end

change_c!(model::LeavingModel) = (model.c[2, 1, 1] += 5; nothing)
complete(model) = interior(model.q) == 2 .* interior(model.c)

message(sim) = nothing
silent_message(sim) = nothing
Oceananigans.TimeSteppers.may_write_fields(::typeof(silent_message)) = false

# The message about callbacks that run after every step, in one run of 6 steps
function warnings_of_run(model, callback, schedule)
    simulation = Simulation(model, Δt = 1, stop_iteration = 6, verbose = false)
    add_callback!(simulation, callback, schedule; name = :told)
    logs, _ = Test.collect_test_logs(() -> run!(simulation))
    return [log.message for log in logs if occursin("may_write_fields", log.message)]
end

@testset "A model that remembers something about its fields" begin
    @testset "The clock at the end of the last step, time of type $(typeof(time))" for (time, Δt) in ((0.0, 1), (0f0, 1), (DateTime(2005, 8, 29), Second(1)))
        clock = Clock(; time)
        model = (; clock)
        last_step = LastStep()
        only_steps_write_fields(model) do
            @test !continues!(last_step, model)
            finish_step!(last_step, clock)
            @test continues!(last_step, model)
            @test !continues!(last_step, model)      # the answer is given once, until the next step has ended
            for change! in (() -> clock.time += Δt, () -> clock.iteration += 1)
                finish_step!(last_step, clock)
                change!()
                @test !continues!(last_step, model)
            end
            @test !continues!(nothing, model)
            finish_step!(last_step, clock)
        end
        @test !continues!(last_step, model)          # outside, somebody may have written the fields
        @test isnothing(finish_step!(nothing, clock))
    end

    @testset "It forgets before each step, because somebody may have written its fields" begin
        model = RememberingModel()
        for step in 1:5
            write_into_an_empty_cell!(model)
            time_step!(model, 1)
            @test right(model) && model.forgotten == step
        end
    end

    @testset "It keeps what it remembers if only its steps write" begin
        model, other = RememberingModel(), RememberingModel()
        result = only_steps_write_fields(model) do
            @test model.forgotten == 1
            foreach(_ -> time_step!(model, 1), 1:5)
            @test model.forgotten == 2      # and before the first step
            # That was said of this model only
            only_steps_write_fields(() -> time_step!(model, 1), other)
            @test model.forgotten == 3
            foreach(_ -> time_step!(other, 1), 1:2)
            @test other.forgotten == 3
            # Whoever writes nevertheless isn't noticed. If this were right, the tests below would show nothing
            time_step!(model, 1)
            write_into_an_empty_cell!(model)
            time_step!(model, 1)
            @test !right(model)
            fields_were_written!(model)
            time_step!(model, 1)
            right(model)
        end
        @test result
        write_into_an_empty_cell!(model)
        time_step!(model, 1)
        @test right(model)
        # also after an error
        @test_throws ErrorException only_steps_write_fields(() -> error("in the middle"), model)
        write_into_an_empty_cell!(model)
        time_step!(model, 1)
        @test right(model)
    end

    @testset "It forgets after a step that ended with an error" begin
        model = RememberingModel()
        only_steps_write_fields(model) do
            foreach(_ -> time_step!(model, 1.0), 1:3)
            @test_throws ErrorException time_step!(model, NaN)
            @test model.forgotten == 2
            time_step!(model, 1.0)
            @test model.forgotten == 3
            time_step!(model, 1.0)
            @test model.forgotten == 3
        end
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
        @test model.forgotten == 5      # when the run begins, before the first step, after steps 3 and 6, and before the step outside of the run
    end

    @testset "It forgets after a callback that writes when the run ends" begin
        model = RememberingModel()
        simulation = Simulation(model, Δt = 1, stop_iteration = 3, verbose = false)
        add_callback!(simulation, WritesAtTheEnd(), IterationInterval(100))      # (so nothing is forgotten after a step)
        run!(simulation)
        @test model.q[1, 1, 1] == 7
        time_step!(model, 1)
        @test right(model)
    end

    @testset "It forgets after a callback that writes and fails" begin
        model = RememberingModel()
        simulation = Simulation(model, Δt = 1, stop_iteration = 10, verbose = false)
        add_callback!(simulation, writes_and_fails_after_step_3)
        only_steps_write_fields(model) do      # as in a `run!`
            foreach(_ -> time_step!(simulation), 1:2)
            @test_throws ErrorException time_step!(simulation)
            @test model.q[1, 1, 1] == 7
            time_step!(simulation)
        end
        @test right(model)
    end

    @testset "It forgets after a schedule that a user has written: $name" for (name, schedule) in
            (("a function", writes_and_says_no), ("an object", ScheduleOfAUser()), ("one behind it", ConsecutiveIterations(ScheduleOfAUser())),
             ("one of two", OrSchedule(IterationInterval(100), ScheduleOfAUser())))
        model = RememberingModel()
        simulation = Simulation(model, Δt = 1, stop_iteration = 4, verbose = false)
        add_callback!(simulation, silent_message, schedule)
        run!(simulation)
        @test right(model)
        @test model.forgotten == 6      # when the run begins, before the first step, and after each of 4 steps
    end

    @testset "It forgets after a schedule that writes and fails" begin
        model = RememberingModel()
        simulation = Simulation(model, Δt = 1, stop_iteration = 10, verbose = false)
        add_callback!(simulation, silent_message, writes_and_fails)
        only_steps_write_fields(model) do      # as in a `run!`
            time_step!(simulation)
            @test_throws ErrorException time_step!(simulation)
            @test model.q[1, 1, 1] == 7
            time_step!(simulation)
        end
        @test right(model)
    end

    @testset "It forgets nothing after a schedule that only reads" begin
        times = SpecifiedTimes([1.5, 3.5])
        for schedule in (IterationInterval(1), TimeInterval(1), times, WallTimeInterval(1), ConsecutiveIterations(TimeInterval(2)), TimeOffset(TimeInterval(2), -1),
                         AndSchedule(IterationInterval(1), TimeInterval(2)), OrSchedule(IterationInterval(3), times), only_asks)
            model = RememberingModel()
            simulation = Simulation(model, Δt = 1, stop_iteration = 4, verbose = false)
            add_callback!(simulation, silent_message, schedule)
            run!(simulation)
            @test right(model) && model.forgotten == 2      # when the run begins, and before the first step
        end

        # Whoever adds a schedule to this package says whether it writes
        of_this_package = filter(T -> Base.moduleroot(parentmodule(T)) === Oceananigans, subtypes(Oceananigans.Utils.AbstractSchedule))
        @test length(of_this_package) ≥ 13
        @test all(T -> which(may_write_fields, (T,)) !== which(may_write_fields, (Any,)), of_this_package)
    end

    @testset "It forgets in the steps that a schedule makes itself" begin
        model, seen = RememberingModel(), Bool[]
        function writes_and_steps(model)
            model.clock.iteration == 2 || return false
            write_into_an_empty_cell!(model)
            time_step!(model, 1)
            push!(seen, right(model))
            return false
        end
        simulation = Simulation(model, Δt = 1, stop_iteration = 5, verbose = false)
        add_callback!(simulation, silent_message, writes_and_steps)
        run!(simulation)
        @test seen == [true]
        @test right(model)
    end

    @testset "Who reads only the clock doesn't write, and needn't wait for what a step has left" begin
        for (func, schedule) in ((silent_message, looks_at_the_clock), (silent_message, AndSchedule(IterationInterval(2), looks_at_the_clock)),
                                 (looks_at_the_clock, IterationInterval(1)))
            @test !may_write_fields(func) && !may_write_fields(schedule)
            model = LeavingModel()
            simulation = Simulation(model, Δt = 1.0, stop_iteration = 6, verbose = false)
            add_callback!(simulation, func, schedule)
            run!(simulation)
            @test complete(model) && interior(model.c) == c_after(6)
        end
    end

    @testset "The dynamics of particles may write, unless they are of this package" begin
        particles(; options...) = LagrangianParticles(; x = [0.5], y = [0.5], z = [0.5], options...)
        @test !may_write_fields(particles())
        @test !may_write_fields(particles(dynamics = DroguedParticleDynamics([0.5])))
        @test may_write_fields(particles(dynamics = (particles, model, Δt) -> nothing))
    end

    @testset "A callback that runs after every step and may write is reported" begin
        found = warnings_of_run(RememberingModel(), message, IterationInterval(1))
        @test length(found) == 1       # once, not six times
        @test occursin(":told", only(found))
        @test occursin("\n    Oceananigans.TimeSteppers.may_write_fields(::typeof(message)) = false\n", only(found))
        @test isempty(warnings_of_run(RememberingModel(), silent_message, IterationInterval(1)))
        @test isempty(warnings_of_run(RememberingModel(), message, IterationInterval(2)))

        # Most models remember nothing, and nobody who runs one hears of this
        @test !remembers_fields(NonhydrostaticModel(RectilinearGrid(CPU(), size = (1, 1, 1), extent = (1, 1, 1))))
        @test isempty(warnings_of_run(NonhydrostaticModel(RectilinearGrid(CPU(), size = (1, 1, 1), extent = (1, 1, 1))), message, IterationInterval(1)))
    end

    @testset "A run until a stop time, with a callback that reads and one that writes" begin
        # What a run has to give is known from one whose model forgets after every step
        results = map((true, false)) do always_forgets
            model = RememberingModel()
            simulation = Simulation(model, Δt = 0.5, stop_time = 5, verbose = false)
            seen = Float64[]
            reads(sim) = push!(seen, sum(sim.model.q))
            add_callback!(simulation, silent_message)
            add_callback!(simulation, reads, IterationInterval(5))
            add_callback!(simulation, sim -> (sim.model.c[1 + sim.model.clock.iteration ÷ 3 % 4, 1, 1] = sim.model.clock.iteration % 2;
                                              write_into_an_empty_cell!(sim)), IterationInterval(3))
            always_forgets && add_callback!(simulation, sim -> fields_were_written!(sim.model), IterationInterval(1))
            run!(simulation)
            (; model.forgotten, seen, q = Array(interior(model.q)), time = model.clock.time, iteration = model.clock.iteration)
        end
        reference, result = results
        @test result.time == 5 && result.iteration == 10
        @test (result.q, result.seen) == (reference.q, reference.seen)
        # When the run begins, before the first step, after steps 3, 6 and 9, and after 5 and 10, because nobody said that `reads` only reads
        @test result.forgotten == 7
        @test reference.forgotten > result.forgotten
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
        only_steps_write_fields(model) do      # as in a callback of a `run!`
            update_state!(model)      # from here on the model remembers again which cells are empty, at the time of the state
            foreach(_ -> time_step!(simulation), 1:steps_in_between)
            @test right(model) && any(model.empty)
            restore_prognostic_state!(simulation, state)
            @test model.q[1, 1, 1] == 7
            time_step!(simulation)
        end
        @test right(model)
    end

    @testset "It forgets if only the model was restored" begin
        model = RememberingModel()
        foreach(_ -> time_step!(model, 1), 1:3)
        write_into_an_empty_cell!(model)
        state = deepcopy(prognostic_state(model))
        only_steps_write_fields(model) do
            time_step!(model, 1)
            restore_prognostic_state!(model, state)
            time_step!(model, 1)
        end
        @test right(model)
    end

    @testset "What a step leaves to the next one is computed before anybody else reads or writes" begin
        model = LeavingModel()
        foreach(_ -> time_step!(model, 1.0), 1:3)
        @test complete(model) && model.completed == 0      # outside, a step leaves nothing
        only_steps_write_fields(model) do                  # nor where nobody has said that nobody reads
            time_step!(model, 1.0)
            @test complete(model)
        end
        @test model.completed == 0

        # Only at the end, also if it is an error
        model = LeavingModel()
        only_steps_write_fields(model; nobody_reads = true) do
            foreach(_ -> time_step!(model, 1.0), 1:3)
            @test !complete(model)
        end
        @test complete(model) && model.completed == 1
        @test interior(model.c) == c_after(3)
        @test_throws ErrorException only_steps_write_fields(() -> (time_step!(model, 1.0); error("in the middle")), model; nobody_reads = true)
        @test complete(model) && interior(model.c) == c_after(4)

        # Inside of itself, and after a step that ended with an error
        only_steps_write_fields(model; nobody_reads = true) do
            time_step!(model, 1.0)
            only_steps_write_fields(() -> (@test complete(model); time_step!(model, 1.0); @test complete(model)), model)
            only_steps_write_fields(() -> time_step!(model, 1.0), model; nobody_reads = true)
            @test complete(model)
            time_step!(model, 1.0)
            @test_throws ErrorException time_step!(model, NaN)
            time_step!(model, 1.0)
        end
        @test complete(model) && interior(model.c) == c_after(9)
    end

    @testset "A run computes what a step has left before callbacks, output and diagnostics" begin
        @test all(reads_only_clock, (stop_iteration_exceeded, stop_time_exceeded, wall_time_limit_exceeded))
        @test !reads_only_clock(NaNChecker(fields = (;), erroring = false)) && !reads_only_clock(Callback(TimeStepWizard(cfl = 0.5)))

        run_steps(steps, prepare! = sim -> nothing) = (model = LeavingModel(); sim = Simulation(model, Δt = 1.0, stop_iteration = steps, verbose = false); prepare!(sim); run!(sim); model)
        model = run_steps(6)
        @test complete(model) && model.completed == 1 && interior(model.c) == c_after(6)

        seen = Bool[]
        see(model::LeavingModel) = push!(seen, complete(model))
        see(sim) = see(sim.model)
        model = run_steps(6, sim -> add_callback!(sim, see, IterationInterval(2)))
        @test all(seen) && length(seen) == 4      # (the first one before the first step)
        @test model.completed == 3 && interior(model.c) == c_after(6)

        # A schedule may read, too, also inside of another one
        looks(model) = (see(model); false)
        for schedule in (looks, AndSchedule(IterationInterval(1), looks), OrSchedule(looks, IterationInterval(100)))
            @test !reads_only_clock(schedule)
            empty!(seen)
            model = run_steps(6, sim -> add_callback!(sim, silent_message, schedule))
            @test all(seen) && length(seen) ≥ 6 && interior(model.c) == c_after(6)
        end
        @test all(reads_only_clock, (IterationInterval(2), TimeInterval(2), AndSchedule(IterationInterval(2), TimeInterval(3))))
        @test !reads_only_clock(ConsecutiveIterations(TimeInterval(2)))      # (it holds another one, which nobody asks)

        writes_after_2(sim) = sim.model.clock.iteration == 2 && change_c!(sim.model)
        @test interior(run_steps(6, sim -> add_callback!(sim, writes_after_2)).c) == c_after(6; write_after = 2)

        # A callback that writes and makes a step itself, which leaves nothing
        model = LeavingModel()
        steps_itself(sim) = sim.model.clock.iteration == 2 && (change_c!(sim.model); time_step!(sim.model, 1.0); @test(complete(sim.model)); nothing)
        sim = Simulation(model, Δt = 1.0, stop_iteration = 6, verbose = false)
        add_callback!(sim, steps_itself)
        run!(sim)
        @test model.clock.iteration == 6 && interior(model.c) == c_after(6; write_after = 2)
    end
end
