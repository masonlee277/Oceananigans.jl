#####
##### What a model remembers about its fields from one time step to the next
#####

"""
$(TYPEDSIGNATURES)

Tell `model` that something other than its own time steps may have written its fields: a callback, a restart
from a file, or a user. This does nothing by default.

A model may remember something about its fields from one stage to the next and leave out work because of it, for
example which lines of an array hold only zeros. Such a model extends this function and forgets it here. A step
begins with it, because somebody may have written into a field since the last one, unless
[`only_steps_write_fields`](@ref) says that nobody has. There, as in a `run!`, it is called after each callback for
which [`may_write_fields`](@ref) is true, and after a restart from a checkpoint. Functions that are given to output
writers and diagnostics must only read: nothing is forgotten after them.
"""
fields_were_written!(model) = nothing
fields_were_written!(words::LineWords) = (fill!(words.array, ANYTHING); nothing)
fields_were_written!(lines::EmptyLines) = fields_were_written!(lines.words)

"""
$(TYPEDSIGNATURES)

Whether `model` remembers something that [`fields_were_written!`](@ref) makes it forget.
"""
remembers_fields(model) = false
remembers_fields(::Union{LineWords, EmptyLines}) = true

"""
$(TYPEDSIGNATURES)

Return `false` if a callback that calls `func` only reads the fields of a model. Nobody has to say so: without a
method for `func` it may write them, the results are right, and a model that remembers something about its fields
forgets it after the callback. If that happens after every step, one line keeps the gain, here for a message about
the progress of a run:

```julia
progress(simulation) = @info string("Iteration ", iteration(simulation))

Oceananigans.TimeSteppers.may_write_fields(::typeof(progress)) = false
```
"""
may_write_fields(func) = true

"""
$(TYPEDSIGNATURES)

Compute what the last time step of `model` has left to the next one. This does nothing by default.

A model may leave fields that it computes from others to the start of its next step, which reads the same numbers anyway,
and extends this function to compute them earlier. It leaves something only inside of [`only_steps_write_fields`](@ref).
There, whoever reads or writes a field between two steps calls this first. A `run!` does so before diagnostics, output
writers and all callbacks but those for which [`reads_only_clock`](@ref) is true.
"""
complete_fields!(model) = nothing

"""
$(TYPEDSIGNATURES)

Return `true` if a callback that calls `func` reads nothing of a model but its clock, and writes nothing.
"""
reads_only_clock(func) = false

const ONLY_STEPS_WRITE = :oceananigans_only_steps_write_fields

"""
$(TYPEDSIGNATURES)

Call `f()`, in which nobody but the time steps of `model` writes its fields, and return its result. A model that remembers
something about its fields then does so from one step to the next, and may leave a part of a step to the next one, which
takes less time. `run!` steps like this, as it knows who is called in between. A loop of one's own can do so, too:

```julia
Oceananigans.TimeSteppers.only_steps_write_fields(model) do
    for step in 1:1000
        time_step!(model, Δt)
    end
end
```

Whoever reads or writes a field inside of `f` nevertheless, calls [`complete_fields!`](@ref) before, and after writing
[`fields_were_written!`](@ref). When `f` has ended, all fields are complete.
"""
function only_steps_write_fields(f, model)
    complete_fields!(model)          # if this is called inside of itself
    fields_were_written!(model)      # before the first of these steps
    try
        return task_local_storage(f, ONLY_STEPS_WRITE, model)
    finally
        complete_fields!(model)
    end
end

# Call `f()`, in which anybody may write, also inside of `only_steps_write_fields`
anybody_may_write_fields(f) = task_local_storage(f, ONLY_STEPS_WRITE, nothing)

only_steps_write_fields(model) = get(task_local_storage(), ONLY_STEPS_WRITE, nothing) === model

"""
    LastStep()

The clock at the end of the last time step, and whether that step has left something to the next one. A model that remembers something about its fields asks with
`continues!(last_step, model)` at the start of a step whether it goes on from there and nobody has written its fields
since, and calls [`fields_were_written!`](@ref) otherwise. The answer is given once:
until `finish_step!(last_step, clock)` at the end of the step, no step goes on from there. So a step that ended with
an error isn't one to go on from. The clock is kept as its hash, so that this has the same type for each kind of time.

A step that leaves something to the next one ends with `finish_step!(last_step, clock, true)`, and `left_something(last_step)`
is true until a later step ends or `nothing_is_left!(last_step)` says that somebody has computed it (see [`complete_fields!`](@ref)).
"""
mutable struct LastStep
    clock :: UInt
    left_something :: Bool
end

LastStep() = LastStep(0, false)

hash_of(clock) = hash((clock.time, clock.iteration))

function finish_step!(last_step::LastStep, clock, left_something = false)
    last_step.clock = hash_of(clock)
    last_step.left_something = left_something
    return nothing
end

left_something(last_step::LastStep) = last_step.left_something
nothing_is_left!(last_step::LastStep) = (last_step.left_something = false; nothing)

function continues!(last_step::LastStep, model)
    goes_on = last_step.clock == hash_of(model.clock)
    last_step.clock = 0
    return goes_on && only_steps_write_fields(model)
end

# Without a record, no step is known to go on from the last one
continues!(::Nothing, model) = false
finish_step!(::Nothing, clock, left_something = false) = nothing
left_something(::Nothing) = false
