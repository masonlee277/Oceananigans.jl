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

const ONLY_STEPS_WRITE = :oceananigans_only_steps_write_fields

"""
$(TYPEDSIGNATURES)

Call `f()`, in which nobody but the time steps of `model` writes its fields, and return its result. A model that remembers
something about its fields then does so from one step to the next, which takes less time. `run!` steps like this, as it knows
who is called in between. A loop of one's own can do so, too:

```julia
Oceananigans.TimeSteppers.only_steps_write_fields(model) do
    for step in 1:1000
        time_step!(model, Δt)
    end
end
```

Whoever writes into a field inside of `f` nevertheless, calls [`fields_were_written!`](@ref) afterwards. So does a callback
of a `run!` that writes into a field and then calls `time_step!(model, Δt)` itself: the run tells the model only when the
callback has ended.
"""
function only_steps_write_fields(f, model)
    fields_were_written!(model)      # before the first of these steps
    return task_local_storage(f, ONLY_STEPS_WRITE, model)
end

only_steps_write_fields(model) = get(task_local_storage(), ONLY_STEPS_WRITE, nothing) === model

"""
    LastStep()

The clock at the end of the last time step. A model that remembers something about its fields asks with
`continues!(last_step, model)` at the start of a step whether it goes on from there and nobody has written its fields
since, and calls [`fields_were_written!`](@ref) otherwise. The answer is given once:
until `finish_step!(last_step, clock)` at the end of the step, no step goes on from there. So a step that ended with
an error isn't one to go on from. The clock is kept as its hash, so that this has the same type for each kind of time.
"""
mutable struct LastStep
    clock :: UInt
end

LastStep() = LastStep(0)

hash_of(clock) = hash((clock.time, clock.iteration))
finish_step!(last_step::LastStep, clock) = (last_step.clock = hash_of(clock); nothing)

function continues!(last_step::LastStep, model)
    goes_on = last_step.clock == hash_of(model.clock)
    last_step.clock = 0
    return goes_on && only_steps_write_fields(model)
end

# Without a record, no step is known to go on from the last one
continues!(::Nothing, model) = false
finish_step!(::Nothing, clock) = nothing
