#####
##### What a model remembers about its fields from one time step to the next
#####

"""
$(TYPEDSIGNATURES)

Tell `model` that something other than its own time steps may have written its fields: a callback, a restart
from a file, or a user. This does nothing by default.

A model may remember something about its fields from one step to the next and leave out work because of it, for
example which lines of an array hold only zeros. Such a model extends this function and forgets it here. `run!`
calls it when it begins and when it ends, and [`time_step!`](@ref) of a `Simulation` after each callback for which
[`may_write_fields`](@ref) is true. So does a restart from a checkpoint.

Between two calls of `time_step!(model, Δt)` nobody notices that a single field was written, as in
`set!(model.tracers.c, 0)` or `parent(model.tracers.c) .= 0`. Call this function afterwards, if `model` remembers
something. Functions that are given to output writers and diagnostics must only read: nothing is forgotten after them.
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
    LastStep()

The clock at the end of the last time step. A model that remembers something about its fields asks with
`continues!(last_step, clock)` at the start of a step whether it goes on from there, and calls
[`fields_were_written!`](@ref) if it doesn't: before the first step, and after a restart. The answer is given once:
until `finish_step!(last_step, clock)` at the end of the step, no step goes on from there. So a step that ended with
an error isn't one to go on from. The clock is kept as its hash, so that this has the same type for each kind of time.
"""
mutable struct LastStep
    clock :: UInt
end

LastStep() = LastStep(0)

hash_of(clock) = hash((clock.time, clock.iteration))
finish_step!(last_step::LastStep, clock) = (last_step.clock = hash_of(clock); nothing)

function continues!(last_step::LastStep, clock)
    goes_on = last_step.clock == hash_of(clock)
    last_step.clock = 0
    return goes_on
end

# Without a record, no step is known to go on from the last one
continues!(::Nothing, clock) = false
finish_step!(::Nothing, clock) = nothing
