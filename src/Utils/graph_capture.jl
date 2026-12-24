#####
##### Device graph capture
#####

"""
$(TYPEDSIGNATURES)

Return `true` if `arch` supports recording and replaying device graphs via
[`execute_captured!`](@ref), and `false` otherwise.

```jldoctest
using Oceananigans
using Oceananigans.Utils: supports_graphs

supports_graphs(CPU())

# output
false
```
"""
supports_graphs(arch) = false

is_capturing_graph(arch) = false
graph_handle_type(arch) = Nothing
capture_graph(arch, f) = nothing
update_graph(arch, handle, f) = capture_graph(arch, f)
function launch_graph end

# Return the graph that `capture` records from `f`, or `nothing` if the device cannot capture the work of `f`.
# Errors of `f` that are not capture errors are thrown, also if `capture` swallows them.
function record_graph(f, capture, is_capture_error)
    failure = Ref{Any}(nothing)
    body() = try
        f()
        nothing
    catch err
        failure[] = err
        rethrow()
    end
    graph = try
        capture(body)
    catch err
        isnothing(failure[]) && !is_capture_error(err) && rethrow()
        nothing
    end
    isnothing(failure[]) && return graph
    is_capture_error(failure[]) && return nothing
    throw(failure[])
end

# For each graph in which launches wait only for those that they need: how many operations and edges it has, and the
# operations whose memory isn't known, which wait for all others. Only of the last graphs
const GRAPH_REPORTS = Any[]
report_graph!(report) = (length(GRAPH_REPORTS) >= 16 && popfirst!(GRAPH_REPORTS); push!(GRAPH_REPORTS, report); nothing)

const GRAPH_CACHE_EPOCH = Threads.Atomic{Int}(0)
const GRAPH_CAPTURE_SUSPENSION_DEPTH = Threads.Atomic{Int}(0)

"""
$(TYPEDSIGNATURES)

Increment the global graph cache invalidation epoch so every [`GraphCache`](@ref)
discards previously recorded graphs on its next call to [`execute_captured!`](@ref).

```jldoctest
using Oceananigans.Utils: GraphCache, invalidate_graph_caches!

cache = GraphCache(4)
epoch_before = cache.epoch
invalidate_graph_caches!()
empty!(cache)
cache.epoch - epoch_before

# output
1
```
"""
function invalidate_graph_caches!()
    Threads.atomic_add!(GRAPH_CACHE_EPOCH, 1)
    return nothing
end

"""
$(TYPEDSIGNATURES)

Execute `f()` with device graph capture and replay suspended, running every
[`execute_captured!`](@ref) call eagerly without mutating cache state.

```jldoctest
using Oceananigans.Utils: without_graph_capture

without_graph_capture() do
    42
end

# output
42
```
"""
function without_graph_capture(f::F) where F
    Threads.atomic_add!(GRAPH_CAPTURE_SUSPENSION_DEPTH, 1)
    try
        return f()
    finally
        Threads.atomic_sub!(GRAPH_CAPTURE_SUSPENSION_DEPTH, 1)
    end
end

@inline graph_capture_suspended() = GRAPH_CAPTURE_SUSPENSION_DEPTH[] > 0
@inline graph_cache_epoch() = GRAPH_CACHE_EPOCH[]

struct CachedGraph{F, K, H}
    key :: K
    handle :: H
    work :: F
end

struct GraphKey{F, K}
    key :: K
end

"""
$(SIGNATURES)

Bounded cache of recorded device graphs holding at most `capacity` entries,
for use with [`execute_captured!`](@ref).

```jldoctest
using Oceananigans.Utils: GraphCache

cache = GraphCache(4)

# output
GraphCache(0/4)
```
"""
mutable struct GraphCache
    entries :: Vector{Any}
    seen :: Vector{Any}
    uncapturable :: Vector{Any}
    capacity :: Int
    epoch :: Int

    function GraphCache(capacity::Int = 8)
        capacity > 0 || throw(ArgumentError("GraphCache capacity must be positive, got $capacity"))
        return new(Any[], Any[], Any[], capacity, graph_cache_epoch())
    end
end

Adapt.adapt_structure(to, ::GraphCache) = nothing
Base.length(cache::GraphCache) = length(cache.entries)

function Base.empty!(cache::GraphCache)
    empty!(cache.entries)
    empty!(cache.seen)
    empty!(cache.uncapturable)
    cache.epoch = graph_cache_epoch()
    return cache
end

Base.summary(cache::GraphCache) = "GraphCache($(length(cache))/$(cache.capacity))"
Base.show(io::IO, cache::GraphCache) = print(io, summary(cache))

function find_key_index(list::Vector{Any}, ::Type{T}, key) where T
    @inbounds for i in eachindex(list)
        item = list[i]
        if item isa T && item.key === key
            return i
        end
    end
    return 0
end

function promote_to_back!(entries::Vector{Any}, index::Int)
    n = length(entries)
    index == n && return nothing
    @inbounds begin
        entry = entries[index]
        for j in index:(n - 1)
            entries[j] = entries[j + 1]
        end
        entries[n] = entry
    end
    return nothing
end

function remember_key!(keys::Vector{Any}, item, capacity::Int)
    length(keys) >= capacity && popfirst!(keys)
    push!(keys, item)
    return nothing
end

"""
$(SIGNATURES)

Execute `f()`, recording and replaying its device work through a cached graph in
`cache` on architectures where [`supports_graphs`](@ref) is `true`, and running `f()`
eagerly otherwise.

Entries in `cache` are matched by `(typeof(f), key)` under `===`. A key executes
eagerly on its first call and is recorded on its second call (two-hit admission),
so one-shot keys do not churn the cache. When `cache` is full, the least-recently-used
handle is updated in place once recording succeeds; failed captures leave existing
entries intact and are remembered so subsequent calls run eagerly without re-attempting
capture. `f` must only enqueue device work on the calling task's stream without host
synchronizations or device allocations, and any change to scalar kernel arguments or
array buffers must produce a distinct `key`.

```jldoctest
using Oceananigans
using Oceananigans.Utils: GraphCache, execute_captured!

cache = GraphCache(4)
counter = Ref(0)
execute_captured!(cache, CPU(), :demo) do
    counter[] += 1
end
counter[]

# output
1
```
"""
function execute_captured!(f::F, cache::GraphCache, arch, key::K = f) where {F, K}
    (supports_graphs(arch) && !is_capturing_graph(arch) && !graph_capture_suspended()) || return (f(); nothing)

    cache.epoch != graph_cache_epoch() && empty!(cache)

    entries = cache.entries
    H = graph_handle_type(arch)
    E = CachedGraph{F, K, H}

    hit_index = find_key_index(entries, E, key)
    if hit_index > 0
        entry = @inbounds entries[hit_index]::E
        promote_to_back!(entries, hit_index)
        launch_graph(arch, entry.handle)
        return nothing
    end

    GK = GraphKey{F, K}
    find_key_index(cache.uncapturable, GK, key) > 0 && return (f(); nothing)

    # Execute eagerly first so kernels compile and this call's work advances once.
    f()

    seen_index = find_key_index(cache.seen, GK, key)
    if seen_index == 0
        remember_key!(cache.seen, GK(key), cache.capacity)
        return nothing
    end

    deleteat!(cache.seen, seen_index)

    if length(entries) >= cache.capacity
        victim = first(entries)
        handle = update_graph(arch, victim.handle, f)
        if !isnothing(handle)
            popfirst!(entries)
            push!(entries, E(key, handle, f))
        else
            remember_key!(cache.uncapturable, GK(key), cache.capacity)
        end
    else
        handle = capture_graph(arch, f)
        if !isnothing(handle)
            push!(entries, E(key, handle, f))
        else
            remember_key!(cache.uncapturable, GK(key), cache.capacity)
        end
    end

    return nothing
end
