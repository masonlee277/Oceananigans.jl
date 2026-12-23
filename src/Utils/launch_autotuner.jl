#####
##### Opt-in GPU kernel launch autotuner and portable cache
#####

const AutotuneKey = Tuple{String, String, String, Vector{Int}}
const AutotuneMeasurement = @NamedTuple{default_workgroup::Tuple{Int, Int}, default_microseconds::Float64,
                                        tuned_microseconds::Float64, registers::Int, candidates_tested::Int}

struct TunedLaunchConfig
    workgroup_x :: Int
    workgroup_y :: Int
    maxregs :: Int
    min_blocks :: Int
end

mutable struct LaunchAutotunerConfig
    candidates_2d :: Vector{Tuple{Int, Int}}
    candidates_1d :: Vector{Int}
    maxregs_candidates :: Vector{Int}
    min_blocks_candidates :: Vector{Int}
    maxregs_register_threshold :: Int
    warmup_launches :: Int
    timed_launches :: Int
end

function LaunchAutotunerConfig()
    return LaunchAutotunerConfig(
        [(16, 16), (32, 4), (32, 8), (64, 4), (128, 2), (256, 1), (32, 16)],
        [32, 64, 128, 256, 512],
        [64, 80, 96, 128],
        [2],
        64,
        2,
        7)
end

"""
    autotuner_config

Mutable configuration for `:tune` mode candidate workgroups, register caps, minimum blocks
per multiprocessor, and per-candidate launch counts.
"""
const autotuner_config = LaunchAutotunerConfig()

const AUTOTUNE_MODE = Ref{Symbol}(:off)
const AUTOTUNE_CACHE = Dict{AutotuneKey, TunedLaunchConfig}()
const AUTOTUNE_MEASUREMENTS = Dict{AutotuneKey, AutotuneMeasurement}()
const AUTOTUNE_CACHE_EPOCH = Ref{Int}(0)
const AUTOTUNE_LOCK = ReentrantLock()

"""
$(TYPEDSIGNATURES)

Return the current GPU launch autotuner mode (`:off`, `:replay`, or `:tune`).

```jldoctest
julia> using Oceananigans.Utils: autotune_mode

julia> autotune_mode()
:off
```
"""
autotune_mode() = AUTOTUNE_MODE[]

"""
$(TYPEDSIGNATURES)

Set the GPU launch autotuner mode to `:off`, `:replay`, or `:tune`.

```jldoctest
julia> using Oceananigans.Utils: set_autotune_mode!

julia> set_autotune_mode!(:replay)
:replay

julia> set_autotune_mode!(:off)
:off
```
"""
function set_autotune_mode!(mode::Symbol)
    mode in (:off, :replay, :tune) ||
        throw(ArgumentError("Autotune mode must be :off, :replay, or :tune; got $(repr(mode))"))
    Base.@lock AUTOTUNE_LOCK begin
        if AUTOTUNE_MODE[] !== mode
            AUTOTUNE_MODE[] = mode
            AUTOTUNE_CACHE_EPOCH[] += 1
        end
    end
    return mode
end

"""
$(TYPEDSIGNATURES)

Return a copy of the in-memory launch autotuner cache mapping `(gpu_name, compute_capability, kernel_key, worksize)`
to `TunedLaunchConfig`.
"""
autotune_cache() = Base.@lock AUTOTUNE_LOCK copy(AUTOTUNE_CACHE)

"""
$(TYPEDSIGNATURES)

Return a copy of per-kernel timing measurements recorded during `:tune` mode.
"""
autotune_measurements() = Base.@lock AUTOTUNE_LOCK copy(AUTOTUNE_MEASUREMENTS)

"""
$(TYPEDSIGNATURES)

Clear all entries and timing measurements from the in-memory launch autotuner cache.
"""
function clear_autotune_cache!()
    Base.@lock AUTOTUNE_LOCK begin
        empty!(AUTOTUNE_CACHE)
        empty!(AUTOTUNE_MEASUREMENTS)
        AUTOTUNE_CACHE_EPOCH[] += 1
    end
    return nothing
end

function fnv1a_bytes(state::UInt64, text::AbstractString)
    for byte in codeunits(text)
        state = (state ⊻ UInt64(byte)) * 0x00000100000001b3
    end
    return state
end

function canonical_type_hash(@nospecialize(value), state::UInt64 = 0xcbf29ce484222325)
    if value isa DataType
        state = fnv1a_bytes(state, string(parentmodule(value), ".", nameof(value)))
        for parameter in value.parameters
            state = canonical_type_hash(parameter, state ⊻ 0x9e3779b97f4a7c15)
        end
        return state
    elseif value isa UnionAll
        return canonical_type_hash(value.body, fnv1a_bytes(state, "UnionAll"))
    elseif value isa Union
        state = fnv1a_bytes(state, "Union")
        return canonical_type_hash(value.b, canonical_type_hash(value.a, state))
    elseif value isa Tuple
        for item in value
            state = canonical_type_hash(item, state ⊻ 0x517cc1b727220a95)
        end
        return state
    end
    return fnv1a_bytes(state, repr(value))
end

function kernel_autotune_key(@nospecialize(kernel!), @nospecialize(grid),
                             @nospecialize(kernel_arguments::Tuple);
                             always_inline::Bool = true,
                             fastmath::Bool = false)
    base_name = kernel! isa Function ? string(parentmodule(kernel!), ".", nameof(kernel!)) :
                                       string(parentmodule(typeof(kernel!)), ".", nameof(typeof(kernel!)))
    precision_tag = eltype(grid) === Any ? "" : string("::", nameof(eltype(grid)))
    state = UInt64(0xcbf29ce484222325)
    for argument in kernel_arguments
        state = canonical_type_hash(Core.Typeof(argument), state ⊻ 0x517cc1b727220a95)
    end
    signature_hex = string(state; base = 16, pad = 16)
    return string(base_name, precision_tag,
                  "[ai=", Int(always_inline), ",fm=", Int(fastmath), ",sig=", signature_hex, "]")
end

@inline autotune_worksize_tuple(worksize::StaticSize) = NDIteration.extents(NDIteration.get(worksize))
@inline autotune_worksize_tuple(worksize::IndexMap) = (length(worksize),)
@inline autotune_worksize_tuple(worksize::AbstractArray) = (length(worksize),)

function valid_workgroup_candidates(worksize::Tuple, default_workgroup::Tuple,
                                    maximum_threads::Int, maximum_x::Int, maximum_y::Int,
                                    candidates_2d::AbstractVector{Tuple{Int, Int}},
                                    candidates_1d::AbstractVector{Int})
    if length(worksize) == 1
        limit = min(maximum_threads, maximum_x, worksize[1])
        valid = Tuple{Int}[(default_workgroup[1],)]
        for threads_x in candidates_1d
            if 1 <= threads_x <= limit && !((threads_x,) in valid)
                push!(valid, (threads_x,))
            end
        end
        return valid
    end

    worksize_x = worksize[1]
    worksize_y = worksize[2]
    default_pair = (default_workgroup[1], default_workgroup[2])
    valid = Tuple{Int, Int}[default_pair]
    (worksize_x == 1 && worksize_y == 1) && return valid

    pool = if worksize_x == 1
        [(1, threads_y) for threads_y in candidates_1d]
    elseif worksize_y == 1
        [(threads_x, 1) for threads_x in candidates_1d]
    else
        Tuple{Int, Int}[candidates_2d...]
    end

    # Include strip-matched shapes for narrow halo slabs such as (5, 128, 64) and small domains.
    if 1 < worksize_x < 16 && worksize_y >= 16
        for threads_y in (16, 32, 64)
            push!(pool, (worksize_x, threads_y))
        end
    elseif 1 < worksize_y < 16 && worksize_x >= 16
        for threads_x in (16, 32, 64)
            push!(pool, (threads_x, worksize_y))
        end
    elseif 1 < worksize_x < 16 && 1 < worksize_y < 16
        push!(pool, (worksize_x, worksize_y))
    end

    limit_x = min(maximum_x, worksize_x)
    limit_y = min(maximum_y, worksize_y)
    for candidate in pool
        threads_x, threads_y = candidate
        if 1 <= threads_x <= limit_x &&
           1 <= threads_y <= limit_y &&
           threads_x * threads_y <= maximum_threads &&
           !(candidate in valid)
            push!(valid, candidate)
        end
    end
    return valid
end

function escape_toml_string(value::AbstractString)
    io = IOBuffer()
    write(io, '"')
    for character in value
        if character == '\\'
            write(io, "\\\\")
        elseif character == '"'
            write(io, "\\\"")
        elseif character == '\n'
            write(io, "\\n")
        elseif character == '\r'
            write(io, "\\r")
        elseif character == '\t'
            write(io, "\\t")
        else
            write(io, character)
        end
    end
    write(io, '"')
    return String(take!(io))
end

function strip_toml_comment(raw_line::AbstractString)
    in_double = false
    in_single = false
    escaped = false
    for index in eachindex(raw_line)
        character = raw_line[index]
        if escaped
            escaped = false
        elseif in_double
            if character == '\\'
                escaped = true
            elseif character == '"'
                in_double = false
            end
        elseif in_single
            character == '\'' && (in_single = false)
        else
            if character == '"'
                in_double = true
            elseif character == '\''
                in_single = true
            elseif character == '#'
                return strip(SubString(raw_line, firstindex(raw_line), prevind(raw_line, index)))
            end
        end
    end
    return strip(raw_line)
end

function parse_toml_string(raw::AbstractString)
    text = strip(raw)
    if length(text) >= 2 && first(text) == '"' && last(text) == '"'
        escaped = false
        index = nextind(text, firstindex(text))
        stop_index = lastindex(text)
        while index < stop_index
            character = text[index]
            if escaped
                escaped = false
            elseif character == '\\'
                escaped = true
            elseif character == '"'
                throw(ArgumentError("Unexpected unescaped quote in TOML string $(repr(raw))"))
            end
            index = nextind(text, index)
        end
        escaped && throw(ArgumentError("Unterminated escape sequence in TOML string $(repr(raw))"))
        return unescape_string(text[2:prevind(text, end)])
    elseif length(text) >= 2 && first(text) == '\'' && last(text) == '\''
        inner = SubString(text, nextind(text, firstindex(text)), prevind(text, lastindex(text)))
        occursin('\'', inner) && throw(ArgumentError("Unexpected single quote in literal TOML string $(repr(raw))"))
        return String(inner)
    end
    throw(ArgumentError("Expected quoted TOML string, got $(repr(raw))"))
end

function parse_toml_worksize(raw::AbstractString)
    text = strip(raw)
    (length(text) >= 2 && first(text) == '[' && last(text) == ']') ||
        throw(ArgumentError("Expected integer array for worksize, got $(repr(raw))"))
    inner = strip(text[2:prevind(text, end)])
    isempty(inner) && throw(ArgumentError("Autotune cache worksize must be non-empty"))
    dimensions = [parse(Int, strip(part)) for part in split(inner, ',')]
    all(>(0), dimensions) || throw(ArgumentError("Autotune cache worksize entries must be positive integers"))
    return dimensions
end

"""
$(TYPEDSIGNATURES)

Save the in-memory GPU launch autotuner cache to a portable TOML file at `path`.
"""
function save_autotune_cache(path::AbstractString)
    mkpath(dirname(abspath(path)))
    entries = Base.@lock AUTOTUNE_LOCK sort!(collect(AUTOTUNE_CACHE); by = first)
    open(path, "w") do io
        println(io, "version = 1")
        for ((gpu_name, compute_capability, kernel_key, worksize), config) in entries
            println(io)
            println(io, "[[entries]]")
            println(io, "gpu_name = ", escape_toml_string(gpu_name))
            println(io, "compute_capability = ", escape_toml_string(compute_capability))
            println(io, "kernel_key = ", escape_toml_string(kernel_key))
            println(io, "worksize = [", join(worksize, ", "), "]")
            println(io, "workgroup_x = ", config.workgroup_x)
            println(io, "workgroup_y = ", config.workgroup_y)
            println(io, "maxregs = ", config.maxregs)
            println(io, "min_blocks = ", config.min_blocks)
        end
    end
    return String(path)
end

"""
$(TYPEDSIGNATURES)

Load GPU launch autotuner entries from a TOML file at `path` into the in-memory cache and
return the number of loaded entries. Setting `ENV["OCEANANIGANS_AUTOTUNE_CACHE"]` loads
the specified file and activates `:replay` mode automatically at package initialization.
"""
function load_autotune_cache!(path::AbstractString)
    parsed = Dict{AutotuneKey, TunedLaunchConfig}()
    fields = Dict{String, String}()
    in_entry = false

    function commit_entry!()
        for required in ("gpu_name", "compute_capability", "kernel_key", "worksize", "workgroup_x", "workgroup_y")
            haskey(fields, required) || throw(ArgumentError("Autotune cache entry is missing required key \"$required\""))
        end
        dimensions = parse_toml_worksize(fields["worksize"])
        workgroup_x = parse(Int, fields["workgroup_x"])
        workgroup_y = parse(Int, fields["workgroup_y"])
        maxregs = parse(Int, Base.get(fields, "maxregs", "0"))
        min_blocks = parse(Int, Base.get(fields, "min_blocks", "0"))
        (workgroup_x > 0 && workgroup_y >= 0 && maxregs >= 0 && min_blocks >= 0 &&
         (length(dimensions) == 1) == (workgroup_y == 0)) ||
            throw(ArgumentError("Autotune cache launch parameters are invalid for worksize $dimensions"))
        key = (parse_toml_string(fields["gpu_name"]),
               parse_toml_string(fields["compute_capability"]),
               parse_toml_string(fields["kernel_key"]),
               dimensions)
        parsed[key] = TunedLaunchConfig(workgroup_x, workgroup_y, maxregs, min_blocks)
        empty!(fields)
        return nothing
    end

    for raw_line in eachline(path)
        line = strip_toml_comment(raw_line)
        isempty(line) && continue
        if line == "[[entries]]"
            in_entry && commit_entry!()
            in_entry = true
            continue
        end
        occursin('=', line) || throw(ArgumentError("Invalid line in autotune cache file: $(repr(line))"))
        key_part, value_part = split(line, '='; limit = 2)
        key_name = String(strip(key_part))
        value_text = String(strip(value_part))
        if !in_entry
            if key_name == "version" && parse(Int, value_text) != 1
                throw(ArgumentError("Unsupported autotune cache version $value_text"))
            end
            continue
        end
        fields[key_name] = value_text
    end
    in_entry && commit_entry!()

    Base.@lock AUTOTUNE_LOCK begin
        for key in keys(parsed)
            delete!(AUTOTUNE_MEASUREMENTS, key)
        end
        merge!(AUTOTUNE_CACHE, parsed)
        AUTOTUNE_CACHE_EPOCH[] += 1
    end
    return length(parsed)
end

@noinline function autotune_or_replay_launch!(@nospecialize(arch), @nospecialize(grid),
                                              @nospecialize(kernel!), @nospecialize(loop!),
                                              @nospecialize(worksize), @nospecialize(kernel_args::Tuple))
    loop!(Architectures.convert_to_device(arch, kernel_args)...; ndrange = launch_ndrange(loop!, worksize))
    return nothing
end

function __init__()
    # Redefining a function recompiles its callers, which packages can't do while they are precompiled
    precompiling = ccall(:jl_generating_output, Cint, ()) == 1
    if !precompiling && switched_off("F64")
        @eval @inline atomic_increment!(counter, n=1) = @inbounds @atomic counter[1] += convert(eltype(counter), n)
    end

    cache_path = Base.get(ENV, "OCEANANIGANS_AUTOTUNE_CACHE", "")
    isempty(cache_path) && return nothing
    if isfile(cache_path)
        load_autotune_cache!(cache_path)
        set_autotune_mode!(:replay)
    else
        @warn "Autotune cache file specified by OCEANANIGANS_AUTOTUNE_CACHE does not exist: $cache_path"
    end
    return nothing
end
