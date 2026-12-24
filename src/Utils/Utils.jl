module Utils

export configure_kernel, launch!, KernelParameters, kernel_time_step
export GraphCache, execute_captured!, supports_graphs, invalidate_graph_caches!, without_graph_capture
export autotune_mode, set_autotune_mode!, load_autotune_cache!, save_autotune_cache, clear_autotune_cache!
export autotune_cache, autotune_measurements, autotuner_config
export prettytime, pretty_filesize
export tupleit, parenttuple, datatuple, datatuples, named_tuple
export ordered_dict_show
export instantiate
export with_tracers
export AbstractTimeDiscretization, ExplicitTimeDiscretization, IMEXTimeDiscretization, VerticallyImplicitTimeDiscretization, AdaptiveVerticallyImplicitDiscretization
export versioninfo_with_gpu, oceananigans_versioninfo
export seconds_to_nanosecond, period_to_seconds, time_difference_in_seconds, add_time_interval
export TimeInterval, IterationInterval, WallTimeInterval, SpecifiedTimes, AndSchedule, OrSchedule, ConsecutiveIterations, PrecedingIterations, TimeOffset
export apply_regionally!, construct_regionally, @apply_regionally, MultiRegionObject
export isregional, getregion, _getregion, regions, sync_device!, @regional
export newton_div, NormalDivision, ConvertingDivision, BackendOptimizedDivision
export f32_safe_cbrt
export TabulatedFunction, PreparedInterpolation, prepare_interpolation
export interpolator, _interpolate
export ϕ₁, ϕ₂, ϕ₃, ϕ₄, ϕ₅, ϕ₆, ϕ₇, ϕ₈
export LineWords, line_word, store_line_word!, warp_has_one_line, bound_code, bound_from_code, bounds_of_line, line_bound
export EmptyLines, leave_out_empty_lines, supports_empty_lines
export supports_warp_compaction, warp_ballot, supports_warp_maximum, warp_maximum, atomic_increment!, list_active_warps!, list_workgroup_size, launch_for_entries

using Adapt: Adapt
using DocStringExtensions: DocStringExtensions
using KernelAbstractions: KernelAbstractions, @atomic
using Oceananigans: Oceananigans
using Oceananigans.Architectures: Architectures

# Docstring signatures that also show default argument values with DocStringExtensions v0.10, where
# `MethodSignatures` and `TypedMethodSignatures` take a `defaults` keyword. In v0.9 they are empty structs,
# so there we fall back to the plain signatures. Modules take `SIGNATURES` and `TYPEDSIGNATURES` from here,
# not from DocStringExtensions.
const SIGNATURES = if hasmethod(DocStringExtensions.MethodSignatures, Tuple{}, (:defaults,))
    DocStringExtensions.MethodSignatures(; defaults = true)
else
    DocStringExtensions.SIGNATURES
end

const TYPEDSIGNATURES = if hasmethod(DocStringExtensions.TypedMethodSignatures, Tuple{}, (:defaults,))
    DocStringExtensions.TypedMethodSignatures(; defaults = true)
else
    DocStringExtensions.TYPEDSIGNATURES
end

#####
##### Misc. small utils
#####

instantiate(T::Type) = T()
instantiate(t) = t

# Return the type `T` stripped of its type parameters, e.g. `RectilinearGrid`
# for `RectilinearGrid{Float64, Periodic, Periodic, Bounded, ...}`. Relies on
# `T` being bound to its name in the module that defines it, as every `struct`
# definition does.
unparameterized_type(T::Type) = getglobal(parentmodule(T), nameof(T))

function get_active_cells_map end

@inline function validate_l2_hit_ratio(hit_ratio)
    ratio = Float32(hit_ratio)
    (zero(Float32) <= ratio <= one(Float32)) || throw(ArgumentError("hit_ratio must be in [0, 1], got $hit_ratio"))
    return ratio
end

"""
$(SIGNATURES)

Execute `f()` while hinting to `arch` that `data` should persist in L2 cache with
fractional hit ratio `hit_ratio ∈ [0, 1]`.

Backends without L2 persistence support execute `f()` directly.

# Example

```jldoctest
using Oceananigans
using Oceananigans.Utils: with_l2_persistence

data = zeros(Float32, 16)
with_l2_persistence(CPU(), data) do
    sum(data)
end

# output
0.0f0
```
"""
function with_l2_persistence(f::F, arch, data; hit_ratio = one(Float32)) where F
    validate_l2_hit_ratio(hit_ratio)
    return f()
end

#####
##### Include utils
#####

include("time_discretizations.jl")
include("prettysummary.jl")
include("kernel_launching.jl")
include("graph_capture.jl")
include("launch_autotuner.jl")
include("joined_launches.jl")
include("prettytime.jl")
include("pretty_filesize.jl")
include("tuple_utils.jl")
include("ordered_dict_show.jl")
include("with_tracers.jl")
include("versioninfo.jl")
include("times_and_datetimes.jl")
include("schedules.jl")
include("user_function_arguments.jl")
include("multi_region_transformation.jl")
include("sum_of_arrays.jl")
include("running_sums.jl")
include("level_in_register.jl")
include("newton_div.jl")
include("f32_safe_cbrt.jl")
include("static_strides_offset_array.jl")
include("interpolation.jl")
include("tabulated_function.jl")
include("getvalue.jl")
include("warp_compaction.jl")
include("exact_quotients.jl")
include("line_words.jl")
include("empty_lines.jl")
include("gpu_runtime_hooks.jl")
include("gpu_device_arrays.jl")
include("gpu_layouts.jl")
include("gpu_table_loads.jl")

end # module
