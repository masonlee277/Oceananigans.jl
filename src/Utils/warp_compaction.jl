"""
$(TYPEDSIGNATURES)

Return `true` when `arch` supports 32-lane warp ballot and atomic compaction.

```jldoctest
using Oceananigans
using Oceananigans.Utils: supports_warp_compaction

supports_warp_compaction(CPU())

# output
false
```
"""
supports_warp_compaction(arch) = false

"""
$(TYPEDSIGNATURES)

Return a 32-bit mask with bit `lane - 1` set for each lane in the warp where
`predicate` is `true`. On CPU, returns `UInt32(predicate)`.

On GPU, all 32 lanes of every participating warp must reach `warp_ballot` uniformly
(no divergent branches before the call and padded `ndrange` along the warp dimension).

```jldoctest
using Oceananigans.Utils: warp_ballot

warp_ballot(true), warp_ballot(false)

# output
(0x00000001, 0x00000000)
```
"""
@inline warp_ballot(predicate::Bool) = UInt32(predicate)

"""
$(TYPEDSIGNATURES)

Return `true` when the cells of a warp are computed together on `arch`, and `warp_maximum` finds the largest number among them.
"""
supports_warp_maximum(arch) = false

"""
$(TYPEDSIGNATURES)

Return the largest `x` of the warp, or NaN if one is NaN. `x` must not be negative, and `-0.0` counts as zero. On CPU, returns `x`.
On GPU, all 32 lanes of the warp must reach `warp_maximum` uniformly, as for [`warp_ballot`](@ref).

```jldoctest
using Oceananigans.Utils: warp_maximum

warp_maximum(2.5)

# output
2.5
```
"""
@inline warp_maximum(x) = x

"""
$(TYPEDSIGNATURES)

Atomically add `n`, one by default, to `counter[1]` and return the new value.
Other memory accesses are not ordered relative to the increment. A thread that uses the value to read what
another one wrote before its increment, in the same launch, needs `@atomic` with the default ordering instead.

```jldoctest
using Oceananigans.Utils: atomic_increment!

counter = Int32[0]
atomic_increment!(counter), atomic_increment!(counter, 3), counter[1]

# output
(1, 4, 4)
```
"""
@inline atomic_increment!(counter, n=1) = @inbounds @atomic :monotonic counter[1] += convert(eltype(counter), n)

"""
$(TYPEDSIGNATURES)

Append `entry(warp, mask, args...)` to `list` for each of the `warps` of a workgroup, a range, whose mask isn't zero.
`counter[1]` is the length of the list, and grows with one atomic addition for all of them.

A kernel over 32-lane warps lists with it those that a second kernel has to visit: each warp leaves its mask (`warp_ballot`)
in `@localmem`, and after a `@synchronize()` one thread calls this function. If each warp listed itself, each would wait for
the counter. `entry` can't be a closure over the variables of the kernel, so these are its `args`.

```jldoctest
using Oceananigans.Utils: list_active_warps!

masks, counter, list = UInt32[0x1, 0x0, 0x3, 0x7], Int32[2], zeros(Int, 5)
list_active_warps!((warp, mask, offset) -> warp + offset, list, counter, masks, 1:3, 10)
list, Int(counter[1])

# output
([0, 0, 11, 13, 0], 4)
```
"""
@inline function list_active_warps!(entry::F, list, counter, masks, warps, args...) where F
    active = Int32(0)
    for warp in warps
        active += (@inbounds masks[warp]) != zero(UInt32)
    end
    active == 0 && return nothing
    slot = atomic_increment!(counter, active) - active
    for warp in warps
        mask = @inbounds masks[warp]
        if mask != zero(UInt32)
            slot += Int32(1)
            @inbounds list[slot] = entry(warp, mask, args...)
        end
    end
    return nothing
end

"""
$(TYPEDSIGNATURES)

Return the number of threads in a workgroup of a kernel that visits a list on the device `dev`. Such threads share no data that
a small group would keep together. They share the kernel's code: the warps of a group start at the same time, and what one of them
fetches serves the others.
"""
list_workgroup_size(dev) = 256

"""
$(TYPEDSIGNATURES)

Call `launch()`, which starts one kernel that visits a list, in workgroups of `group` threads and with enough of them for the
longest possible list. When a recorded graph does it, only those workgroups start that the list needs then. `entries` is an
array with the length of the list, or `array => n` if each entry is for `n` threads. With `nothing`, and where `arch` can't do
that, all workgroups start.

The kernel still has to compare with the length of the list. Listing `F215` in the environment variable `AEOLUS_INFRA_ENABLE`
turns it on.
"""
launch_for_entries(launch::F, arch, entries, group) where F = launch()

# Held off: with `false`, listing `F215` changes nothing, until the review and the storm on a GPU are done
may_start_needed_groups_only() = false
