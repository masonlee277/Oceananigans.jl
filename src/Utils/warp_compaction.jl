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

#####
##### Lists of the warps that have work
#####
##### A kernel over a grid of 32-lane warps lists those that a second kernel has to visit. A workgroup adds its warps to the
##### counter together: each warp leaves its mask (`warp_ballot`) in `@localmem`, and after a `@synchronize()` one thread
##### reserves entries for all of them and writes them. With one addition per warp, every warp waits for memory once more.
#####

"The number of the `warps` of a workgroup, a range, whose mask isn't zero"
@inline function count_active_warps(masks, warps)
    active = 0
    for warp in warps
        active += (@inbounds masks[warp]) != zero(UInt32)
    end
    return active
end

"""
$(TYPEDSIGNATURES)

Write `entry(warp, mask, args...)` into `list` for each of the `warps` of a workgroup, a range, whose mask isn't zero. The last of
these entries gets the slot `last_slot`, which `atomic_increment!(counter, count_active_warps(masks, warps))` returned.
In a kernel, `entry` can't be a closure over the variables of the kernel, so these are its `args`.

```jldoctest
using Oceananigans.Utils: atomic_increment!, count_active_warps, list_active_warps!

masks, counter, list = UInt32[0x1, 0x0, 0x3, 0x7], Int32[2], zeros(UInt32, 5)
last_slot = atomic_increment!(counter, count_active_warps(masks, 1:3))
list_active_warps!((warp, mask) -> UInt32(warp), list, last_slot, masks, 1:3)
Int.(list), Int(counter[1])

# output
([0, 0, 1, 3, 0], 4)
```
"""
@inline function list_active_warps!(entry::F, list, last_slot, masks, warps, args...) where F
    slot = last_slot - count_active_warps(masks, warps)
    for warp in warps
        mask = @inbounds masks[warp]
        if mask != zero(UInt32)
            slot += 1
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
