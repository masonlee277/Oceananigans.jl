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

Atomically increment `counter[1]` by one and return the incremented 1-based value.
Other memory accesses are not ordered relative to the increment. A thread that uses the value to read what
another one wrote before its increment, in the same launch, needs `@atomic` with the default ordering instead.

```jldoctest
using Oceananigans.Utils: atomic_increment!

counter = Int32[0]
atomic_increment!(counter), counter[1]

# output
(1, 1)
```
"""
@inline atomic_increment!(counter) = @inbounds @atomic :monotonic counter[1] += one(eltype(counter))
