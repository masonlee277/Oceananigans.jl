#####
##### Values that a loop replaces again and again, and their sum
#####
##### A time-split loop replaces its values in every substep, and its end needs their sum. A kernel that replaces them where
##### they are has to store them a second time for the sum, and to load the sum again. If it stores the new values beside the
##### old ones, the first two terms of the sum are the two memories themselves. The sum costs a store only from the third on.
#####

"""
    StoredBeside(old, new)

Replaces the values of `old` in a kernel that is written for one array, and keeps them: the kernel loads from `old` and
stores to `new`. A thread that loads a cell after it has stored to it still gets the old value.
"""
struct StoredBeside{O, N}
    old :: O
    new :: N
end

"""
    SummedWhenReplaced(values, sum)

Replaces `values` where they are, in a kernel that is written for one array, and adds each value to `sum` before it is gone.
The kernel has to store to each cell once.
"""
struct SummedWhenReplaced{V, S}
    values :: V
    sum :: S
end

Adapt.adapt_structure(to, a::StoredBeside) = StoredBeside(Adapt.adapt(to, a.old), Adapt.adapt(to, a.new))
Adapt.adapt_structure(to, a::SummedWhenReplaced) = SummedWhenReplaced(Adapt.adapt(to, a.values), Adapt.adapt(to, a.sum))

Base.eltype(a::StoredBeside) = eltype(a.old)
Base.eltype(a::SummedWhenReplaced) = eltype(a.values)

@propagate_inbounds Base.getindex(a::StoredBeside, i...) = a.old[i...]
@propagate_inbounds Base.getindex(a::SummedWhenReplaced, i...) = a.values[i...]

@propagate_inbounds Base.setindex!(a::StoredBeside, value, i...) = a.new[i...] = value

@propagate_inbounds function Base.setindex!(a::SummedWhenReplaced, value, i...)
    a.sum[i...] += a.values[i...]
    a.values[i...] = value
    return value
end

# (a joined launch may keep in a register what one kernel stores and another one loads)
takes_any_array(::Type{<:Union{StoredBeside, SummedWhenReplaced}}) = true

"""
    RunningSum(first, second)

Values that a loop replaces again and again, and their sum, in two memories.

- `replacing(sum, n)` is the array for the kernel that computes the values of round `n` from those of round `n - 1`;
- `latest(sum, n)` holds the values after round `n`;
- `total(sum, n)` is the sum over rounds 1 to `n`, added in this order.

The first round finds the values that it starts from in `first`, and replaces them. The second one stores to `second`.
From the third on, the value that is replaced in `second` is added to `first`.

```jldoctest
using Oceananigans.Utils: RunningSum, replacing, latest, total

doubled = RunningSum([1.0], [0.0])

for n in 1:3
    a = replacing(doubled, n)
    a[1] = 2 * a[1]
end

latest(doubled, 3)[1], total(doubled, 3)[1]

# output
(8.0, 14.0)
```
"""
struct RunningSum{A, B}
    first :: A
    second :: B
end

replacing(s::RunningSum, n) = n == 1 ? s.first : n == 2 ? StoredBeside(s.first, s.second) : SummedWhenReplaced(s.second, s.first)
latest(s::RunningSum, n) = n == 1 ? s.first : s.second
total(s::RunningSum, n) = n == 1 ? s.first : SumOfArrays{2}(s.first, s.second)
