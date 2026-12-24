#####
##### Lines that were empty and stay empty aren't stored again
#####
##### Water, snow or a plume fills few lines of its arrays, but a kernel that diagnoses them stores all. Here a book says which
##### array holds something in which line of 32 cells along x. A warp computes one line. It reads one word of the book, asks its
##### new values, and leaves out the store if the line held nothing and gets nothing. In memory that the device compresses, a line
##### that isn't stored also stays compressed.
#####

"""
    EmptyLines(words::LineWords, Val(n), empty_values)

A book of the lines of 32 cells along x in which arrays hold nothing, in the `n`-th of the `words` that the kernel leaves for each line
(see [`LineWords`](@ref)). `empty_values` is a `NamedTuple` with the name of each array and the value that means "nothing" in it.
The sign of a zero counts: with `0`, a line of `-0.0` holds something. At most 32 arrays share a word, with one bit each. At first
all bits are set: every line holds something, which is always right.

A kernel that stores the arrays keeps the book with

```julia
fields = leave_out_empty_lines(fields, empty_lines, i, j, k)
```

at its beginning, and stores into these `fields`. This has to hold:

* No other kernel stores something else than nothing into cells `1:Nx` of the arrays. After somebody may have done so,
  `Oceananigans.TimeSteppers.fields_were_written!(empty_lines)` says again that every line holds something.
* The kernel stores each of the arrays once, and all threads of a warp reach that store: it stands in no branch that depends on
  the cell.
* `supports_empty_lines(arch, grid)`: the device has warps of 32 threads, and `Nx` is a multiple of 32.

Workgroups may have any shape. Where a warp doesn't have exactly one line, all is stored, and the book says so.
"""
struct EmptyLines{E, n, W}
    words :: W
    EmptyLines{E, n}(words::W) where {E, n, W} = new{E, n, W}(words)
end

function EmptyLines(words::LineWords, ::Val{n}, empty_values::NamedTuple) where n
    length(empty_values) <= 32 || throw(ArgumentError("$(length(empty_values)) arrays can't share a word of 32 bits"))
    return EmptyLines{map(float, empty_values), n}(words)
end

Adapt.adapt_structure(to, lines::EmptyLines{E, n}) where {E, n} = EmptyLines{E, n}(Adapt.adapt(to, lines.words))
Base.summary(lines::EmptyLines{E}) where E = string("EmptyLines of ", join(keys(E), ", "))
Base.show(io::IO, lines::EmptyLines) = print(io, summary(lines))

supports_empty_lines(arch, grid) = supports_warp_compaction(Architectures.child_architecture(arch)) && size(grid, 1) % CELLS_IN_LINE == 0

# An array inside of a kernel that keeps the book. It loads as the array does
struct StoresUnlessEmpty{n, A, W, T}
    array :: A
    words :: W
    empty_value :: T
    bit :: UInt32             # of this array in the word
    held :: UInt32            # the word of this line before
    changes_book :: Bool      # one thread of the warp does
    StoresUnlessEmpty{n}(array::A, words::W, empty_value, args...) where {n, A, W} =
        new{n, A, W, eltype(A)}(array, words, empty_value, args...)
end

Base.@propagate_inbounds Base.getindex(a::StoresUnlessEmpty, i, j, k) = a.array[i, j, k]

@inline function Base.setindex!(a::StoresUnlessEmpty{n}, value, i, j, k) where n
    x = convert(eltype(a.array), value)
    holds = warp_ballot(x !== a.empty_value) != 0      # `===` compares bits
    held = a.held & a.bit != 0
    (holds | held) && (@inbounds a.array[i, j, k] = x)
    (holds != held) & a.changes_book && (@inbounds a.words.array[word_index(a.words, n, k, line_number(i), j)...] ⊻= a.bit)
    return a
end

"""
$(TYPEDSIGNATURES)

Return `fields` for the cell `i, j, k` of a kernel, in which a store into an array of `empty_lines` is left out if its line held
nothing and gets nothing. Without a book, `fields` comes back as it is. See [`EmptyLines`](@ref).
"""
@inline leave_out_empty_lines(fields, ::Nothing, i, j, k) = fields

@inline function leave_out_empty_lines(fields, lines::EmptyLines{E, m}, i, j, k) where {E, m}
    one_line = warp_has_one_line(i)
    held = ifelse(one_line, (@inbounds line_word(lines.words, Val(m), i, j, k)), ANYTHING)
    one_line || (@inbounds lines.words.array[word_index(lines.words, m, k, line_number(i), j)...] = ANYTHING)
    changes_book = one_line & ((i - 1) % CELLS_IN_LINE == 0)
    arrays = values(NamedTuple{keys(E)}(fields))
    stores = ntuple(Val(length(E))) do n
        @inline
        StoresUnlessEmpty{m}(arrays[n], lines.words, E[n], one(UInt32) << (n - 1), held, changes_book)
    end
    return merge(fields, NamedTuple{keys(E)}(stores))
end
