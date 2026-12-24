#####
##### Lines that were empty and stay empty aren't stored again
#####
##### Water, snow or a plume fills few lines of its arrays, but a kernel that diagnoses them stores all. Here a book says which
##### array holds something in which line of 32 cells along x. A warp computes one line. It reads one word of the book, asks its
##### new values, and leaves out the store if the line held nothing and gets nothing. In memory that the device compresses, a line
##### that isn't stored also stays compressed.
#####

const CELLS_IN_LINE = 32

"""
    EmptyLines(arch, grid, empty_values)

A book of the lines of 32 cells along x in which arrays hold nothing. `empty_values` is a `NamedTuple` with the name of each
array and the value that means "nothing" in it. The sign of a zero counts: with `0`, a line of `-0.0` holds something.
At most 32 arrays share a book. At first it says that every line holds something, which is always right.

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
struct EmptyLines{E, B}
    "for each line its word, with one bit per array: level, line, row"
    book :: B
    EmptyLines{E}(book::B) where {E, B} = new{E, B}(book)
end

const HOLDS_ALL = typemax(UInt32)

function EmptyLines(arch, grid, empty_values::NamedTuple)
    length(empty_values) <= 32 || throw(ArgumentError("$(length(empty_values)) arrays can't share a book: a word has 32 bits"))
    Nx, Ny, Nz = size(grid)
    ArrayType = Architectures.array_type(Architectures.child_architecture(arch))
    book = ArrayType{UInt32}(undef, Nz, cld(Nx, CELLS_IN_LINE), Ny)
    return EmptyLines{map(value -> convert(eltype(grid), value), empty_values)}(fill!(book, HOLDS_ALL))
end

Adapt.adapt_structure(to, lines::EmptyLines{E}) where E = EmptyLines{E}(Adapt.adapt(to, lines.book))
Base.summary(lines::EmptyLines{E}) where E = string("EmptyLines of ", join(keys(E), ", "))
Base.show(io::IO, lines::EmptyLines) = print(io, summary(lines))

supports_empty_lines(arch, grid) = supports_warp_compaction(Architectures.child_architecture(arch)) && size(grid, 1) % CELLS_IN_LINE == 0

# An array inside of a kernel that keeps the book. It loads as the array does
struct StoresUnlessEmpty{A, B, T}
    array :: A
    book :: B
    empty_value :: T
    bit :: UInt32             # of this array in the word
    held :: UInt32            # the word of this line before
    changes_book :: Bool      # one thread of the warp does
end

Base.@propagate_inbounds Base.getindex(a::StoresUnlessEmpty, i, j, k) = a.array[i, j, k]

@inline function Base.setindex!(a::StoresUnlessEmpty, value, i, j, k)
    x = convert(eltype(a.array), value)
    holds = warp_ballot(x !== convert(eltype(a.array), a.empty_value)) != 0      # `===` compares bits
    held = a.held & a.bit != 0
    (holds | held) && (@inbounds a.array[i, j, k] = x)
    (holds != held) & a.changes_book && (@inbounds a.book[k, line_of_cell(i), j] ⊻= a.bit)
    return a
end

@inline line_of_cell(i) = (i - 1) ÷ CELLS_IN_LINE + 1

# The first thread has the first cell of a line and the last thread its last cell
@inline function warp_has_one_line(i)
    cell = (i - 1) % CELLS_IN_LINE
    return (warp_ballot(cell == 0) == 1) & (warp_ballot(cell == CELLS_IN_LINE - 1) == one(UInt32) << (CELLS_IN_LINE - 1))
end

"""
$(TYPEDSIGNATURES)

Return `fields` for the cell `i, j, k` of a kernel, in which a store into an array of `empty_lines` is left out if its line held
nothing and gets nothing. Without a book, `fields` comes back as it is. See [`EmptyLines`](@ref).
"""
@inline leave_out_empty_lines(fields, ::Nothing, i, j, k) = fields

@inline function leave_out_empty_lines(fields, lines::EmptyLines{E}, i, j, k) where E
    one_line = warp_has_one_line(i)
    held = ifelse(one_line, (@inbounds lines.book[k, line_of_cell(i), j]), HOLDS_ALL)
    one_line || (@inbounds lines.book[k, line_of_cell(i), j] = HOLDS_ALL)
    changes_book = one_line & ((i - 1) % CELLS_IN_LINE == 0)
    arrays = values(NamedTuple{keys(E)}(fields))
    stores = ntuple(Val(length(E))) do n
        @inline
        StoresUnlessEmpty(arrays[n], lines.book, E[n], one(UInt32) << (n - 1), held, changes_book)
    end
    return merge(fields, NamedTuple{keys(E)}(stores))
end
