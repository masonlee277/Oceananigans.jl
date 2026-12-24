#####
##### What one launch can tell another about each line of 32 cells
#####
##### A kernel that computes a field sees all of its values. If it leaves the largest of each line of 32 cells along x here, a
##### later one can tell from one number whether it has to load the 32: whether anything falls there, or a velocity can pass a
##### limit. A warp computes one line, so it loads one word in place of 32 numbers.
#####
##### Who may write which word, and when is it valid?
#####   * Each word has one kernel that writes it: the one that computes the field that it is about, in the same launch, for every
#####     line. So the word is valid as soon as the field is, and as long.
#####   * All bits set means "anything may be there" to every reader. A word begins so, and it is never wrong, only slow.
#####   * If anything else may have written the field (a restart, a callback), `fields_were_written!` sets all bits. They stay so
#####     until that kernel runs again.
#####   * A warp knows the values of a line only if it has exactly the cells of this line. Its kernel asks `warp_has_one_line`, and
#####     stores all bits where the answer is no: in groups of another shape, and wherever there are no warps.
#####   * Only the first cell of a line stores. So that kernel has to run for the first cell of every line each time. A list of
#####     cells that changes would leave old words behind.
#####

"""
    LineWords{N}(arch, grid; levels_above = 1, level_last = false)

`N` words of 32 bits for each line of 32 cells along x and each level, with one level more than `grid` for the uppermost face.
A kernel that loads the words of six levels at once needs `levels_above = 6`, so that it can do that at the uppermost face, too (see
[`nonzero_bounds_of_levels`](@ref)). Nobody writes them, and they say "anything".
In memory the words of a line and level stand side by side. Then come the levels, so that a kernel that goes up the columns
loads several levels at once, or the lines and rows if the levels come last (`level_last`), which is faster for a kernel that writes
or asks level by level.

The words of one `LineWords` belong to one launch. Another launch that has something to tell takes a `LineWords` of its own:
nothing changes for those who read the first one, and neither loads the words of the other.

```jldoctest
using Oceananigans
using Oceananigans.Utils: LineWords, line_word, store_line_word!

grid = RectilinearGrid(size=(64, 2, 4), extent=(64, 2, 4))
words = LineWords{2}(CPU(), grid)
store_line_word!(words, Val(2), 33, 1, 3, 0x00000007)
line_word(words, Val(2), 64, 1, 3), line_word(words, Val(1), 64, 1, 3) == typemax(UInt32)

# output
(0x00000007, true)
```
"""
struct LineWords{N, level_last, A}
    "word, level, line, row; or word, line, row, level (see `word_index`)"
    array :: A
    LineWords{N}(array::A; level_last = false) where {N, A} = new{N, level_last, A}(array)
end

# Where a word lies. Nobody else knows the order
@inline word_index(::LineWords{<:Any, false}, n, k, line, row) = (n, k, line, row)
@inline word_index(::LineWords{<:Any, true}, n, k, line, row) = (n, line, row, k)
number_of_levels(words::LineWords{<:Any, level_last}) where level_last = size(words.array, level_last ? 4 : 2)

const ANYTHING = typemax(UInt32)

function LineWords{N}(arch, grid; levels_above = 1, level_last = false) where N
    Nx, Ny, Nz = size(grid)
    ArrayType = Architectures.array_type(Architectures.child_architecture(arch))
    lines, levels = (cld(Nx, 32), Ny), Nz + levels_above
    size_of_array = level_last ? (N, lines..., levels) : (N, levels, lines...)
    return LineWords{N}(fill!(ArrayType{UInt32}(undef, size_of_array), ANYTHING); level_last)
end

Adapt.adapt_structure(to, words::LineWords{N, level_last}) where {N, level_last} = LineWords{N}(Adapt.adapt(to, words.array); level_last)
Base.summary(::LineWords{N}) where N = string("LineWords with ", N, N == 1 ? " word" : " words", " a line and level")
Base.show(io::IO, words::LineWords) = print(io, summary(words))

const CELLS_IN_LINE = 32

@inline line_number(i) = fld(i - 1, CELLS_IN_LINE) + 1      # (a halo cell on the left is in line 0, not in line 1)

"""
$(TYPEDSIGNATURES)

Whether the warp of the cell with index `i` along x has exactly one line of 32 cells: its first thread the first cell and its last
thread the last one. All threads of a warp have to ask this together (see [`warp_ballot`](@ref)). `false` where there are no warps.
"""
@inline function warp_has_one_line(i)
    cell = (i - 1) % CELLS_IN_LINE
    return (warp_ballot(cell == 0) == 1) & (warp_ballot(cell == CELLS_IN_LINE - 1) == one(UInt32) << (CELLS_IN_LINE - 1))
end

"""
$(TYPEDSIGNATURES)

Return the `n`-th word of the line in which cell `i, j, k` lies. Only for cells of the interior, and for the level above the
uppermost one: halo cells have no words, and whoever asks for a neighbor beyond the end of the grid has to know which line that is.
Without `@inbounds` this is checked.
"""
Base.@propagate_inbounds line_word(words::LineWords, ::Val{n}, i, j, k) where n = words.array[word_index(words, n, k, line_number(i), j)...]

"""
$(TYPEDSIGNATURES)

Store the `n`-th word of the line of cell `i, j, k`. All cells of the line call it, and the first one stores its `word`. So the word
has to be right for the whole line, or has to have all bits set (see [`bounds_of_line`](@ref)).
"""
@inline function store_line_word!(words::LineWords, ::Val{n}, i, j, k, word) where n
    (i - 1) % CELLS_IN_LINE == 0 && (@inbounds words.array[word_index(words, n, k, line_number(i), j)...] = word)
    return nothing
end

##### Bounds in few bits
#####
##### A bound that is a little too large is still a bound: it costs a look, and never a wrong answer. So the largest speed of a
##### line, for example, can be rounded up to one of 62 steps, and five of them share a word.

const BOUND_BITS = 6
const LARGEST_CODE = one(UInt32) << BOUND_BITS - one(UInt32)       # anything, NaN and infinity as well
const CODE_SHIFT = 20                                              # of the bits of a Float32: 8 steps from one power of two to the next
const BELOW_FIRST_STEP = reinterpret(UInt32, 1f0 / 16) >> CODE_SHIFT - one(UInt32)

"""
$(TYPEDSIGNATURES)

Return a code of 6 bits for a bound that isn't smaller than `|x|`: 0 for zero, 1 to 62 for the steps 1/16, 9/128, 5/64 ... up to
13, eight from one power of two to the next, and 63 for all above and for NaN. [`bound_from_code`](@ref) returns
the bound. A code is larger if the number is, so the largest code of a line is that of its largest number.
"""
@inline function bound_code(x)
    bits = reinterpret(UInt32, abs(round_up_to_single(x)))
    step = (bits + (one(UInt32) << CODE_SHIFT - one(UInt32))) >> CODE_SHIFT
    code = ifelse(step > BELOW_FIRST_STEP + one(UInt32), step - BELOW_FIRST_STEP, one(UInt32))
    return ifelse(bits == 0, zero(UInt32), min(code, LARGEST_CODE))
end

@inline round_up_to_single(x::Float32) = x
@inline round_up_to_single(x) = Float32(abs(x), RoundUp)

"""
$(TYPEDSIGNATURES)

Return the bound that [`bound_code`](@ref) stands for: zero, a number, or infinity.
"""
@inline function bound_from_code(code, FT = Float32)
    step = reinterpret(Float32, (BELOW_FIRST_STEP + code) << CODE_SHIFT)
    return convert(FT, ifelse(code == 0, 0f0, ifelse(code == LARGEST_CODE, Inf32, step)))
end

"""
$(TYPEDSIGNATURES)

Return in one word bounds for up to five numbers of a cell. With all codes at their largest, so also with all bits set, each of them
is infinity.
"""
@inline pack_bounds(numbers::Tuple) = pack_codes(map(bound_code, numbers))
@inline pack_codes(codes::Tuple) = reduce(|, ntuple(n -> (@inline; codes[n] << (BOUND_BITS * (n - 1))), Val(length(codes))))

"""
$(TYPEDSIGNATURES)

Return in one word the largest bounds of a line for each of up to five numbers of its cells. `i` is the index of the cell along x. All
threads of a warp call it together (see [`warp_maximum`](@ref)). If they don't have the cells of exactly one line, all bits are set.
"""
@inline function bounds_of_line(numbers::Tuple, i)
    largest = pack_codes(map(warp_maximum, map(bound_code, numbers)))
    return ifelse(warp_has_one_line(i), largest, ANYTHING)
end

"""
$(TYPEDSIGNATURES)

Return the bound of the `n`-th number in a `word` of [`bounds_of_line`](@ref) or [`pack_bounds`](@ref), or one bound for several numbers.
"""
@inline line_bound(word, n::Val, FT = Float32) = bound_from_code(line_code(word, n), FT)
@inline line_bound(word, numbers::Tuple, FT = Float32) = bound_from_code(reduce(max, map(n -> line_code(word, n), numbers)), FT)

@inline line_code(word, ::Val{n}) where n = (word >> (BOUND_BITS * (n - 1))) & LARGEST_CODE

#####
##### Which levels of a line have anything to do?
#####
##### A kernel that goes up its columns can ask that for several levels at once. A code has as many bits as levels are asked together, so
##### the answers of six levels fit where the codes of one were: bit `l` of code `n` says whether bound `n` of level `l` isn't zero.
#####

@inline lowest_bits(::Val{M}) where M = reduce(|, ntuple(n -> (@inline; one(UInt32) << (BOUND_BITS * (n - 1))), Val(M)))

# The highest bit of each of the first `M` codes, set if the code isn't zero
@inline function nonzero_codes(word, M::Val)
    highest = lowest_bits(M) << (BOUND_BITS - 1)
    others = highest - lowest_bits(M)
    return (((word & others) + others) | word) & highest
end

"""
$(TYPEDSIGNATURES)

Return which of the first `M` bounds in the `words` of six levels, from the bottom to the top, aren't zero. Ask the answer with
[`lowest_level_has`](@ref) and [`levels_with_any`](@ref). Whoever loads words above the uppermost face leaves out the levels that the grid
doesn't have.
"""
@inline nonzero_bounds_of_levels(words::NTuple{BOUND_BITS, Any}, M::Val) =
    reduce(|, ntuple(l -> (@inline; nonzero_codes(@inbounds(words[l]), M) >> (BOUND_BITS - l)), Val(BOUND_BITS)))

"""
$(TYPEDSIGNATURES)

Whether bound `n` isn't zero at the lowest of the `levels` that [`nonzero_bounds_of_levels`](@ref) returned. `levels >> l` begins `l` levels higher.
"""
@inline lowest_level_has(levels, ::Val{n}) where n = levels & (one(UInt32) << (BOUND_BITS * (n - 1))) != 0

"""
$(TYPEDSIGNATURES)

Return one bit for each of six levels, the lowest one first: isn't any of its first `M` bounds zero?
"""
@inline levels_with_any(levels, ::Val{M}) where M = reduce(|, ntuple(n -> (@inline; levels >> (BOUND_BITS * (n - 1))), Val(M))) & LARGEST_CODE

# What is at the upper face of a level is at the lower face of the next one: the answers moved up by a level, and that of the highest
# level, which belongs to the lowest one of the next six
@inline one_level_up(levels, M::Val) = (levels & ~(lowest_bits(M) << (BOUND_BITS - 1))) << 1
@inline highest_level(levels, M::Val) = (levels >> (BOUND_BITS - 1)) & lowest_bits(M)
