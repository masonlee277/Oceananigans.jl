#####
##### What one launch can tell another about each line of 32 cells
#####
##### A kernel that computes a field sees all of its values. If it leaves the largest of each line of 32 cells along x here, a
##### later one can tell from one number whether it has to load the 32: whether anything falls there, or a velocity can pass a
##### limit. A warp computes one line, so it loads one word in place of 32 numbers.
#####
##### Who may write which word, and when is it valid? Each word has one kernel that writes it, the one that computes the field that
##### it is about, in the same launch, for every line; so it is valid as soon as the field is, and as long. If anything else may
##### have written the field (a restart, a callback), `fields_were_written!` sets all bits, which every reader has to take for
##### "anything may be there", and it stays so until that kernel runs again.
#####

"""
    LineWords{N}(arch, grid)

`N` words of 32 bits for each line of 32 cells along x and each level, with one level more than `grid` for the uppermost face.
In memory the words of a line and level stand side by side, then come the levels, so that a kernel that goes up the columns
loads several levels at once.

The words of one `LineWords` belong to one launch. Another launch that has something to tell takes a `LineWords` of its own:
nothing changes for those who read the first one, and neither loads the words of the other.

```jldoctest
using Oceananigans
using Oceananigans.Utils: LineWords, line_word, store_line_word!

grid = RectilinearGrid(size=(64, 2, 4), extent=(64, 2, 4))
words = LineWords{2}(CPU(), grid)
store_line_word!(words, Val(2), 33, 1, 3, 0x00000007)      # on a CPU nobody knows the whole line, so this says "anything"
line_word(words, Val(2), 64, 1, 3)

# output
0xffffffff
```
"""
struct LineWords{N, A}
    "word, level, line, row"
    array :: A
    LineWords{N}(array::A) where {N, A} = new{N, A}(array)
end

const ANYTHING = typemax(UInt32)

function LineWords{N}(arch, grid) where N
    Nx, Ny, Nz = size(grid)
    ArrayType = Architectures.array_type(Architectures.child_architecture(arch))
    return LineWords{N}(fill!(ArrayType{UInt32}(undef, N, Nz + 1, cld(Nx, 32), Ny), ANYTHING))
end

Adapt.adapt_structure(to, words::LineWords{N}) where N = LineWords{N}(Adapt.adapt(to, words.array))
Base.summary(::LineWords{N}) where N = string("LineWords with ", N, N == 1 ? " word" : " words", " a line and level")
Base.show(io::IO, words::LineWords) = print(io, summary(words))

"""
$(TYPEDSIGNATURES)

Set all bits: anything may be in every line. This is always right, and costs the next launch the work that the words spare.
"""
forget_lines!(words::LineWords) = (fill!(words.array, ANYTHING); nothing)

@inline line_number(i) = (i - 1) >> 5 + 1

"""
$(TYPEDSIGNATURES)

Return the `n`-th word of the line in which cell `i, j, k` lies.
"""
@inline line_word(words::LineWords, ::Val{n}, i, j, k) where n = @inbounds words.array[n, k, line_number(i), j]

"""
$(TYPEDSIGNATURES)

Store the `n`-th word of the line of cell `i, j, k`. All threads of a warp call it together, with a `word` that they have found
together, as [`bounds_of_line`](@ref) does. That says something about the line only if the warp has all of its cells and no others
(see [`warp_has_one_line`](@ref)). Where it doesn't, each thread stores "anything", so that no line keeps what it had before.
"""
@inline function store_line_word!(words::LineWords, ::Val{n}, i, j, k, word) where n
    one_line = warp_has_one_line(i)
    if !one_line | ((i - 1) & 31 == 0)
        @inbounds words.array[n, k, line_number(i), j] = ifelse(one_line, word, ANYTHING)
    end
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

Return the largest bounds of a line for each of up to five numbers of its cells, in one word. All cells of the line call it together
(see [`warp_maximum`](@ref)).
"""
@inline bounds_of_line(numbers::Tuple) =
    reduce(|, ntuple(n -> warp_maximum(bound_code(numbers[n])) << (BOUND_BITS * (n - 1)), Val(length(numbers))))

"""
$(TYPEDSIGNATURES)

Return the bound of the `n`-th number in a `word` of [`bounds_of_line`](@ref).
"""
@inline line_bound(word, ::Val{n}, FT = Float32) where n = bound_from_code((word >> (BOUND_BITS * (n - 1))) & LARGEST_CODE, FT)
