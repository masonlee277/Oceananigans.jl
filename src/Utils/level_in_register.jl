#####
##### Fields of which a kernel holds a level in registers
#####
##### A kernel that goes along the columns and has computed a level itself can call the functions that index a field with one of these. So it
##### doesn't load again what it has just stored.
#####

"`value`, wherever it is indexed: the one level of a field that a kernel holds."
struct ThisLevel{T}
    value :: T
end

"Level `k` of a field and the one above it."
struct TwoLevels{T}
    k :: Int
    value :: T
    above :: T
end

"`field`, and each value that is read also goes to `memory`, for a kernel that overwrites what `field` is computed from."
struct StoredWhenRead{F, M}
    field :: F
    memory :: M
end

"In place of an array of `T` whose values a kernel needs in registers only: what is stored here goes nowhere."
struct NowhereStored{T} end

@inline Base.eltype(::NowhereStored{T}) where T = T
@inline Base.setindex!(a::NowhereStored, value, i, j, k) = a

@inline Base.getindex(a::ThisLevel, i, j, k) = a.value
@inline Base.getindex(a::TwoLevels, i, j, k) = ifelse(k == a.k, a.value, a.above)

@inline function Base.getindex(a::StoredWhenRead, i, j, k)
    value = @inbounds a.field[i, j, k]
    @inbounds a.memory[i, j, k] = value
    return value
end
