#####
##### Lookup-table loads from a single base pointer with immediate offsets
#####

const CachedTableScalar = Union{Float32, Float64, NTuple{4, Float64}}
const CachedTableVec128 = Union{NTuple{4, Float32}, NTuple{2, Float64}}
const CachedTableEntry = Union{CachedTableScalar, CachedTableVec128, NTuple{2, Float32}}
const CachedTableVec128Ptr = Union{Core.LLVMPtr{NTuple{4, VecElement{Float32}}, GLOBAL_ADDRESS_SPACE},
                                   Core.LLVMPtr{NTuple{2, VecElement{Float64}}, GLOBAL_ADDRESS_SPACE}}

# Read-only load of table memory, which GPU extensions override with their cached load
@inline table_pointer_load(ptr::Core.LLVMPtr, index::Integer, alignment::Val) = Base.unsafe_load(ptr, index, alignment)

@inline table_base(A::StaticDeviceArray{<:CachedTableEntry, <:Any, <:Any, GLOBAL_ADDRESS_SPACE}, base::Integer) =
    packed_table_pointer(pointer(A, base))

@inline packed_table_pointer(ptr::Core.LLVMPtr{<:CachedTableScalar, GLOBAL_ADDRESS_SPACE}) = ptr

# NTuple{2, Float32} is packed as UInt64, so that an entry is a single 8-byte load
@inline packed_table_pointer(ptr::Core.LLVMPtr{NTuple{2, Float32}, GLOBAL_ADDRESS_SPACE}) =
    reinterpret(Core.LLVMPtr{UInt64, GLOBAL_ADDRESS_SPACE}, ptr)

@inline packed_table_pointer(ptr::Core.LLVMPtr{T, GLOBAL_ADDRESS_SPACE}) where {T <: CachedTableVec128} =
    reinterpret(Core.LLVMPtr{NTuple{fieldcount(T), VecElement{eltype(T)}}, GLOBAL_ADDRESS_SPACE}, ptr)

@inline table_load(ptr::Core.LLVMPtr{T, GLOBAL_ADDRESS_SPACE}, offset::Integer) where {T <: Union{Float32, Float64}} =
    table_pointer_load(ptr, Int(offset) + 1, Val(sizeof(T)))

@inline function table_load(ptr::Core.LLVMPtr{UInt64, GLOBAL_ADDRESS_SPACE}, offset::Integer)
    bits = table_pointer_load(ptr, Int(offset) + 1, Val(8))
    return (reinterpret(Float32, bits % UInt32), reinterpret(Float32, (bits >> 32) % UInt32))
end

@inline table_load(ptr::CachedTableVec128Ptr, offset::Integer) =
    map(x -> x.value, table_pointer_load(ptr, Int(offset) + 1, Val(16)))

@inline function table_load(ptr::Core.LLVMPtr{NTuple{4, Float64}, GLOBAL_ADDRESS_SPACE}, offset::Integer)
    p2 = reinterpret(Core.LLVMPtr{NTuple{2, VecElement{Float64}}, GLOBAL_ADDRESS_SPACE}, ptr)
    i = 2 * Int(offset)
    v₁ = table_pointer_load(p2, i + 1, Val(16))
    v₂ = table_pointer_load(p2, i + 2, Val(16))
    return (v₁[1].value, v₁[2].value, v₂[1].value, v₂[2].value)
end
