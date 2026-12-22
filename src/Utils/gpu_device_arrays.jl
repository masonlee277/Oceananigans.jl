# Device array storing only a pointer; dimensions live in the type parameter S.
struct StaticDeviceArray{T, N, S, AS} <: DenseArray{T, N}
    ptr :: Core.LLVMPtr{T, AS}
end

StaticDeviceArray{T, N, S}(ptr::Core.LLVMPtr{T, AS}) where {T, N, S, AS} = StaticDeviceArray{T, N, S, AS}(ptr)

Base.size(::StaticDeviceArray{T, N, S}) where {T, N, S} = S
Base.IndexStyle(::Type{<:StaticDeviceArray}) = IndexLinear()
Base.elsize(::Type{<:StaticDeviceArray{T}}) where {T} = aligned_sizeof(T)
Base.pointer(a::StaticDeviceArray) = a.ptr
@inline Base.pointer(a::StaticDeviceArray{T}, i::Integer) where {T} = a.ptr + (Int(i) - 1) * aligned_sizeof(T)
Base.unsafe_convert(::Type{Core.LLVMPtr{T, AS}}, a::StaticDeviceArray{T, <:Any, <:Any, AS}) where {T, AS} = a.ptr
Base.show(io::IO, a::StaticDeviceArray{T, N, S}) where {T, N, S} = print(io, join(S, '×'), " StaticDeviceArray{", T, "} at ", repr(UInt(a.ptr)))
Base.show(io::IO, ::MIME"text/plain", a::StaticDeviceArray) = show(io, a)

@generated aligned_sizeof(::Type{T}) where {T} = Base.aligned_sizeof(T)
@generated datatype_alignment(::Type{T}) where {T} = :(Val($(Base.datatype_alignment(T))))

static_arrayref(::StaticDeviceArray, ::Integer) = error("StaticDeviceArray indexing is only supported on CUDA GPUs")
static_arrayset(::StaticDeviceArray, _, ::Integer) = error("StaticDeviceArray indexing is only supported on CUDA GPUs")

Base.@propagate_inbounds function Base.getindex(a::StaticDeviceArray, i::Integer)
    @boundscheck ((one(i) <= i) & (i <= length(a))) || Base.throw_boundserror(a, i)
    return static_arrayref(a, i)
end

Base.@propagate_inbounds function Base.setindex!(a::StaticDeviceArray{T}, v, i::Integer) where {T}
    @boundscheck ((one(i) <= i) & (i <= length(a))) || Base.throw_boundserror(a, i)
    return static_arrayset(a, convert(T, v)::T, i)
end
