using Oceananigans.Architectures: AbstractArchitecture, CPU, device

using KernelInterface: KernelInterface

unwrapped_eltype(::Type{T}) where {T} = T

Base.zeros(arch::AbstractArchitecture, FT, N...) = KernelInterface.zeros(device(arch), unwrapped_eltype(FT), N...)
# Zeros for fields and scratch arrays, which kernels read and write again and again. An architecture can put them into memory that is
# faster for that. (Arrays that go to other processes come from `zeros`: libraries for that may not know such memory.)
working_zeros(arch, FT, N...) = zeros(arch, FT, N...)

Base.zeros(grid::AbstractGrid, N...) = zeros(architecture(grid), eltype(grid), N...)

@inline Base.zero(grid::AbstractGrid) = zero(eltype(grid))
@inline Base.one(grid::AbstractGrid)  = one(eltype(grid))
