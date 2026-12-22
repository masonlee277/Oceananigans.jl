include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

function halo_regions_initalized_correctly(arch, FT, Nx, Ny, Nz)
    # Just choose something anisotropic to catch Δx/Δy type errors.
    Lx, Ly, Lz = 10, 20, 30

    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz), halo=(1, 1, 1))
    field = CenterField(grid)

    # Fill the interior with random numbers.
    set!(field, rand(FT, Nx, Ny, Nz))

    Hx, Hy, Hz = grid.Hx, grid.Hy, grid.Hz

    # The halo regions should still just contain zeros.
    return @allowscalar (all(field.data[1-Hx:0,          :,          :] .== 0) &&
                         all(field.data[Nx+1:Nx+Hx,      :,          :] .== 0) &&
                         all(field.data[:,          1-Hy:0,          :] .== 0) &&
                         all(field.data[:,      Ny+1:Ny+Hy,          :] .== 0) &&
                         all(field.data[:,               :,     1-Hz:0] .== 0) &&
                         all(field.data[:,               :, Nz+1:Nz+Hz] .== 0))
end

function halo_regions_correctly_filled(arch, FT, Nx, Ny, Nz)
    # Just choose something anisotropic to catch Δx/Δy type errors.
    Lx, Ly, Lz = 100, 200, 300

    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz),
                           halo=(1, 1, 1), topology=(Periodic, Periodic, Bounded))

    field = CenterField(grid)

    set!(field, rand(FT, Nx, Ny, Nz))
    fill_halo_regions!(field)

    Hx, Hy, Hz = grid.Hx, grid.Hy, grid.Hz
    data = field.data

    return @allowscalar (all(data[1-Hx:0,   1:Ny,       1:Nz] .== data[Nx-Hx+1:Nx, 1:Ny,       1:Nz]) &&
                         all(data[1:Nx,   1-Hy:0,       1:Nz] .== data[1:Nx,      Ny-Hy+1:Ny,  1:Nz]) &&
                         all(data[1:Nx,     1:Ny,       0:0 ] .== data[1:Nx,        1:Ny,      1:1 ]) &&
                         all(data[1:Nx,     1:Ny,  Nz+1:Nz+1] .== data[1:Nx,        1:Ny,     Nz:Nz]))
end

# The interior index whose value belongs at index `i`
source_index(::Type{Periodic}, i, N) = mod1(i, N)
source_index(::Type{Bounded}, i, N) = i

# Every cell of the parent array, corners included, holds the value of its periodic image in the interior
function periodic_halos_and_corners_filled(field)
    grid = field.grid
    TX, TY, TZ = topology(grid)
    Nx, Ny, Nz = size(grid)
    data = on_architecture(CPU(), field.data)
    return all(CartesianIndices(data)) do I
        i, j, k = Tuple(I)
        data[i, j, k] === data[source_index(TX, i, Nx), source_index(TY, j, Ny), source_index(TZ, k, Nz)]
    end
end

@testset "Halo regions" begin
    Ns = [(8, 8, 8), (8, 8, 4), (10, 7, 5),
          (1, 8, 8), (1, 9, 5),
          (8, 1, 8), (5, 1, 9),
          (8, 8, 1), (5, 9, 1),
          (1, 1, 8)]

    @testset "Initializing halo regions [$(arch), $(FT), $(N)]" for arch in archs, FT in float_types, N in Ns
        @test halo_regions_initalized_correctly(arch, FT, N...)
    end

    @testset "Filling halo regions [$(arch), $(FT), $(N)]" for arch in archs, FT in float_types, N in Ns
        @test halo_regions_correctly_filled(arch, FT, N...)
    end

    @testset "Filling periodic halos and their corners [$(typeof(arch)), $topology, $N]" for arch in archs,
            topology in ((Periodic, Periodic, Bounded), (Periodic, Bounded, Bounded), (Bounded, Periodic, Bounded), (Periodic, Periodic, Periodic)),
            N in ((9, 7, 5), (4, 4, 4))

        grid = RectilinearGrid(arch; size=N, halo=(4, 3, 2), extent=(1, 1, 1), topology)
        a, b = CenterField(grid), CenterField(grid)
        for field in (a, b)
            copyto!(parent(field), rand(eltype(grid), size(parent(field))...))
        end

        fill_halo_regions!(a)
        @test periodic_halos_and_corners_filled(a)

        fill_halo_regions!((a, b))
        @test periodic_halos_and_corners_filled(a)
        @test periodic_halos_and_corners_filled(b)
    end
end
