include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.BoundaryConditions: ImpenetrableBoundaryCondition, MixedBoundaryCondition,
                                       compute_z_bcs!, fill_bottom_and_top_halo!
using Oceananigans.Fields: tupled_fillable, tupled_bottom_and_top_fillable,
                           halo_fill_groups, shares_bottom_and_top_halo_fill, select_fields
using Oceananigans.MultiRegion: getregion

function tupled_halo_test_fields(grid)
    TX, TY, TZ = topology(grid)
    x_bounded = TX === Bounded
    y_bounded = TY === Bounded

    lateral_center_bcs = x_bounded ? (west = ValueBoundaryCondition(2), east = GradientBoundaryCondition(-1)) : (;)
    meridional_center_bcs = y_bounded ? (south = MixedBoundaryCondition(1, 2), north = ValueBoundaryCondition(-3)) : (;)
    lateral_face_bcs = x_bounded ? (west = ImpenetrableBoundaryCondition(), east = NormalFlowBoundaryCondition(1)) : (;)

    ccc = (Center(), Center(), Center())
    value_bcs = FieldBoundaryConditions(grid, ccc; bottom = GradientBoundaryCondition(-2), top = ValueBoundaryCondition(1),
                                        lateral_center_bcs..., meridional_center_bcs...)

    u_bcs = FieldBoundaryConditions(grid, (Face(), Center(), Center()); lateral_face_bcs...)
    w_bcs = FieldBoundaryConditions(grid, (Center(), Center(), Face()); bottom = ImpenetrableBoundaryCondition(),
                                    top = NormalFlowBoundaryCondition(0.5))
    time_dependent_bcs = FieldBoundaryConditions(grid, ccc; top = ValueBoundaryCondition((x, y, t) -> t))

    return (c₁ = CenterField(grid),
            c₂ = CenterField(grid; boundary_conditions = value_bcs),
            c₃ = CenterField(grid, Float32; boundary_conditions = value_bcs),
            c₄ = CenterField(grid),
            u₁ = XFaceField(grid; boundary_conditions = u_bcs),
            u₂ = XFaceField(grid),
            v = YFaceField(grid),
            w = ZFaceField(grid; boundary_conditions = w_bcs),
            ζ = Field{Face, Face, Center}(grid),
            time_dependent = CenterField(grid; boundary_conditions = time_dependent_bcs),
            reduced = Field{Center, Center, Nothing}(grid),
            windowed = CenterField(grid; indices = (:, :, 2:3)))
end

function set_random_interiors!(fields, seed)
    Random.seed!(seed)
    for field in fields
        set!(field, rand(size(field)...))
    end
    return nothing
end

halo_test_grid(arch, topology) = RectilinearGrid(arch; topology, size = (4, 5, 6), halo = (2, 3, 2),
                                                 x = (0, 1), y = (0, 2), z = [0, 0.5, 1, 2, 2.5, 3, 4])

@testset "Tupled halo filling for tuples of fields" begin
    topologies = ((Periodic, Periodic, Bounded),
                  (Periodic, Bounded, Bounded),
                  (Bounded, Periodic, Bounded),
                  (Bounded, Bounded, Bounded))

    @testset "Tupled fills are bitwise per-field fills [$(typeof(arch)), $topology]" for arch in archs, topology in topologies
        grid = halo_test_grid(arch, topology)
        clock = Clock(grid)
        clock.time = 2

        for kwargs in ((;), (; fill_normal_flow_bcs = false))
            individual = tupled_halo_test_fields(grid)
            tupled = tupled_halo_test_fields(grid)
            set_random_interiors!(individual, 1)
            set_random_interiors!(tupled, 1)

            for field in individual
                fill_halo_regions!(field, clock, individual; kwargs...)
            end

            fill_halo_regions!(tupled, clock, tupled; kwargs...)

            for name in keys(individual)
                @test Array(parent(individual[name])) == Array(parent(tupled[name]))
            end
        end

        # Nested tuples are filled by recursion
        individual = tupled_halo_test_fields(grid)
        nested = tupled_halo_test_fields(grid)
        set_random_interiors!(individual, 2)
        set_random_interiors!(nested, 2)
        names = (:c₁, :u₁, :c₂, :w, :reduced)
        foreach(name -> fill_halo_regions!(individual[name]), names)
        fill_halo_regions!(((nested.c₁, nested.u₁), nested.c₂, (; nested.w, nested.reduced)))

        for name in names
            @test Array(parent(individual[name])) == Array(parent(nested[name]))
        end
    end

    @testset "Grouping fields by halo-filling kernels" begin
        grid = halo_test_grid(CPU(), (Periodic, Bounded, Bounded))
        fields = tupled_halo_test_fields(grid)

        @test tupled_fillable(fields.c₁)
        @test tupled_fillable(fields.c₃)
        @test tupled_fillable(fields.w)
        @test !tupled_fillable(fields.time_dependent)
        @test !tupled_fillable(fields.reduced)
        @test !tupled_fillable(fields.windowed)
        @test !tupled_fillable(parent(fields.c₁))

        tupled_fillable_fields = @inferred select_fields(tupled_fillable, values(fields))
        groups = @inferred halo_fill_groups(tupled_fillable_fields)
        @test length(tupled_fillable_fields) == 9
        @test length(groups) == 5
        @test groups[1] === (fields.c₁, fields.c₂, fields.c₃, fields.c₄)
        @test groups[2] === (fields.u₁, fields.u₂)

        halo_fill_groups(tupled_fillable_fields)
        @test (@allocated halo_fill_groups(tupled_fillable_fields)) == 0 skip = Base.JLOptions().opt_level < 2
    end

    @testset "Tupled halo filling does not allocate on CPU" begin
        grid = halo_test_grid(CPU(), (Periodic, Bounded, Bounded))
        fields = tupled_halo_test_fields(grid)
        tupled_fillable_fields = select_fields(tupled_fillable, values(fields))

        fill_halo_regions!(tupled_fillable_fields)
        @test (@allocated fill_halo_regions!(tupled_fillable_fields)) == 0 skip = Base.JLOptions().opt_level < 2
    end

    @testset "Flux boundary conditions strip their condition for halo fills and group with no-flux [$(typeof(arch))]" for arch in archs
        grid = RectilinearGrid(arch; size = (4, 5, 6), halo = (2, 3, 2),
                               x = (0, 1), y = (0, 2), z = (0, 3),
                               topology = (Periodic, Periodic, Bounded))
        bottom_flux = FluxBoundaryCondition((x, y, t, p) -> p.scale * (x + y + t); parameters = (; scale = 2))
        flux_bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center()); bottom = bottom_flux)

        no_flux_field = CenterField(grid)
        flux_field = CenterField(grid; boundary_conditions = flux_bcs)
        @test flux_field.boundary_conditions.bottom.condition.func === bottom_flux.condition.func
        @test flux_field.boundary_conditions.bottom.condition.parameters === bottom_flux.condition.parameters
        @test tupled_fillable(flux_field)
        @test halo_fill_groups((no_flux_field, flux_field)) === ((no_flux_field, flux_field),)

        individual = (CenterField(grid), CenterField(grid; boundary_conditions = flux_bcs))
        tupled = (no_flux_field, flux_field)
        set_random_interiors!(individual, 3)
        set_random_interiors!(tupled, 3)

        foreach(fill_halo_regions!, individual)
        fill_halo_regions!(tupled)

        for (single, batched) in zip(individual, tupled)
            @test Array(parent(single)) == Array(parent(batched))
        end

        # Verify flux tendency evaluation still applies the user's FluxBoundaryCondition closure and parameters
        Gc = CenterField(grid)
        clock = Clock(grid)
        clock.time = 3
        compute_z_bcs!(Gc, flux_field, arch, clock, tuple())
        tendency = Array(interior(Gc))
        Δz = grid.Lz / size(grid, 3)
        xᶜ = Array(xnodes(grid, Center()))
        yᶜ = Array(ynodes(grid, Center()))
        expected_bottom = [2 * (xᶜ[i] + yᶜ[j] + 3) / Δz for i in 1:4, j in 1:5]
        @test tendency[:, :, 1] ≈ expected_bottom
        @test all(iszero, tendency[:, :, 2:end])
    end

    @testset "Large-halo, triply-periodic, and immersed periodic fills [$(typeof(arch)), $FT]" for arch in archs, FT in (Float32, Float64)
        for grid_topology in ((Periodic, Periodic, Bounded), (Periodic, Periodic, Periodic))
            grid = RectilinearGrid(arch, FT; size = (8, 9, 10), halo = (5, 5, 5),
                                   x = (0, 1), y = (0, 2), z = (0, 3), topology = grid_topology)
            individual = (ntuple(_ -> CenterField(grid), 8)..., ZFaceField(grid))
            tupled = (ntuple(_ -> CenterField(grid), 8)..., ZFaceField(grid))
            set_random_interiors!(individual, 4)
            set_random_interiors!(tupled, 4)

            foreach(fill_halo_regions!, individual)
            fill_halo_regions!(tupled)

            Nx, Ny, Nz = size(grid)
            Hx, Hy, Hz = halo_size(grid)
            for (single, batched) in zip(individual, tupled)
                data = Array(parent(batched))
                @test data == Array(parent(single))
                @test data[1:Hx, :, :] == data[Nx+1:Nx+Hx, :, :]
                @test data[Nx+Hx+1:Nx+2Hx, :, :] == data[Hx+1:2Hx, :, :]
                @test data[:, 1:Hy, :] == data[:, Ny+1:Ny+Hy, :]
                @test data[:, Ny+Hy+1:Ny+2Hy, :] == data[:, Hy+1:2Hy, :]
                if grid_topology[3] === Periodic
                    @test data[:, :, 1:Hz] == data[:, :, Nz+1:Nz+Hz]
                    @test data[:, :, Nz+Hz+1:Nz+2Hz] == data[:, :, Hz+1:2Hz]
                end
            end
        end

        underlying = RectilinearGrid(arch, FT; size = (8, 9, 10), halo = (5, 5, 5),
                                     x = (0, 1), y = (0, 2), z = (0, 3),
                                     topology = (Periodic, Periodic, Bounded))
        immersed_grid = ImmersedBoundaryGrid(underlying, GridFittedBottom((x, y) -> FT(0.5)))
        individual = (CenterField(immersed_grid), CenterField(immersed_grid))
        tupled = (CenterField(immersed_grid), CenterField(immersed_grid))
        set_random_interiors!(individual, 5)
        set_random_interiors!(tupled, 5)

        foreach(fill_halo_regions!, individual)
        fill_halo_regions!(tupled)

        Nx, Ny, _ = size(immersed_grid)
        Hx, Hy, _ = halo_size(immersed_grid)
        for (single, batched) in zip(individual, tupled)
            data = Array(parent(batched))
            @test data == Array(parent(single))
            @test data[1:Hx, :, :] == data[Nx+1:Nx+Hx, :, :]
            @test data[Nx+Hx+1:Nx+2Hx, :, :] == data[Hx+1:2Hx, :, :]
            @test data[:, 1:Hy, :] == data[:, Ny+1:Ny+Hy, :]
            @test data[:, Ny+Hy+1:Ny+2Hy, :] == data[:, Hy+1:2Hy, :]
        end
    end

    @testset "Periodic fill with Hz > Nz matches CPU reference [$(typeof(arch)), $FT]" for arch in archs, FT in (Float32, Float64)
        cpu_grid = RectilinearGrid(CPU(), FT; size = (8, 8, 2), halo = (3, 3, 5),
                                   x = (0, 1), y = (0, 1), z = (0, 1),
                                   topology = (Periodic, Periodic, Periodic))
        test_grid = RectilinearGrid(arch, FT; size = (8, 8, 2), halo = (3, 3, 5),
                                    x = (0, 1), y = (0, 1), z = (0, 1),
                                    topology = (Periodic, Periodic, Periodic))
        cpu_fields = (CenterField(cpu_grid), CenterField(cpu_grid))
        single_fields = (CenterField(test_grid), CenterField(test_grid))
        tupled_fields = (CenterField(test_grid), CenterField(test_grid))
        set_random_interiors!(cpu_fields, 6)
        set_random_interiors!(single_fields, 6)
        set_random_interiors!(tupled_fields, 6)

        foreach(fill_halo_regions!, cpu_fields)
        foreach(fill_halo_regions!, single_fields)
        fill_halo_regions!(tupled_fields)

        for (reference, single, batched) in zip(cpu_fields, single_fields, tupled_fields)
            @test Array(parent(single)) == Array(parent(reference))
            @test Array(parent(batched)) == Array(parent(reference))
        end
    end

    @testset "Tupled bottom and top halo filling" begin
        for arch in archs
            grid = halo_test_grid(arch, (Periodic, Periodic, Bounded))
            individual = tupled_halo_test_fields(grid)
            tupled = tupled_halo_test_fields(grid)
            clock = Clock(grid)
            clock.time = 2
            set_random_interiors!(individual, 3)
            set_random_interiors!(tupled, 3)

            for field in individual
                fill_bottom_and_top_halo!(field, clock, individual)
            end
            fill_bottom_and_top_halo!(tupled, clock, tupled)

            for name in keys(individual)
                @test Array(parent(individual[name])) == Array(parent(tupled[name]))
            end

            # Periodic Z topology and heterogeneous tuples containing non-Field no-op entries
            periodic_grid = RectilinearGrid(arch; topology = (Periodic, Periodic, Periodic),
                                            size = (8, 8, 8), halo = (3, 3, 3),
                                            x = (0, 1), y = (0, 1), z = (0, 1))
            periodic_ref = ntuple(_ -> CenterField(periodic_grid), 4)
            periodic_got = ntuple(_ -> CenterField(periodic_grid), 4)
            for n in 1:4
                set!(periodic_ref[n], (x, y, z) -> n * (0.5 + sin(2π * x) * cos(π * z)))
                copyto!(parent(periodic_got[n]), parent(periodic_ref[n]))
                fill_bottom_and_top_halo!(periodic_ref[n])
            end
            fill_bottom_and_top_halo!(periodic_got)
            for n in 1:4
                @test Array(parent(periodic_got[n])) == Array(parent(periodic_ref[n]))
            end

            het = CenterField(grid)
            copyto!(parent(het), parent(individual.c₁))
            Nz = grid.Nz
            het.data[1:grid.Nx, 1:grid.Ny, 0] .= -999
            het.data[1:grid.Nx, 1:grid.Ny, Nz + 1] .= -999
            fill_bottom_and_top_halo!((het, ZeroField(eltype(grid)), ConstantField(one(eltype(grid))), nothing, Ref(1)))
            @test Array(parent(het)) == Array(parent(individual.c₁))
        end

        grid = halo_test_grid(CPU(), (Periodic, Bounded, Bounded))
        fields = tupled_halo_test_fields(grid)
        @test tupled_bottom_and_top_fillable(fields.c₁)
        @test tupled_bottom_and_top_fillable(fields.w)
        @test !tupled_bottom_and_top_fillable(fields.time_dependent)
        @test !tupled_bottom_and_top_fillable(fields.reduced)
        @test !tupled_bottom_and_top_fillable(fields.windowed)

        bt_fields = @inferred select_fields(tupled_bottom_and_top_fillable, values(fields))
        bt_groups = @inferred halo_fill_groups(bt_fields, shares_bottom_and_top_halo_fill)
        @test length(bt_groups) > 0
        fill_bottom_and_top_halo!(bt_fields)
        @test (@allocated fill_bottom_and_top_halo!(bt_fields)) == 0 skip = Base.JLOptions().opt_level < 2

        for (label, mr_grid, init_fn) in (
            ("MultiRegionGrid",
             MultiRegionGrid(RectilinearGrid(CPU(); size = (8, 4, 4), halo = (2, 2, 2),
                                             x = (0, 1), y = (0, 1), z = (0, 1),
                                             topology = (Periodic, Periodic, Bounded));
                             partition = XPartition(2)),
             (x, y, z) -> 1 + 0.5 * z),
            ("YinYangGrid",
             YinYangGrid(CPU(); size = (36, 12, 4), halo = (2, 2, 2), z = (0, 1)),
             (λ, φ, z) -> 1 + 0.5 * z),
        )
            f_mr = CenterField(mr_grid)
            set!(f_mr, init_fn)
            for call_arg in (f_mr, (f_mr, ZeroField()))
                for r in 1:length(f_mr.data)
                    d = getregion(f_mr, r).data
                    Nx_r, Ny_r, Nz_r = size(getregion(mr_grid, r))
                    d[1:Nx_r, 1:Ny_r, -1:0] .= -999
                    d[1:Nx_r, 1:Ny_r, (Nz_r + 1):(Nz_r + 2)] .= -999
                end
                @test fill_bottom_and_top_halo!(call_arg) === nothing
                for r in 1:length(f_mr.data)
                    d = getregion(f_mr, r).data
                    Nx_r, Ny_r, Nz_r = size(getregion(mr_grid, r))
                    @test d[1:Nx_r, 1:Ny_r, 0] == d[1:Nx_r, 1:Ny_r, 1]
                    @test d[1:Nx_r, 1:Ny_r, Nz_r + 1] == d[1:Nx_r, 1:Ny_r, Nz_r]
                end
            end
        end
    end
end
