include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Adapt: Adapt, adapt
using LinearAlgebra
using Oceananigans.Architectures: array_type
using Oceananigans.Grids: XDirection, YDirection, ZDirection
using Oceananigans.Solvers: Solvers
using Oceananigans.Utils: launch!

struct LinearCombinationRHS{U, G, T}
    u⁰ :: U
    G :: G
    Δt :: T
end

Adapt.adapt_structure(to, rhs::LinearCombinationRHS) = LinearCombinationRHS(adapt(to, rhs.u⁰), adapt(to, rhs.G), adapt(to, rhs.Δt))

@inline function Solvers.get_coefficient(i, j, k, grid, rhs::LinearCombinationRHS, p, tridiagonal_direction, args...)
    return @inbounds rhs.u⁰[i, j, k] + rhs.Δt * rhs.G[i, j, k]
end

function can_solve_single_tridiagonal_system(arch, N; tridiagonal_direction=ZDirection())
    ArrayType = array_type(arch)

    a = rand(N-1)
    b = 3 .+ rand(N) # +3 to ensure diagonal dominance.
    c = rand(N-1)
    f = rand(N)

    # Solve the system with backslash on the CPU to avoid scalar operations on the GPU.
    M = Tridiagonal(a, b, c)
    ϕ_correct = M \ f

    # Convert to CuArray if needed.
    a, b, c, f = ArrayType.([a, b, c, f])

    if tridiagonal_direction isa XDirection
        ϕ = reshape(zeros(N), (N, 1, 1)) |> ArrayType
        grid = RectilinearGrid(arch, size=(N, 1, 1), extent=(1, 1, 1))
    elseif tridiagonal_direction isa YDirection
        ϕ = reshape(zeros(N), (1, N, 1)) |> ArrayType
        grid = RectilinearGrid(arch, size=(1, N, 1), extent=(1, 1, 1))
    elseif tridiagonal_direction isa ZDirection
        ϕ = reshape(zeros(N), (1, 1, N)) |> ArrayType
        grid = RectilinearGrid(arch, size=(1, 1, N), extent=(1, 1, 1))
    end

    btsolver = BatchedTridiagonalSolver(grid;
                                        lower_diagonal = a,
                                        diagonal = b,
                                        upper_diagonal = c,
                                        tridiagonal_direction)

    solve!(ϕ, btsolver, f)

    return Array(ϕ[:]) ≈ ϕ_correct
end

function can_solve_batched_tridiagonal_system_with_3D_RHS(arch, Nx, Ny, Nz; tridiagonal_direction = ZDirection())
    ArrayType = array_type(arch)

    N = if tridiagonal_direction isa XDirection
            Nx
        elseif tridiagonal_direction == YDirection()
            Ny
        elseif tridiagonal_direction isa ZDirection
            Nz
        end

    a = rand(N-1)
    b = 3 .+ rand(N) # +3 to ensure diagonal dominance.
    c = rand(N-1)
    f = rand(Nx, Ny, Nz)

    M = Tridiagonal(a, b, c)
    ϕ_correct = zeros(Nx, Ny, Nz)

    # Solve the systems with backslash on the CPU to avoid scalar operations on the GPU.
    if tridiagonal_direction isa XDirection
        for j = 1:Ny, k = 1:Nz
            ϕ_correct[:, j, k] .= M \ f[:, j, k]
        end
    elseif tridiagonal_direction isa YDirection
        for i = 1:Nx, k = 1:Nz
            ϕ_correct[i, :, k] .= M \ f[i, :, k]
        end
    elseif tridiagonal_direction isa ZDirection
        for i = 1:Nx, j = 1:Ny
            ϕ_correct[i, j, :] .= M \ f[i, j, :]
        end
    end

    # Convert to CuArray if needed.
    a, b, c, f = ArrayType.([a, b, c, f])

    grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(1, 1, 1))
    btsolver = BatchedTridiagonalSolver(grid;
                                        lower_diagonal = a,
                                        diagonal = b,
                                        upper_diagonal = c,
                                        tridiagonal_direction)

    ϕ = zeros(Nx, Ny, Nz) |> ArrayType

    solve!(ϕ, btsolver, f)

    return Array(ϕ) ≈ ϕ_correct
end

# Garbage rows have non-finite diagonals and right-hand sides but vanishing couplings, like inactive
# cells across an immersed boundary; the remaining rows must still solve their own, smaller system.
function can_isolate_decoupled_rows(arch, FT, Nx, Ny, Nz; garbage_end = :bottom)
    ArrayType = array_type(arch)

    a = rand(FT, Nx, Ny, Nz-1)
    b = 3 .+ rand(FT, Nx, Ny, Nz) # +3 to ensure diagonal dominance.
    c = rand(FT, Nx, Ny, Nz-1)
    f = rand(FT, Nx, Ny, Nz)

    expected_solution = zeros(FT, Nx, Ny, Nz)
    remaining = falses(Nx, Ny, Nz)

    for i = 1:Nx, j = 1:Ny
        # Every column has a different number of garbage rows, from none to all of them
        m = mod(i - 1 + Nx * (j - 1), Nz + 1)
        garbage_rows   = garbage_end == :bottom ? (1:m) : (Nz-m+1:Nz)
        remaining_rows = garbage_end == :bottom ? (m+1:Nz) : (1:Nz-m)

        for k in garbage_rows
            b[i, j, k] = NaN
            f[i, j, k] = NaN
            k > 1  && (a[i, j, k-1] = 0; c[i, j, k-1] = 0) # couplings between rows k-1 and k
            k < Nz && (a[i, j, k]   = 0; c[i, j, k]   = 0) # couplings between rows k and k+1
        end

        isempty(remaining_rows) && continue
        M = Tridiagonal(a[i, j, remaining_rows[1:end-1]], b[i, j, remaining_rows], c[i, j, remaining_rows[1:end-1]])
        expected_solution[i, j, remaining_rows] .= M \ f[i, j, remaining_rows]
        remaining[i, j, remaining_rows] .= true
    end

    # Convert to CuArray if needed.
    a, b, c, f = ArrayType.([a, b, c, f])

    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(1, 1, 1))
    btsolver = BatchedTridiagonalSolver(grid;
                                        lower_diagonal = a,
                                        diagonal = b,
                                        upper_diagonal = c)

    ϕ = zeros(FT, Nx, Ny, Nz) |> ArrayType
    solve!(ϕ, btsolver, f)
    ϕ = Array(ϕ)

    f₂ = rand(FT, Nx, Ny, Nz)
    f₂[.!remaining] .= FT(NaN)
    f₂ = ArrayType(f₂)
    ϕ₂ = zeros(FT, Nx, Ny, Nz) |> ArrayType
    solve!(ϕ₂, btsolver, f₂)
    ϕ₂ = Array(ϕ₂)

    ψ = (zeros(FT, Nx, Ny, Nz) |> ArrayType, zeros(FT, Nx, Ny, Nz) |> ArrayType)
    solve!(ψ, btsolver, (f, f₂))
    ψ₁, ψ₂ = Array(ψ[1]), Array(ψ[2])

    return all(isfinite, ϕ[remaining]) && ϕ[remaining] ≈ expected_solution[remaining] &&
           all(isfinite, ϕ₂[remaining]) &&
           ψ₁[remaining] == ϕ[remaining] && ψ₂[remaining] == ϕ₂[remaining]
end

function factorized_solve_reproduces_solve(arch, FT, Nx, Ny, Nz; tridiagonal_direction = ZDirection())
    ArrayType = array_type(arch)
    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(1, 1, 1))

    a = ArrayType(rand(FT, Nx, Ny, Nz))
    b = ArrayType(3 .+ rand(FT, Nx, Ny, Nz)) # +3 to ensure diagonal dominance.
    c = ArrayType(rand(FT, Nx, Ny, Nz))

    solver = BatchedTridiagonalSolver(grid; lower_diagonal=a, diagonal=b, upper_diagonal=c, tridiagonal_direction)
    factorized_solver = BatchedTridiagonalSolver(grid; lower_diagonal=a, diagonal=b, upper_diagonal=c,
                                                 tridiagonal_direction, factorized=true)
    compute_factorization!(factorized_solver)

    same = true

    # Several right-hand sides with one factorization
    for _ in 1:3
        f = ArrayType(rand(FT, Nx, Ny, Nz))

        ϕ = zeros(arch, FT, Nx, Ny, Nz)
        solve!(ϕ, solver, f)

        ψ = zeros(arch, FT, Nx, Ny, Nz)
        solve!(ψ, factorized_solver, f)

        # In place: the right-hand side is the solution array
        χ = copy(f)
        solve!(χ, factorized_solver, χ)

        same &= Array(ϕ) == Array(ψ) == Array(χ)
    end

    # Changed coefficients: refactor, then the solution matches the new system
    b .+= 1
    compute_factorization!(factorized_solver)
    f = ArrayType(rand(FT, Nx, Ny, Nz))
    ϕ = zeros(arch, FT, Nx, Ny, Nz)
    ψ = zeros(arch, FT, Nx, Ny, Nz)
    solve!(ϕ, solver, f)
    solve!(ψ, factorized_solver, f)
    same &= Array(ϕ) == Array(ψ)

    return same
end

# A diagonal whose systems can have the identity as their matrix
struct OftenOnes{B}
    b :: B
end

Adapt.adapt_structure(to, diagonal::OftenOnes) = OftenOnes(adapt(to, diagonal.b))
Solvers.can_be_identity(::OftenOnes) = true
@inline Solvers.get_coefficient(i, j, k, grid, diagonal::OftenOnes, p, tridiagonal_direction, args...) = @inbounds diagonal.b[i, j, k]

# Every fourth system has the identity as its matrix, and the others differ from it in all rows, in the first or in the last two
function leaves_out_identity_systems(arch, FT, Nx, Ny, Nz; tridiagonal_direction = ZDirection(), disabled = "", leave_out_identity = true)
    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(1, 1, 1))
    a, b, c = zeros(FT, Nx, Ny, Nz), ones(FT, Nx, Ny, Nz), zeros(FT, Nx, Ny, Nz)
    dimension = tridiagonal_direction isa XDirection ? 1 : tridiagonal_direction isa YDirection ? 2 : 3
    N = size(grid, dimension)
    for index in CartesianIndices(b)
        n = index[dimension]
        kind = mod(sum(Tuple(index)) - n, 4)
        coupled = kind == 1 || kind == 2 && n == 1 || kind == 3 && n == N - 1
        coupled && (a[index] = rand(FT); c[index] = rand(FT))
        (kind == 1 || kind == 3 && n == N) && (b[index] = 3 + rand(FT))
    end
    a, b, c = on_architecture(arch, a), OftenOnes(on_architecture(arch, b)), on_architecture(arch, c)

    solver = BatchedTridiagonalSolver(grid; lower_diagonal=a, diagonal=b, upper_diagonal=c, tridiagonal_direction)
    factorized_solver = withenv("AEOLUS_INFRA_DISABLE" => disabled) do
        BatchedTridiagonalSolver(grid; lower_diagonal=a, diagonal=b, upper_diagonal=c, tridiagonal_direction, factorized=true, leave_out_identity)
    end

    # What isn't stored must not be read
    foreach(factor -> fill!(factor, NaN), (factorized_solver.factors.β, factorized_solver.factors.a, factorized_solver.t))
    compute_factorization!(factorized_solver)
    left_out = count(isnan, Array(factorized_solver.factors.β)) ÷ N

    f = on_architecture(arch, rand(FT, Nx, Ny, Nz))
    ϕ, ψ, ψ₁, ψ₂ = ntuple(_ -> zeros(arch, FT, Nx, Ny, Nz), 4)
    solve!(ϕ, solver, f)
    solve!(ψ, factorized_solver, f)
    solve!((ψ₁, ψ₂), factorized_solver, (f, f))
    return left_out, all(ψ -> Array(ψ) == Array(ϕ), (ψ, ψ₁, ψ₂))
end

function multi_rhs_tuple_solve_reproduces_solve(arch, FT, Nx, Ny, Nz, num_rhs; tridiagonal_direction = ZDirection(), factorized = false)
    ArrayType = array_type(arch)
    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(1, 1, 1))

    a = ArrayType(rand(FT, Nx, Ny, Nz))
    b = ArrayType(3 .+ rand(FT, Nx, Ny, Nz))
    c = ArrayType(rand(FT, Nx, Ny, Nz))

    solver = BatchedTridiagonalSolver(grid; lower_diagonal=a, diagonal=b, upper_diagonal=c,
                                      tridiagonal_direction, factorized)
    factorized && compute_factorization!(solver)

    rhs_tuple = ntuple(_ -> ArrayType(rand(FT, Nx, Ny, Nz)), num_rhs)
    references = map(rhs_tuple) do f
        ϕ = zeros(arch, FT, Nx, Ny, Nz)
        solve!(ϕ, solver, f)
        Array(ϕ)
    end

    # Out-of-place tuple solve
    solutions = ntuple(_ -> zeros(arch, FT, Nx, Ny, Nz), num_rhs)
    solve!(solutions, solver, rhs_tuple)

    # In-place tuple solve
    in_place = map(copy, rhs_tuple)
    solve!(in_place, solver, in_place)

    return all(n -> Array(solutions[n]) == references[n] && Array(in_place[n]) == references[n], 1:num_rhs)
end

function multi_rhs_lazy_tuple_solve_reproduces_solve(arch, FT, Nx, Ny, Nz, num_rhs; tridiagonal_direction = ZDirection(), factorized = false)
    ArrayType = array_type(arch)
    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(1, 1, 1))

    a = ArrayType(rand(FT, Nx, Ny, Nz))
    b = ArrayType(3 .+ rand(FT, Nx, Ny, Nz))
    c = ArrayType(rand(FT, Nx, Ny, Nz))

    solver = BatchedTridiagonalSolver(grid; lower_diagonal=a, diagonal=b, upper_diagonal=c,
                                      tridiagonal_direction, factorized)
    factorized && compute_factorization!(solver)

    Δt = FT(0.25)
    u0s = ntuple(_ -> ArrayType(rand(FT, Nx, Ny, Nz)), num_rhs)
    Gs  = ntuple(_ -> ArrayType(rand(FT, Nx, Ny, Nz)), num_rhs)
    materialized = ntuple(n -> u0s[n] .+ Δt .* Gs[n], num_rhs)
    lazy = ntuple(n -> LinearCombinationRHS(u0s[n], Gs[n], Δt), num_rhs)

    references = map(materialized) do f
        ϕ = zeros(arch, FT, Nx, Ny, Nz)
        solve!(ϕ, solver, f)
        Array(ϕ)
    end

    # Out-of-place lazy tuple solve
    solutions = ntuple(_ -> zeros(arch, FT, Nx, Ny, Nz), num_rhs)
    solve!(solutions, solver, lazy)

    # In-place aliased lazy tuple solve (ϕ[n] === rhs[n].u⁰)
    aliased = map(copy, u0s)
    aliased_lazy = ntuple(n -> LinearCombinationRHS(aliased[n], Gs[n], Δt), num_rhs)
    solve!(aliased, solver, aliased_lazy)

    # Mixed tuple combining a materialized array with lazy RHS objects
    mixed_ok = true
    if num_rhs >= 2
        mixed = ntuple(_ -> zeros(arch, FT, Nx, Ny, Nz), num_rhs)
        mixed_rhs = (materialized[1], Base.tail(lazy)...)
        solve!(mixed, solver, mixed_rhs)
        mixed_ok = all(n -> Array(mixed[n]) == references[n], 1:num_rhs)
    end

    return mixed_ok && all(n -> Array(solutions[n]) == references[n] && Array(aliased[n]) == references[n], 1:num_rhs)
end

# Launch both sweeps, with the scratch in local and in global memory, whichever of them `solve!` takes on `arch`
function local_sweep_reproduces_solve(arch, FT, Nx, Ny, Nz, num_rhs; levels_per_block = 4, coefficient_type = FT)
    ArrayType = array_type(arch)
    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(1, 1, 1))
    t = zeros(arch, FT, Nx, Ny, Nz)
    zero_solutions(M) = ntuple(_ -> zeros(arch, FT, Nx, Ny, Nz), M)
    sizes(M) = (Val(4), Val(M + 1), Val(levels_per_block))

    # Two systems with other matrices and numbers of right-hand sides
    systems = map((num_rhs, 2)) do M
        a, c = ntuple(_ -> ArrayType(rand(coefficient_type, Nx, Ny, Nz-1)), 2)
        b = ArrayType(3 .+ rand(coefficient_type, Nx, Ny, Nz))
        f = ntuple(_ -> ArrayType(rand(coefficient_type, Nx, Ny, Nz)), M)
        Solvers.TridiagonalColumns(a, b, c, f, nothing, ())
    end
    solutions = map(systems) do (; a, b, c, f)
        ϕ = zero_solutions(length(f))
        launch!(arch, grid, :xy, Solvers.solve_batched_tridiagonal_system_kernel!, ϕ, a, b, c, f, t, grid, nothing, (), ZDirection(), nothing)
        map(Array, ϕ)
    end

    alone = zero_solutions(num_rhs)
    Solvers.launch_columns_locally!((alone,), systems[1:1], grid, sizes(num_rhs)...)
    batch = map(system -> zero_solutions(length(system.f)), systems)
    Solvers.launch_columns_locally!(batch, systems, grid, sizes(max(num_rhs, 2))...)

    return map(Array, alone) == solutions[1] && all(map((ϕ, solution) -> map(Array, ϕ) == solution, batch, solutions))
end

@testset "Batched tridiagonal solvers" begin
    @testset "Batched tridiagonal solver [$arch]" for arch in archs
        for Nx in [3, 8], Ny in [5, 16], Nz in [8, 11]
            @test can_solve_batched_tridiagonal_system_with_3D_RHS(arch, Nx, Ny, Nz)
        end

        for Nz in [8, 11], tridiagonal_direction in (XDirection(), YDirection(), ZDirection())
            @test can_solve_single_tridiagonal_system(arch, Nz; tridiagonal_direction)
        end

        for Nx in [3, 8], Ny in [5, 16], Nz in [8, 11]
            for tridiagonal_direction in (XDirection(), YDirection(), ZDirection())
                @test can_solve_batched_tridiagonal_system_with_3D_RHS(arch, Nx, Ny, Nz; tridiagonal_direction)
            end
        end

        for FT in float_types, Nx in [3, 8], Ny in [5, 16], Nz in [8, 11], garbage_end in (:bottom, :top)
            @test can_isolate_decoupled_rows(arch, FT, Nx, Ny, Nz; garbage_end)
        end

        @test_throws ArgumentError compute_factorization!(BatchedTridiagonalSolver(RectilinearGrid(arch, size=(2, 2, 2), extent=(1, 1, 1));
                                                                                   lower_diagonal=zeros(1), diagonal=ones(2), upper_diagonal=zeros(1)))

        for FT in float_types, tridiagonal_direction in (XDirection(), YDirection(), ZDirection())
            @test factorized_solve_reproduces_solve(arch, FT, 5, 6, 7; tridiagonal_direction)
        end

        for FT in float_types, tridiagonal_direction in (XDirection(), YDirection(), ZDirection())
            left_out, same = leaves_out_identity_systems(arch, FT, 8, 8, 8; tridiagonal_direction)
            @test same
            @test arch isa GPU || left_out == 16 # a warp leaves out all of its systems or none
            @test leaves_out_identity_systems(arch, FT, 8, 8, 8; tridiagonal_direction, disabled = "F36") == (0, true)
            # Without the request all factors are there, for kernels that read them without asking
            @test leaves_out_identity_systems(arch, FT, 8, 8, 8; tridiagonal_direction, leave_out_identity = false) == (0, true)
        end

        for FT in float_types, tridiagonal_direction in (XDirection(), YDirection(), ZDirection()), factorized in (false, true), num_rhs in (1, 4)
            @test multi_rhs_tuple_solve_reproduces_solve(arch, FT, 5, 6, 7, num_rhs; tridiagonal_direction, factorized)
            @test multi_rhs_lazy_tuple_solve_reproduces_solve(arch, FT, 5, 6, 7, num_rhs; tridiagonal_direction, factorized)
        end

        for FT in float_types, Nz in (2, 5, 6, 11), num_rhs in (1, 3)
            @test local_sweep_reproduces_solve(arch, FT, 9, 5, Nz, num_rhs)
        end
        @test local_sweep_reproduces_solve(arch, Float64, 9, 5, 11, 1; levels_per_block = 2)
        @test local_sweep_reproduces_solve(arch, Float32, 9, 5, 11, 2; coefficient_type = Float64)

        let grid = RectilinearGrid(arch, size=(2, 2, 3), extent=(1, 1, 1)),
            FT = eltype(grid),
            solver = BatchedTridiagonalSolver(grid;
                                              lower_diagonal = on_architecture(arch, zeros(FT, 2)),
                                              diagonal       = on_architecture(arch, ones(FT, 3)),
                                              upper_diagonal = on_architecture(arch, zeros(FT, 2))),
            a = zeros(arch, FT, 2, 2, 3)
            @test isnothing(solve!((), solver, ()))
            @test_throws ArgumentError solve!((a,), solver, (a, a))
            @test_throws ArgumentError solve!((a,), solver, a)
            @test_throws ArgumentError solve!(a, solver, (a,))
        end
    end
end
