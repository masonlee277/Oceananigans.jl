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
# A kernel that eliminates while the factors are made, level by level, stores what `compute_factorization!` stores and gets the same factors as one that loads them
@kernel function _eliminate_with_factors!(sum, factors, t, grid, coefficients, tridiagonal_direction, N, makes)
    m₁, m₂ = @index(Global, NTuple)
    β = Solvers.first_pivot!(m₁, m₂, factors, t, grid, coefficients, nothing, tridiagonal_direction, (), makes)
    s = zero(eltype(sum))
    for n in 2:N
        a, β = Solvers.factors_of_level!(m₁, m₂, n, factors, t, grid, coefficients, nothing, tridiagonal_direction, (), β, makes)
        s = a - s / β
    end
    @inbounds sum[m₁, m₂] = s
end

@kernel function _make_factors_of_system!(factors, t, grid, coefficients, tridiagonal_direction, N, makes)
    m₁, m₂ = @index(Global, NTuple)
    Solvers.factors_of_system!(m₁, m₂, N, factors, t, grid, coefficients, nothing, tridiagonal_direction, (), makes)
end

function makes_factors_level_by_level(arch, FT, Nx, Ny, Nz; tridiagonal_direction = ZDirection())
    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(1, 1, 1))
    ArrayType = array_type(arch)
    a, c = ArrayType(rand(FT, Nx, Ny, Nz)), ArrayType(rand(FT, Nx, Ny, Nz))
    b = ArrayType(3 .+ rand(FT, Nx, Ny, Nz))
    solver() = BatchedTridiagonalSolver(grid; lower_diagonal=a, diagonal=b, upper_diagonal=c, tridiagonal_direction, factorized=true)
    expected, made, at_once, untouched, in_registers = solver(), solver(), solver(), solver(), solver()
    for s in (expected, made, at_once, untouched, in_registers), array in (s.factors.a, s.factors.β, s.t)
        fill!(array, -1)
    end
    compute_factorization!(expected)

    N, batch = tridiagonal_direction isa ZDirection ? (Nz, (Nx, Ny)) : tridiagonal_direction isa YDirection ? (Ny, (Nx, Nz)) : (Nx, (Ny, Nz))
    sums = map(((s, makes),) -> begin
        sum = ArrayType(zeros(FT, batch...))
        launch!(arch, grid, KernelParameters(batch, (0, 0)), _eliminate_with_factors!, sum, s.factors, s.t, grid, (a, b, c), tridiagonal_direction, N, makes)
        Array(sum)
    end, ((made, Val(true)), (expected, Val(false)), (in_registers, Solvers.factors_for_solve(true)), (in_registers, Solvers.factors_for_solve(false))))

    @test allequal(sums)
    # Two solves that make a and β in registers store only t, and it is the same
    @test all(==(-1), Array(in_registers.factors.a)) && all(==(-1), Array(in_registers.factors.β))
    @test Array(in_registers.t) == Array(expected.t)
    @test withenv(() -> Solvers.factors_for_solve(true), "AEOLUS_INFRA_DISABLE" => "F207") === Val(true)
    @test Array(made.factors.a) == Array(expected.factors.a)
    @test Array(made.factors.β) == Array(expected.factors.β)
    @test Array(made.t) == Array(expected.t)

    # All levels at once, or nothing
    for (s, makes) in ((at_once, Solvers.factors_for_solve(true)), (untouched, Solvers.factors_for_solve(false)))
        launch!(arch, grid, KernelParameters(batch, (0, 0)), _make_factors_of_system!, s.factors, s.t, grid, (a, b, c), tridiagonal_direction, N, makes)
    end
    arrays(s) = map(Array, (s.factors.a, s.factors.β, s.t))
    @test arrays(at_once) == arrays(expected)
    @test all(array -> all(==(-1), array), arrays(untouched))
end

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

@inline asks_for(i, j, k, grid, faces) = map(face -> @inbounds(face[i, j, k]), faces)

# Marks for groups of 4 columns, the last of which has only one, against marks that the host makes. Then a solve of the marked columns
# only, on top of numbers that the others have to keep
function marked_columns_are_solved(arch, FT, Nx, Ny, Nz, faces)
    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(1, 1, 1))
    N, width = length(faces), 4
    groups = cld(Nx, width)
    marks = zeros(arch, FT, Nx, Ny, Nz) .+ 7
    Solvers.mark_columns!(marks, grid, Val(N), asks_for, map(array_type(arch), faces); width)
    right = [any(faces[n][i, j, k] for i in (width * (g - 1) + 1):min(width * g, Nx), k in 1:(Nz + 1)) for g in 1:groups, j in 1:Ny, n in 1:N]
    Array(marks)[1:groups, :, 1:N] == right || return false

    systems = ntuple(N) do n
        a, c = ntuple(_ -> array_type(arch)(rand(FT, Nx, Ny, Nz-1)), 2)
        Solvers.TridiagonalColumns(a, array_type(arch)(3 .+ rand(FT, Nx, Ny, Nz)), c, array_type(arch)(rand(FT, Nx, Ny, Nz)), nothing, ())
    end
    sizes = (Val(width), Val(2), Val(4))
    before = ntuple(_ -> array_type(arch)(rand(FT, Nx, Ny, Nz)), N)
    all_columns, marked = map(copy, before), map(copy, before)
    Solvers.launch_columns_locally!(all_columns, systems, grid, sizes...)
    Solvers.launch_columns_locally!(marked, systems, grid, sizes...; marks)
    return all(CartesianIndices((Nx, Ny, N))) do I
        i, j, n = Tuple(I)
        expected = right[cld(i, width), j, n] ? all_columns[n] : before[n]
        Array(marked[n])[i, j, :] == Array(expected)[i, j, :]
    end
end

# A sweep for several arrays that marks columns with a zero beside the diagonal: the same solutions, and marks only for these columns
function zero_entries_are_marked(arch, FT, Nx, Ny, Nz, N, zeros_of_a, zeros_of_c)
    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(1, 1, 1))
    a, c = rand(FT, Nx, Ny, Nz-1) .+ 1, rand(FT, Nx, Ny, Nz-1) .+ 1
    foreach(I -> a[I...] = 0, zeros_of_a)
    foreach(I -> c[I...] = -zero(FT), zeros_of_c)
    f = ntuple(_ -> array_type(arch)(rand(FT, Nx, Ny, Nz)), N)
    systems = (Solvers.TridiagonalColumns(array_type(arch)(a), array_type(arch)(3 .+ rand(FT, Nx, Ny, Nz)), array_type(arch)(c), f, nothing, ()),)
    plain, marking = ntuple(_ -> zeros(arch, FT, Nx, Ny, Nz), N), ntuple(_ -> zeros(arch, FT, Nx, Ny, Nz), N)
    marks = zeros(arch, FT, Nx, Ny, max(Nz, N)) .+ 7
    width = 4
    sizes = (Val(width), Val(N + 1), Val(4))
    Solvers.launch_columns_locally!((plain,), systems, grid, sizes...)
    Solvers.launch_columns_locally!((marking,), systems, grid, sizes...; marks_of_zeros = marks)
    right = fill(FT(7), Nx, Ny, max(Nz, N))
    foreach(((i, j, k),) -> right[cld(i, width), j, 1:N] .= 1, (zeros_of_a..., zeros_of_c...))
    return map(Array, plain) == map(Array, marking) && Array(marks) == right
end

# A sweep that asks once a column, on systems of which some have a zero, a tiny pivot, NaN or Inf: every column without a mark has the bits of the
# sweep in global memory, no healthy column has a mark, and `(1, 1)`, whose doubt is planted, has one. Returns how many columns have none
function columns_without_doubt(arch, FT, Nz, N, scratch, width, plant!; rows = 4)
    Nx, Ny = 4width + 1, 7
    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(1, 1, 1))
    healthy = [mod(i + j, 3) != 0 for i in 1:Nx, j in 1:Ny]
    a, b, c = -rand(FT, Nx, Ny, Nz) .- FT(1e-3), 3 .+ rand(FT, Nx, Ny, Nz), -rand(FT, Nx, Ny, Nz) .- FT(1e-3)
    f = ntuple(_ -> randn(FT, Nx, Ny, Nz), N)
    strange() = rand(FT[0, -0.0, NaN, Inf, -Inf, 1e-38, 1e30, -3])
    for x in (a, b, c, f...), I in CartesianIndices(x)
        healthy[I[1], I[2]] || rand() > 2 / Nz || (x[I] = strange())
    end
    healthy[1, 1] = false
    plant!(a, b, c, f)
    on(x) = on_architecture(arch, x)
    systems = (Solvers.TridiagonalColumns(on(a), on(b), on(c), map(on, f), nothing, ()),)
    zero_solutions() = ntuple(_ -> zeros(arch, FT, Nx, Ny, Nz), N)
    expected, ϕ, marks, t = zero_solutions(), zero_solutions(), zeros(arch, FT, Nx, Ny, max(Nz, N)), zeros(arch, FT, Nx, Ny, Nz)
    launch!(arch, grid, :xy, Solvers.solve_batched_tridiagonal_system_kernel!, expected, systems[1].a, systems[1].b, systems[1].c, systems[1].f, t, grid, nothing, (), ZDirection(), nothing)
    Solvers.launch_columns_locally!((ϕ,), systems, grid, Val(width), Val(scratch), Val(rows); marks_of_doubts = marks)
    marked = Array(marks)[:, :, 1]
    has_mark(i, j) = marked[cld(i, width), j] == 1
    solution(ϕ, i, j) = map(x -> reinterpret(FT === Float32 ? UInt32 : UInt64, Array(x)[i, j, :]), ϕ)
    @test all(has_mark(i, j) || solution(ϕ, i, j) == solution(expected, i, j) for i in 1:Nx, j in 1:Ny)
    @test all(!has_mark(i, j) || any(!healthy[l, j] for l in (width * (cld(i, width) - 1) + 1):min(width * cld(i, width), Nx)) for i in 1:Nx, j in 1:Ny)
    @test has_mark(1, 1)
    return count(!has_mark(i, j) for i in 1:Nx, j in 1:Ny)
end

# Zeros of both signs, numbers so small that products of them are subnormal or zero, large ones, and ordinary ones
hostile_numbers(FT, n...) = [rand() < 0.15 ? rand(FT[0, -0.0, 1e-38, -1e-40, 3e-34, 1e30, -1]) : randn(FT) for _ in CartesianIndices(n)]

# How many columns differ between a sweep with all of its scratch in local memory and one that keeps levels 1 to `K` of the partial solutions
# there. With `diagonal = 0` hardly any system is diagonally dominant.
function columns_that_differ_with_split_scratch(arch, FT, Nz, num_rhs, K; in_place, diagonal, D = 8, rows = 4)
    Nx, Ny = 5, 3
    grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(1, 1, 1))
    numbers() = on_architecture(arch, hostile_numbers(FT, Nx, Ny, Nz))
    a, b, c = numbers(), numbers() .+ FT(diagonal), numbers()
    right_hand_sides = ntuple(_ -> numbers(), num_rhs)
    one_or_tuple(x) = num_rhs == 1 ? first(x) : x

    whole, split = map((num_rhs + 1, (num_rhs, K, D))) do scratch
        f = map(copy, right_hand_sides)
        ϕ = in_place ? f : map(f -> fill!(similar(f), NaN), f)
        system = Solvers.TridiagonalColumns(a, b, c, one_or_tuple(f), nothing, ())
        Solvers.launch_columns_locally!((one_or_tuple(ϕ),), (system,), grid, Val(4), Val(scratch), Val(rows))
        cat(map(Array, ϕ)...; dims = 4)
    end
    return count(ij -> !isequal(whole[ij, :, :], split[ij, :, :]), CartesianIndices((Nx, Ny)))
end

# A chip with the memory and registers of an H100
struct TestChip end
Solvers.groups_beside_each_other(::TestChip, width, bytes, registers = 0) =
    min(232448 ÷ (bytes + 1024), 4 * min(16, 512 ÷ max(8, 8cld(registers, 8))) ÷ cld(width, 32))

# Right-hand sides of which nobody can say how much they load
struct LooksFirst{U, V}
    u :: U
    v :: V
end

struct ReadsByValue{U, V}
    u :: U
    v :: V
end

struct TakesRoot{U}
    u :: U
end

Adapt.@adapt_structure LooksFirst
Adapt.@adapt_structure ReadsByValue
Adapt.@adapt_structure TakesRoot
Solvers.get_coefficient(i, j, k, grid, f::LooksFirst, p, tridiagonal_direction, args...) = @inbounds f.u[i, j, k] > 0 ? f.v[i, j, k] : zero(grid)
Solvers.get_coefficient(i, j, k, grid, f::ReadsByValue, p, tridiagonal_direction, args...) = @inbounds f.v[i, j, floor(Int, f.u[i, j, k])]
Solvers.get_coefficient(i, j, k, grid, f::TakesRoot, p, tridiagonal_direction, args...) = @inbounds sqrt(f.u[i, j, k])

# A chip that can have `N` loads on their way at the same time
struct ChipWithLoads{N} end
Oceananigans.Architectures.child_architecture(chip::ChipWithLoads) = chip
Solvers.most_open_loads(::ChipWithLoads{N}) where N = N
Solvers.most_levels_per_block(::ChipWithLoads, alone) = alone ? 8 : 4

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
            makes_factors_level_by_level(arch, FT, 5, 6, 7; tridiagonal_direction)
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
        # one array alone takes 8 levels a round on some chips
        for FT in float_types, Nz in (2, 8, 9, 10, 17, 100, 101)
            @test local_sweep_reproduces_solve(arch, FT, 9, 5, Nz, 1; levels_per_block = 8)
        end
        @test local_sweep_reproduces_solve(arch, Float32, 9, 5, 11, 2; coefficient_type = Float64)

        @testset "Solves of marked columns" begin
            Nx, Ny, Nz = 9, 5, 7
            none() = falses(Nx, Ny, Nz + 1)
            only_at(faces...) = (x = none(); foreach(face -> x[face...] = true, faces); x)
            sparse() = rand(Nx, Ny, Nz + 1) .< 0.02
            for FT in float_types
                @test marked_columns_are_solved(arch, FT, Nx, Ny, Nz, (sparse(), sparse(), sparse()))
                # the ground, the lid, the last column of a group, and the only one of the last group
                @test marked_columns_are_solved(arch, FT, Nx, Ny, Nz, (only_at((2, 1, 1)), only_at((5, 3, Nz + 1)), only_at((4, 2, 3), (9, 5, 4)), none()))
                @test marked_columns_are_solved(arch, FT, Nx, Ny, Nz, (.!none(), none()))
                @test zero_entries_are_marked(arch, FT, Nx, Ny, Nz, 3, (), ())
                # the first and the last row, both beside the diagonal, and more arrays than levels
                @test zero_entries_are_marked(arch, FT, Nx, Ny, Nz, 3, ((2, 1, 1), (9, 5, Nz-1)), ((5, 3, 4),))
                @test zero_entries_are_marked(arch, FT, Nx, Ny, Nz, 8, (), ((6, 2, Nz-1),))
            end
        end

        @testset "Sweeps that ask once a column" begin
            plants = (zero_below = (a, b, c, f) -> a[1, 1, 3] = 0, zero_above = (a, b, c, f) -> c[1, 1, 2] = -0.0,
                      tiny_pivot = (a, b, c, f) -> (a[1, 1, 4] = 1; c[1, 1, 4] = 1; b[1, 1, 4] = 1; b[1, 1, 5] = 1; a[1, 1, 3] = 1e-20; c[1, 1, 3] = 1e-20),
                      not_a_number = (a, b, c, f) -> b[1, 1, 5] = NaN)
            for FT in float_types, plant! in plants, (Nz, N, scratch) in ((6, 1, 2), (7, 3, 4), (11, 2, 3), (100, 1, (1, 67, 8)), (100, 5, (5, 59, 8)), (24, 2, (2, 11, 4)))
                @test columns_without_doubt(arch, FT, Nz, N, scratch, 4, plant!) > 0
                N == 1 && @test columns_without_doubt(arch, FT, Nz, N, scratch, 4, plant!; rows = 8) > 0
            end
        end

        # `K` is such that whole blocks of `D` levels are left for the arrays of the solution
        for FT in float_types, Nz in (10, 17, 40, 64, 99, 100, 101, 128, 137), num_rhs in (1, 4), in_place in (false, true), diagonal in (0, 4)
            for K in unique((Nz - 9, mod1(Nz - 1, 8), mod1(Nz - 1, 8) + 8 * ((Nz - 10) ÷ 16)))
                @test columns_that_differ_with_split_scratch(arch, FT, Nz, num_rhs, K; in_place, diagonal) == 0
                num_rhs == 1 && @test columns_that_differ_with_split_scratch(arch, FT, Nz, num_rhs, K; in_place, diagonal, rows = 8) == 0
            end
        end
        @test columns_that_differ_with_split_scratch(arch, Float32, 24, 2, 11; in_place = true, diagonal = 4, D = 4) == 0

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

    @testset "Levels that a sweep loads at a time" begin
        grid = RectilinearGrid(CPU(); size = (4, 4, 12), extent = (1, 1, 1))
        a, b, c, u, v, w = (CenterField(grid) for _ in 1:6)
        columns(f) = Solvers.TridiagonalColumns(a, b, c, f, nothing, ())
        sum_of(u, v) = LinearCombinationRHS(u, v, 1.0)
        loads(f) = Solvers.loads_per_level(CPU(), columns(f), grid)

        # Three coefficients, and what each right-hand side reads. An array that is there twice is loaded once
        @test loads(u) == 4 && loads((u, v)) == 5 && loads((u, v, w)) == 6
        @test loads(sum_of(u, v)) == 5 && loads((sum_of(u, v), sum_of(u, w))) == 6
        @test loads(ZeroField()) == 3
        # Rows that look at a value before they read another one, that read by a value, or that can't be computed with some numbers
        @test isnothing(loads(LooksFirst(u, v))) && isnothing(loads(ReadsByValue(u, v))) && isnothing(loads(TakesRoot(u)))
        # Too few levels to find it out
        small_grid = RectilinearGrid(CPU(); size = (4, 4, 3), extent = (1, 1, 1))
        @test isnothing(Solvers.loads_per_level(CPU(), columns(u), small_grid))

        # As many levels as fit, one at least and four at most. Of several systems the one with the most loads counts
        levels(chip, systems...) = Solvers.levels_per_block(chip, systems, grid)
        one, two = columns(u), columns((u, v, w))
        @test levels(CPU(), one) == 4
        @test [levels(ChipWithLoads{N}(), one) for N in (1, 4, 8, 15, 16, 100)] == [1, 1, 2, 3, 4, 4]
        @test levels(ChipWithLoads{16}(), two) == levels(ChipWithLoads{16}(), one, two) == 2
        @test Solvers.levels_per_block(ChipWithLoads{1}(), (one,), small_grid) == 4
        # Up to eight, where the chip says so, for a sweep that solves for one array and marks nothing
        @test [Solvers.levels_per_block(ChipWithLoads{N}(), (one,), grid; alone = true) for N in (1, 8, 24, 32, 100)] == [1, 2, 6, 8, 8]
        @test Solvers.levels_per_block(CPU(), (one,), grid; alone = true) == 4
    end

    @testset "Levels of a partial solution in local memory" begin
        column_of(FT, Nz) = RectilinearGrid(CPU(), FT; size=Nz, z=(0, 1), topology=(Flat, Flat, Bounded))
        levels(FT, Nz, fields, registers = 0; options...) = Solvers.levels_in_local_memory(TestChip(), column_of(FT, Nz), 32, fields, registers; options...)
        @test isnothing(Solvers.levels_in_local_memory(CPU(), column_of(Float32, 100), 32, 1))

        # 12 groups in place of 8, and 5 in place of 3
        @test levels(Float32, 100, 1) == levels(Float32, 100, 1, 168) == 43
        @test levels(Float32, 100, 4) == 59
        # with one register more only 8 groups fit, as many as with everything in local memory
        @test isnothing(levels(Float32, 100, 1, 169))
        # 24 groups in place of 16. With 96 registers only 20 of them fit, so more levels stay, and with 104 only the 16
        @test levels(Float32, 50, 1) == 17 && levels(Float32, 50, 1, 96) == 25 && isnothing(levels(Float32, 50, 1, 104))

        # 32 groups in place of 31 aren't worth it
        @test isnothing(levels(Float32, 10, 4))

        # one group more, where it is a quarter more: 5 in place of 4 for five arrays, and nothing else than before for up to four
        @test levels(Float32, 100, 5) == 67 && levels(Float32, 100, 5; one_more = true) == 51
        @test all(levels(Float32, 100, fields, registers; one_more = true) === levels(Float32, 100, fields, registers) for fields in 1:4, registers in (0, 100, 168, 200))

        for FT in (Float32, Float64), Nz in 2:200, fields in 1:5, registers in (0, 100, 168, 200), one_more in (false, true)
            K = levels(FT, Nz, fields, registers; one_more)
            isnothing(K) && continue
            groups(numbers) = Solvers.groups_beside_each_other(TestChip(), 32, 32 * numbers * sizeof(FT), registers)
            @test 1 ≤ K < Nz - 1 && (Nz - 1 - K) % Solvers.levels_per_block_down(TestChip()) == 0
            @test groups(Nz + fields * K) ≥ 1.25groups(Nz + fields * Nz)
            @test 20(Nz + fields * K) ≥ 11Nz * (1 + fields)      # (55 %, in whole numbers)
        end
    end
end
