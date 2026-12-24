include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Adapt: Adapt
using CanonicalDeviceArrays: canonical_arrays_enabled, fills_whole_sectors, rows_begin_at_lines
using CUDA: CUDA
using GPUArraysCore: AbstractGPUArray
using KernelAbstractions: KernelAbstractions, @atomic, @index, @kernel
using KernelAbstractions.NDIteration: NDIteration, StaticSize
using OffsetArrays: OffsetArrays
using Test: @inferred, @test, @test_throws, @testset, detect_ambiguities

using Oceananigans: Oceananigans, CPU, Center, CenterField, Field, GPU, Periodic, RectilinearGrid,
                    compute!, fill_halo_regions!, interior, set!
using Oceananigans.AbstractOperations: Average
using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: periodic_fill_width
using Oceananigans.Grids: Grids
using Oceananigans.Utils: KernelParameters, Utils, launch!

const CUDAExt = Base.get_extension(Oceananigans, :OceananigansCUDAExt)

@testset "Optimizations switched on and off by the environment" begin
    withenv("AEOLUS_INFRA_DISABLE" => " F16, F36 ", "AEOLUS_INFRA_ENABLE" => "F1, F11") do
        @test Utils.switched_off.(["F16", "F36", "F3", "F11"]) == [true, true, false, false]
        @test Utils.switched_on.(["F1", "F11", "F3", "F16"]) == [true, true, false, false]
    end
end

@testset "Launches know the types of their arguments" begin
    # `Core.Box` holds a variable that a closure captures and that is assigned more than once
    launch_bodies = Base.bodyfunction.(methods(Utils._launch!))
    @test !any(code -> occursin("Core.Box", string(code)), mapreduce(code_lowered, vcat, launch_bodies))
end

@testset "Scoped field layout and VMM configuration" begin
    @test Grids.current_field_layout() === nothing

    result = Grids.with_field_layout(:aligned_pitched; compressed = true) do
        outer = Grids.current_field_layout()
        inner = Grids.with_field_layout(:column_blocked; compressed = false) do
            Grids.current_field_layout()
        end
        (outer, inner, Grids.current_field_layout())
    end

    @test result[1] == (layout = :aligned_pitched, compressed = true)
    @test result[2] == (layout = :column_blocked, compressed = false)
    @test result[3] == (layout = :aligned_pitched, compressed = true)
    @test Grids.current_field_layout() === nothing

    @test_throws ErrorException Grids.with_field_layout(:column_blocked) do
        error("unwind test")
    end
    @test Grids.current_field_layout() === nothing
    @test_throws ArgumentError Grids.with_field_layout(() -> nothing, :invalid_layout)

    old_layout = Grids.gpu_layout_mode()
    old_vmm = Grids.vmm_compress_mode()
    try
        @test Grids.set_gpu_layout_mode!(:aligned_pitched) === :aligned_pitched
        @test Grids.gpu_layout_mode() === :aligned_pitched
        @test Grids.set_gpu_layout_mode!(:column_blocked) === :column_blocked
        @test Grids.set_gpu_layout_mode!(:legacy) === :legacy
        @test_throws ArgumentError Grids.set_gpu_layout_mode!(:bogus)

        @test Grids.set_vmm_compress_mode!(:sel48) === :sel48
        @test Grids.vmm_compress_mode() === :sel48
        @test Grids.set_vmm_compress_mode!(:sel72) === :sel72
        @test Grids.set_vmm_compress_mode!(:all) === :all
        @test Grids.set_vmm_compress_mode!(:off) === :off
        @test_throws ArgumentError Grids.set_vmm_compress_mode!(:bogus)
    finally
        Grids.set_gpu_layout_mode!(old_layout)
        Grids.set_vmm_compress_mode!(old_vmm)
    end

    grid = RectilinearGrid(CPU(); size = (8, 6, 4), extent = (1, 1, 1), halo = (2, 2, 2))
    cb_cpu = Grids.allocate_column_blocked_data(grid, (Center(), Center(), Center()))
    vmm_cpu = Grids.allocate_vmm_field_data(grid, (Center(), Center(), Center()))
    @test size(cb_cpu) == (12, 10, 8)
    @test size(vmm_cpu) == (12, 10, 8)
    @test OffsetArrays.offsets(cb_cpu) == (-2, -2, -2)
end

@testset "AlignedPitchedOffsetArray 3D parent and (0,0,0) pre-offset contracts" begin
    for (FT, dims, offs) in ((Float32, (26, 14, 10), (-5, -5, -5)),
                             (Float32, (32, 8, 6), (0, 0, 0)),
                             (Float32, (16, 8, 6), (3, 3, 3)),
                             (Float64, (20, 10, 8), (-3, -3, -3)))
        p = Utils.aligned_pitch_params(FT, dims, offs)
        row_alignment = rows_begin_at_lines() ? 128 : 64
        @test p.SX * sizeof(FT) % row_alignment == 0
        @test (p.PadHead - offs[1]) % p.align_elems == 0

        origin_111 = Utils.aligned_origin_111_elem(Val(p.S), Val(p.SX), Val(p.O), Val(p.PadHead))
        @test origin_111 * sizeof(FT) % row_alignment == 0

        a = Utils.AlignedPitchedOffsetArray(Vector{FT}, FT, dims, offs)
        pa = parent(a)
        @test pa isa AbstractArray{FT, 3}
        @test size(a) == dims
        @test size(pa) == dims
        @test axes(pa) == Base.OneTo.(dims)
        @test OffsetArrays.offsets(a) == offs

        ref = Array{FT, 3}(undef, dims...)
        origin_000 = Utils.aligned_origin_000_elem(Val(p.S), Val(p.SX), Val(p.O), Val(p.PadHead))
        for k in axes(a, 3), j in axes(a, 2), i in axes(a, 1)
            val = convert(FT, i * 100 + j * 10 + k)
            a[i, j, k] = val
            ref[i - offs[1], j - offs[2], k - offs[3]] = val
            expected_zero_based = Utils.aligned_storage_index(a, i, j, k) - 1
            preoffset_zero_based = origin_000 + (i + p.SX * (j + dims[2] * k))
            @test preoffset_zero_based == expected_zero_based
        end

        @test Array(pa) == ref
        for kp in 1:dims[3], jp in 1:dims[2], ip in 1:dims[1]
            @test pa[ip, jp, kp] == ref[ip, jp, kp]
            @test pa[ip, jp, kp] == a[ip + offs[1], jp + offs[2], kp + offs[3]]
        end

        # similar, fill!, copy, zero, same-layout & cross-layout copyto!, broadcasting
        psim = similar(pa)
        @test typeof(psim) == typeof(pa)
        @test size(psim) == dims
        fill!(psim, convert(FT, 7))
        @test all(==(convert(FT, 7)), Array(psim))

        pdiff = similar(pa, Int, (4, 5))
        @test pdiff isa Array{Int, 2}
        @test size(pdiff) == (4, 5)

        copyto!(psim, pa)
        @test Array(psim) == ref

        other = Utils.AlignedPitchedOffsetArray(Vector{FT}, FT, dims, offs)
        copyto!(parent(other), ref)
        @test Array(parent(other)) == ref

        bc_dst = similar(pa)
        bc_dst .= convert(FT, 2) .* pa .+ convert(FT, 1)
        @test Array(bc_dst) == convert(FT, 2) .* ref .+ convert(FT, 1)

        acopy = copy(a)
        @test Array(parent(acopy)) == ref
        azero = zero(a)
        @test all(iszero, Array(parent(azero)))

        # Synthetic device pointer and exact alias_extent bounds (including negative origin_000)
        es = Base.aligned_sizeof(FT)
        base_addr = UInt(0x0000_7f00_0040_0000)
        ptr_000 = Core.LLVMPtr{FT, CUDA.AS.Global}(base_addr + reinterpret(UInt, origin_000 * es))
        dev = Utils.AlignedPitchedDeviceArray{FT, p.S, p.SX, p.O, p.PadHead, CUDA.AS.Global}(ptr_000)
        pdev = parent(dev)
        @test pdev isa Utils.AlignedPitchedParent3DDev{FT, p.S, p.SX, p.O, p.PadHead, CUDA.AS.Global}
        @test UInt(pointer(pdev)) == base_addr
        @test size(pdev) == dims

        if CUDAExt.HAS_CUDA_ALIAS_HOOKS
            @test CUDA.CUDACore.alias_pointer_offset(typeof(dev)) == 0
            @test CUDA.CUDACore.alias_pointer_offset(typeof(pdev)) == 0
            lo, hi = CUDA.CUDACore.alias_extent(dev)
            @test lo == base_addr
            @test hi == base_addr + UInt(p.total_len * es)
            plo, phi = CUDA.CUDACore.alias_extent(pdev)
            @test (plo, phi) == (lo, hi)
        end

        if CUDAExt.HAS_CUDA_STREAMING_ALIGNED
            @test CUDA.CUDACore.alias_streaming_aligned(dev)
            expected_parent_aligned = ((p.PadHead * es) % 32) == 0
            @test CUDA.CUDACore.alias_streaming_aligned(pdev) == expected_parent_aligned
        end

        @test which(getindex, (typeof(dev), Int, Int, Int)).module === Utils
        @test which(setindex!, (typeof(dev), FT, Int, Int, Int)).module === Utils
        @test which(getindex, (typeof(pdev), Int, Int, Int)).module === Utils
        @test which(setindex!, (typeof(pdev), FT, Int, Int, Int)).module === Utils
        if CUDAExt.HAS_CUDA_CONST_DEVICE_ARRAY
            cdev = CUDA.ConstDeviceArray{FT, 3, CUDA.AS.Global, typeof(dev)}(dev)
            cpdev = CUDA.ConstDeviceArray{FT, 3, CUDA.AS.Global, typeof(pdev)}(pdev)
            @test which(getindex, (typeof(cdev), Int, Int, Int)).module === CUDAExt
            @test which(getindex, (typeof(cpdev), Int, Int, Int)).module === CUDAExt
        end

        @test Utils.coarsened_byte_alignment(FT, Val(p.SX), Val(p.O[1]), Val(p.PadHead), Val(4)) === Val(4 * es)
    end
end

@testset "ColumnBlockedOffsetArray 3D parent and cross-layout contracts" begin
    for (FT, dims, offs) in ((Float32, (26, 14, 10), (-5, -5, -5)),
                             (Float32, (32, 8, 6), (0, 0, 0)),
                             (Float32, (16, 8, 6), (3, 3, 3)))
        p = Utils.column_blocked_params(dims, offs; W = 32)
        @test ((1 + p.OX) & 31) == 0
        if offs == (0, 0, 0) && dims[1] % 32 == 0
            @test p.total_len == prod(dims)
        end

        cb = Utils.ColumnBlockedOffsetArray(Vector{FT}, FT, dims, offs; W = 32)
        pcb = parent(cb)
        @test pcb isa AbstractArray{FT, 3}
        @test size(cb) == dims
        @test size(pcb) == dims
        @test axes(pcb) == Base.OneTo.(dims)
        @test OffsetArrays.offsets(cb) == offs

        ref = Array{FT, 3}(undef, dims...)
        for k in axes(cb, 3), j in axes(cb, 2), i in axes(cb, 1)
            val = convert(FT, i * 37 + j * 13 + k)
            cb[i, j, k] = val
            ref[i - offs[1], j - offs[2], k - offs[3]] = val
        end

        @test Array(pcb) == ref
        for kp in 1:dims[3], jp in 1:dims[2], ip in 1:dims[1]
            @test pcb[ip, jp, kp] == ref[ip, jp, kp]
            @test pcb[ip, jp, kp] == cb[ip + offs[1], jp + offs[2], kp + offs[3]]
        end

        # Cross-layout copyto! between AlignedPitchedParent3D and ColumnBlockedParent3D
        ap = Utils.AlignedPitchedOffsetArray(Vector{FT}, FT, dims, offs)
        copyto!(parent(ap), pcb)
        @test Array(parent(ap)) == ref

        cb2 = similar(pcb)
        @test typeof(cb2) == typeof(pcb)
        copyto!(cb2, parent(ap))
        @test Array(cb2) == ref

        bc_cb = similar(pcb)
        bc_cb .= convert(FT, 3) .* pcb .- convert(FT, 2)
        @test Array(bc_cb) == convert(FT, 3) .* ref .- convert(FT, 2)

        # Synthetic device pointer & alias_extent checks
        es = Base.aligned_sizeof(FT)
        base_addr = UInt(0x0000_7f00_0080_0000)
        ptr = Core.LLVMPtr{FT, CUDA.AS.Global}(base_addr)
        dev = Utils.ColumnBlockedDeviceArray{FT, p.W, p.S, p.TZ, p.NBX, p.OX, p.OY, p.OZ, p.O, CUDA.AS.Global}(ptr)
        pdev = parent(dev)
        @test pdev isa Utils.ColumnBlockedParent3DDev{FT, p.W, p.S, p.TZ, p.NBX, p.OX + p.O[1], p.OY + p.O[2], p.OZ + p.O[3], CUDA.AS.Global}
        @test UInt(pointer(pdev)) == base_addr

        if CUDAExt.HAS_CUDA_ALIAS_HOOKS
            @test CUDA.CUDACore.alias_pointer_offset(typeof(dev)) == 0
            @test CUDA.CUDACore.alias_pointer_offset(typeof(pdev)) == 0
            lo, hi = CUDA.CUDACore.alias_extent(dev)
            @test (lo, hi) == (base_addr, base_addr + UInt(p.total_len * es))
            @test CUDA.CUDACore.alias_extent(pdev) == (lo, hi)
        end

        if CUDAExt.HAS_CUDA_STREAMING_ALIGNED
            @test CUDA.CUDACore.alias_streaming_aligned(dev)
            expected_parent_aligned = ((1 + p.OX + p.O[1]) & (p.W - 1)) == 0
            @test CUDA.CUDACore.alias_streaming_aligned(pdev) == expected_parent_aligned
        end

        @test which(getindex, (typeof(dev), Int, Int, Int)).module === Utils
        @test which(setindex!, (typeof(dev), FT, Int, Int, Int)).module === Utils
        @test which(getindex, (typeof(pdev), Int, Int, Int)).module === Utils
        @test which(setindex!, (typeof(pdev), FT, Int, Int, Int)).module === Utils
        if CUDAExt.HAS_CUDA_CONST_DEVICE_ARRAY
            cdev = CUDA.ConstDeviceArray{FT, 3, CUDA.AS.Global, typeof(dev)}(dev)
            cpdev = CUDA.ConstDeviceArray{FT, 3, CUDA.AS.Global, typeof(pdev)}(pdev)
            @test which(getindex, (typeof(cdev), Int, Int, Int)).module === CUDAExt
            @test which(getindex, (typeof(cpdev), Int, Int, Int)).module === CUDAExt
        end
    end

    # Oceananigans Field integration: interior, set!, and periodic halo fill via 3D parent()
    grid = RectilinearGrid(CPU(), Float32; size = (10, 8, 6), extent = (1, 1, 1), halo = (3, 3, 3),
                           topology = (Periodic, Periodic, Periodic))
    Tsz = Grids.total_size((Center(), Center(), Center()), Grids.topology(grid), size(grid), Grids.halo_size(grid))
    offs = (-3, -3, -3)

    for data in (Utils.AlignedPitchedOffsetArray(Vector{Float32}, Float32, Tsz, offs),
                 Utils.ColumnBlockedOffsetArray(Vector{Float32}, Float32, Tsz, offs))
        f = CenterField(grid; data)
        set!(f, (x, y, z) -> sin(Float32(2π) * x) + cos(Float32(2π) * y) + z)
        fill_halo_regions!(f)
        @test size(interior(f)) == size(grid)
        @test f[0, 1, 1] == f[10, 1, 1]
        @test f[11, 1, 1] == f[1, 1, 1]
        @test f[1, 0, 1] == f[1, 8, 1]
        @test f[1, 1, 0] == f[1, 1, 6]
    end
end

# Operations on the 3D parents and on views of them have to agree with the same operations on an `Array`
function test_layout_operations(Layout, Storage)
    dims, offs = (26, 14, 10), (-5, -5, -5)
    values = reshape(Float32.(1:prod(dims)), dims)
    p = copyto!(parent(Layout(Storage, Float32, dims, offs)), values)
    ref = copy(values)

    # GPUArrays' reductions take minutes to compile for the CPU
    Storage <: Array || @test all(Array(sum(p; dims)) == sum(ref; dims) for dims in 1:3)

    for window in ((:, :, :), (6:21, 6:9, 6:7), (4, 5, :))
        x, xref = view(p, window...), view(ref, window...)
        @test Array(x) == collect(x) == copyto!(similar(xref), x) == xref
        @test Array(x .+ 1) == xref .+ 1

        if !(Storage <: Array)
            @test sum(x) == sum(xref)
            @test extrema(x) == extrema(xref)
            @test all(Array(sum(x; dims)) == sum(xref; dims) for dims in 1:ndims(x))
            @test mapreduce(-, +, x, x) == 0
            @test x == x
        end

        # a write through a view changes the elements of the view only
        for write! in (y -> y .= 3 .* y .+ 1, y -> map!(-, y, y), y -> copyto!(y, Array(y) .+ 1), y -> fill!(y, 2))
            write!(x)
            write!(xref)
            @test Array(p) == ref
        end
    end
    return nothing
end

# Generic code computes addresses from strides, but what these parents wrap starts with padding or is in blocks
@testset "3D parents have no strides" begin
    for Layout in (Utils.AlignedPitchedOffsetArray, Utils.ColumnBlockedOffsetArray)
        p = parent(Layout(Vector{Float32}, Float32, (26, 14, 10), (-5, -5, -5)))
        for x in (p, view(p, :, :, :), view(p, 6:21, 6:9, 6:7), reshape(p, :))
            @test_throws MethodError strides(x)
            @test_throws MethodError stride(x, 1)
        end
    end
end

@testset "Operations on 3D parents and views of them" begin
    storages = CUDA.functional() ? (Vector{Float32}, CUDA.CuVector{Float32}) : (Vector{Float32},)
    for Layout in (Utils.AlignedPitchedOffsetArray, Utils.ColumnBlockedOffsetArray), Storage in storages
        test_layout_operations(Layout, Storage)
    end
end

# LLVM IR that Julia cannot parse compiles to an error
@testset "Aligned device pointers" begin
    p = Core.LLVMPtr{Float32, CUDA.AS.Global}(UInt(0x0000_7f00_0100_0000))
    @test Utils.assume_align_global(p, Val(32)) === p
end

@testset "AoSoA32z, AoS2ColumnBlocked, and ConstZMetricTable" begin
    dims = (16, 6, 8)
    offs = (-2, -2, -2)

    aosoa = Utils.AoSoA32zTupleArray{Float32, 4}(Vector{Float32}, dims, offs; W = 32)
    s2 = Utils.field_view(aosoa, Val(2))
    s4 = Utils.field_view(aosoa, Val(4))
    aosoa[1, 1, 1] = (1f0, 2f0, 3f0, 4f0)
    @test aosoa[1, 1, 1] == (1f0, 2f0, 3f0, 4f0)
    @test s2[1, 1, 1] == 2f0
    @test s4[1, 1, 1] == 4f0
    s2[3, 2, 1] = 9f0
    @test aosoa[3, 2, 1] == (0f0, 9f0, 0f0, 0f0)

    if CUDAExt.HAS_CUDA_ALIAS_HOOKS
        base_addr = UInt(0x0000_7f00_0100_0000)
        p = Utils.aosoa32z_params(dims, offs, 4; W = 32)
        tdev = Utils.AoSoA32zDeviceTupleArray{Float32, 4, p.W, p.S, p.TZ, p.NBX, p.OX, p.OY, p.OZ, p.O, CUDA.AS.Global}(
            Core.LLVMPtr{Float32, CUDA.AS.Global}(base_addr))
        sdev = Utils.field_view(tdev, Val(3))
        @test length(tdev) == prod(dims)
        @test length(sdev) == prod(dims)
        @test axes(tdev) == axes(aosoa)
        @test axes(sdev) == axes(s2)
        @test UInt(pointer(tdev)) == base_addr
        @test which(getindex, (typeof(tdev), Int, Int, Int)).module === Utils
        @test which(setindex!, (typeof(tdev), NTuple{4, Float32}, Int, Int, Int)).module === Utils
        @test which(getindex, (typeof(sdev), Int, Int, Int)).module === Utils
        @test which(setindex!, (typeof(sdev), Float32, Int, Int, Int)).module === Utils
        @test CUDA.CUDACore.alias_extent(tdev) == (base_addr, base_addr + UInt(p.total_len * sizeof(Float32)))
        @test CUDA.CUDACore.alias_extent(sdev) == CUDA.CUDACore.alias_extent(tdev)

        p2 = Utils.column_blocked_params(dims, offs; W = 32)
        a2dev = Utils.AoS2ColumnBlockedDeviceArray{Float32, p2.W, p2.S, p2.TZ, p2.NBX, p2.OX, p2.OY, p2.OZ, p2.O, CUDA.AS.Global}(
            Core.LLVMPtr{NTuple{2, VecElement{Float32}}, CUDA.AS.Global}(base_addr))
        @test length(a2dev) == prod(dims)
        @test axes(a2dev) == axes(aosoa)
        @test UInt(pointer(a2dev)) == base_addr
        @test which(getindex, (typeof(a2dev), Int, Int, Int)).module === Utils
        @test which(setindex!, (typeof(a2dev), NTuple{2, Float32}, Int, Int, Int)).module === Utils

        if CUDAExt.HAS_CUDA_CONST_DEVICE_ARRAY
            ctdev = CUDA.ConstDeviceArray{NTuple{4, Float32}, 3, CUDA.AS.Global, typeof(tdev)}(tdev)
            csdev = CUDA.ConstDeviceArray{Float32, 3, CUDA.AS.Global, typeof(sdev)}(sdev)
            ca2dev = CUDA.ConstDeviceArray{NTuple{2, Float32}, 3, CUDA.AS.Global, typeof(a2dev)}(a2dev)
            @test which(getindex, (typeof(ctdev), Int, Int, Int)).module === CUDAExt
            @test which(getindex, (typeof(csdev), Int, Int, Int)).module === CUDAExt
            @test which(getindex, (typeof(ca2dev), Int, Int, Int)).module === CUDAExt
        end
    end

    @test isempty(detect_ambiguities(CUDAExt))

    aos2 = Utils.AoS2ColumnBlockedOffsetArray(Vector, Float32, dims, offs; W = 32)
    aos2[2, 1, 3] = (11f0, 22f0)
    @test aos2[2, 1, 3] == (11f0, 22f0)

    m1 = Float32[10, 20, 30, 40, 50, 60]
    m2 = Float32[1, 2, 3, 4, 5, 6]
    tbl = CUDAExt.ConstZMetricTable((m1, m2), 2; sym = :test_zmetrics_const)
    @test tbl[1, 1] == 30f0
    @test tbl[2, 0] == 2f0
    v2 = CUDAExt.metric_view(tbl, Val(2))
    @test v2[1] == 3f0
    @test v2[-1] == 1f0
    dtbl = Adapt.adapt(CUDA.KernelAdaptor(), tbl)
    dvec = Adapt.adapt(CUDA.KernelAdaptor(), v2)
    # a canonical array holds the position of a metric in the table, so that the type is the same for all metrics
    @test sizeof(dtbl) == sizeof(dvec) == (canonical_arrays_enabled() ? sizeof(Int32) : 0)
    @test (typeof(CUDAExt.metric_view(dtbl, Val(1))) === typeof(dvec)) == canonical_arrays_enabled()
    @test CUDAExt.metric_view(dtbl, Val(2)) === dvec
end

@testset "Two arrays of a pair exchange their memory" begin
    a, b = Float32[1, 2, 3], Float32[10, 20, 30]
    u, u0 = Utils.cow_pair(a, b)
    Utils.exchange_memory!(u, u0)
    @test Utils.active_data(u) === b && Utils.active_data(u0) === a
    @test u == [10, 20, 30] && u0 == [1, 2, 3]
    @test u.active.refcount == u0.active.refcount == 1
    # what the other one still needs isn't written to afterwards
    Utils.cow_copy_parent!(u0, u)
    u[1] = 5
    @test u == [5, 20, 30] && u0 == [10, 20, 30]
    # only the two of a pair can do this
    other, _ = Utils.cow_pair(copy(a), copy(b))
    @test !Utils.can_exchange_memory(u, other) && !Utils.can_exchange_memory(u, a)
    @test_throws ArgumentError Utils.exchange_memory!(u, other)
end

@testset "CoWPointerSwapArray lifecycle, parity, and snapshot/restore" begin
    a = Float32[1, 2, 3, 4]
    b = Float32[10, 20, 30, 40]
    u, u0 = Utils.cow_pair(a, b)

    @test length(u.pool.slots) == 2
    @test u.pool === u0.pool
    @test u.active !== u0.active
    @test u.active.refcount == 1
    @test u0.active.refcount == 1
    @test Utils.cow_parity(u) == false
    initial_u_slot = Utils.slot_id(u)

    # Step 1 start: O(1) zero-byte alias copy_parent!(u0, u)
    Utils.cow_copy_parent!(u0, u)
    @test u0.active === u.active
    @test u.active.refcount == 2
    @test count(s -> s.refcount == 0, u.pool.slots) == 1

    # Stage 1 write: zero-byte detach onto spare slot, flips parity
    Utils.prepare_write!(u; overwrite_mode = :full_interior)
    @test u.active !== u0.active
    @test u.active.refcount == 1
    @test u0.active.refcount == 1
    @test u.halo_dirty == true
    @test Utils.cow_parity(u) == true
    stage1_slot = Utils.slot_id(u)
    @test stage1_slot != initial_u_slot
    u .= Float32[5, 6, 7, 8]
    @test collect(u) == Float32[5, 6, 7, 8]
    @test collect(u0) == Float32[1, 2, 3, 4]

    # Stage 2 & Stage 3 writes: no-op when sole owner
    Utils.prepare_write!(u; overwrite_mode = :full_interior)
    @test Utils.slot_id(u) == stage1_slot
    Utils.prepare_write!(u; overwrite_mode = :full_interior)
    @test Utils.slot_id(u) == stage1_slot

    # Snapshot before simulated graph capture step, mutate, then restore exact state
    snap = Utils.snapshot_cow_slots((; u), (; u0))
    Utils.cow_copy_parent!(u0, u)
    Utils.prepare_write!(u; overwrite_mode = :full_interior)
    @test Utils.cow_parity(u) == false
    @test Utils.slot_id(u) == initial_u_slot

    Utils.restore_cow_slots!(snap)
    @test Utils.cow_parity(u) == true
    @test Utils.slot_id(u) == stage1_slot
    @test u.active.refcount == 1
    @test u0.active.refcount == 1

    # Partial / copy_on_write detach preserves existing data bitwise
    Utils.cow_copy_parent!(u0, u)
    Utils.prepare_write!(u; overwrite_mode = :copy_on_write)
    @test u.active !== u0.active
    @test u.halo_dirty == false
    @test collect(u) == collect(u0)
    u[1] = 99f0
    @test u[1] == 99f0
    @test u0[1] == 5f0

    # Self-referencing broadcast on shared CoW slot preserves snapshot and computes from old_slot
    Utils.cow_copy_parent!(u0, u)
    @test u.active === u0.active
    expected_before = collect(u)
    u .+= 1f0
    @test u.active !== u0.active
    @test collect(u0) == expected_before
    @test collect(u) == expected_before .+ 1f0

    # Bounds check respected on getindex/setindex! and dimension mismatch caught in cow_copy_parent!
    @test_throws BoundsError u[99]
    u_other, _ = Utils.cow_pair(Float32[1, 2], Float32[3, 4])
    @test_throws DimensionMismatch Utils.cow_copy_parent!(u_other, u)

    @test_throws ArgumentError Utils.prepare_write!(u; overwrite_mode = :invalid)
end

@kernel function _store_index!(c, step)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = i + 10j + 100k + 1000step
end

@testset "Fields that share memory with their start state [$layout]" for layout in (:aligned_pitched, :column_blocked)
    if CUDA.functional()
        grid = RectilinearGrid(Oceananigans.GPU(); size = (40, 6, 5), halo = (3, 3, 3), extent = (1, 1, 1))
        offsets, size_with_halos = (-3, -3, -3), (46, 12, 11)
        data = Grids.with_field_layout(() -> Grids.allocate_field_data(Oceananigans.GPU(), Float32, size_with_halos, offsets), layout)
        @test data isa Utils.StaticStridesOffsetArray
        switched_off = withenv("AEOLUS_INFRA_DISABLE" => "F10,F16") do
            Grids.with_field_layout(() -> Grids.allocate_field_data(Oceananigans.GPU(), Float32, size_with_halos, offsets), layout)
        end
        @test !(switched_off isa Utils.StaticStridesOffsetArray)
        @test typeof(CUDA.cudaconvert(switched_off)) === typeof(CUDA.cudaconvert(data))

        u, u0 = map(p -> Utils.rewrap(data, p), Utils.cow_pair(parent(data), zero(parent(data))))
        interior(a) = view(parent(a), 4:43, 4:9, 4:8)
        interior(u) .= 1
        Utils.cow_copy_parent!(parent(u0), parent(u))

        # both are the same buffer until one of them is written to, and are passed to kernels like an array without a partner
        @test CUDA.cudaconvert(u0) === CUDA.cudaconvert(u)
        @test typeof(CUDA.cudaconvert(u)) === typeof(CUDA.cudaconvert(data))
        Utils.prepare_write!(parent(u))
        @test CUDA.cudaconvert(u0) !== CUDA.cudaconvert(u)
        interior(u) .= 2
        @test all(==(1), Array(interior(u0))) && all(==(2), Array(interior(u)))

        # a reduction reads the buffer in use, whether it is shared or not (the sums are exact in Float32)
        values = Float32[i + 10j + 100k for i in 1:40, j in 1:6, k in 1:5]
        c, c0 = CenterField(grid, Float32; data = u), CenterField(grid, Float32; data = u0)
        horizontal_average(c) = Array(parent(compute!(Field(Average(c, dims = (1, 2))))))[1, 1, 4:8]
        expected = vec(sum(values; dims = (1, 2))) ./ 240
        set!(c, values)
        @test horizontal_average(c) ≈ expected
        @test horizontal_average(c0) ≈ ones(5)
        Utils.cow_copy_parent!(parent(u0), parent(u))
        @test horizontal_average(c0) ≈ expected

        # what a callback or an output writer keeps before a time loop shows the present values after every exchange
        views(c) = (Oceananigans.interior(c), Oceananigans.interior(c, :, :, 2), Oceananigans.interior(view(c, :, :, 2)), parent(c))
        kept, kept0 = views(c), views(c0)
        for step in 1:3
            Utils.cow_copy_parent!(parent(u0), parent(u))
            Utils.prepare_write!(parent(u))
            launch!(architecture(grid), grid, :xyz, _store_index!, c, step)
            present, start = (Array(Oceananigans.interior(x)) for x in (c, c0))
            @test present == Float32[i + 10j + 100k + 1000step for i in 1:40, j in 1:6, k in 1:5]
            @test start == (step == 1 ? values : present .- 1000)
            for (kept, now) in ((kept, present), (kept0, start))
                @test Array(kept[1]) == now
                @test Array(kept[2]) == Array(kept[3])[:, :, 1] == now[:, :, 2]
                @test Array(kept[4])[4:43, 4:9, 4:8] == now
            end
        end
    end
end

@testset "Periodic fills of memory with padding [$layout, $Nx cells, halo $H]" for layout in (:aligned_pitched, :column_blocked),
                                                                                  Nx in (32, 37, 64), H in (3, 5)
    if CUDA.functional()
        size_with_halos, offsets = (Nx, 7, 6) .+ 2H, (-H, -H, -H)
        periodic_grid(arch) = RectilinearGrid(arch, Float32; size = (Nx, 7, 6), halo = (H, H, H), extent = (1, 1, 1),
                                              topology = (Periodic, Periodic, Periodic))
        values = reshape(collect(Float32, 1:prod(size_with_halos)), size_with_halos)
        expected = CenterField(periodic_grid(CPU()))
        parent(expected) .= values
        fill_halo_regions!(expected)

        data = Grids.with_field_layout(() -> Grids.allocate_field_data(Oceananigans.GPU(), Float32, size_with_halos, offsets), layout)
        storage = Utils.active_data(parent(data)).storage
        fill!(storage, -1)
        copyto!(parent(data), values)
        is_padding = Array(storage) .== -1
        c = CenterField(periodic_grid(Oceananigans.GPU()), Float32; data)
        fill_halo_regions!(c)
        @test Array(parent(c)) == parent(expected)

        # whole sectors are filled where they lie in the padding of the same row, or whole blocks if the halos have their own, and nothing else is written to
        width = periodic_fill_width(Oceananigans.GPU(), data, Nx, H)
        whole = canonical_arrays_enabled() && fills_whole_sectors()
        @test width == (whole && layout === :column_blocked && Nx % 32 == 0 ? 32 : whole && Nx % 8 == 0 ? 8 : H)
        padding = Array(storage)[is_padding]
        @test count(!=(-1), padding) == 2 * (width - H) * prod(size_with_halos[2:3])

        # a view has no padding of its own
        @test periodic_fill_width(Oceananigans.GPU(), view(c, :, :, 1:2).data, Nx, H) == H
    end
end

@testset "Views of a pointer swap array on the GPU" begin
    if CUDA.functional()
        u, u0 = Utils.cow_pair(CUDA.CuArray(Float32[1 2; 3 4]), CUDA.zeros(Float32, 2, 2))
        @test u isa AbstractGPUArray && u isa Utils.CoWPointerSwapArray
        window = view(u, :, 1)
        @test Array(window) == Float32[1, 3]

        # a view that is written to does not change the array that shares the buffer
        Utils.cow_copy_parent!(u0, u)
        view(u, :, 2) .= 5
        @test Array(u) == Float32[1 5; 3 5]
        @test Array(u0) == Float32[1 2; 3 4]

        # fields that share a buffer overlap, and a broadcast then reads from a copy
        Utils.cow_copy_parent!(u0, u)
        @test Base.mightalias(u, u0)
        @test Base.unaliascopy(u) isa typeof(u)
        @test !Base.mightalias(u, Base.unaliascopy(u))

        # a broadcast into one of its arguments, and a copy of both that still share a buffer
        u .*= 2
        @test Array(u) == Float32[2 10; 6 10]
        @test Array(u0) == Float32[1 5; 3 5]
        Utils.cow_copy_parent!(u0, u)
        v, v0 = deepcopy((u, u0))
        @test v.active === v0.active && v.active !== u.active
        @test Array(v) == Array(u)

        # an earlier view sees the new contents
        copyto!(u, Float32[6 7; 8 9])
        @test Array(window) == Float32[6, 8]
        @test sum(view(u, 2, :)) == 17
    end
    @test !(first(Utils.cow_pair(zeros(2), zeros(2))) isa AbstractGPUArray)

    # reductions read by the position in memory, for example a simulation that looks for NaN
    arrays = CUDA.functional() ? (Array, CUDA.CuArray) : (Array,)
    for A in arrays
        u, u0 = Utils.cow_pair(A(Float32[1 2; 3 4]), A(zeros(Float32, 2, 2)))
        @test !any(isnan, u) && sum(u) == 10 && maximum(u) == 4
        A === Array && @test u[3] == 2 && first(Utils.cow_pair([1, 2], [3, 4]))[2] == 2
    end
end

@kernel function _mark_active_rows!(mask, active)
    i, j = @index(Global, NTuple)
    Utils.mark_active_warp!(mask, (i - 1) ÷ 32 + 2 * (j - 1), @inbounds(active[i, j]))
end

@kernel function _mark_rows!(mask, words)
    n = @index(Global, Linear) - 1
    Utils.mark_active_warp!(mask, 32 * (n % words) + n ÷ words, true)
end

@testset "SparseWarpMask, PairedFieldView, GreenCtx, and with_kernel_hints" begin
    # SparseWarpMask CPU roundtrip (1D default and explicit 2D/3D workgroup sizing)
    mask = Utils.allocate_sparse_warp_mask(CPU(), (64, 4, 2); block_size = 256)
    @test Utils.mask_bytes(mask) >= sizeof(UInt32)
    mask_wg = Utils.allocate_sparse_warp_mask(CPU(), (33, 5, 2); workgroup = (32, 4))
    @test mask_wg.nwarps == cld(33, 32) * cld(5, 4) * 2 * cld(32 * 4, 32)
    @test !Utils.warp_is_active(mask, 0)
    @test !Utils.warp_is_active(mask, 15)
    Utils.mark_active_warp!(mask, 0, true)
    Utils.mark_active_warp!(mask, 15, true)
    Utils.mark_active_warp!(mask, 7, false)
    Utils.mark_active_warp!(mask, mask.nwarps + 10, true)
    @test Utils.warp_is_active(mask, 0)
    @test Utils.warp_is_active(mask, 15)
    @test !Utils.warp_is_active(mask, 7)
    @test !Utils.warp_is_active(mask, mask.nwarps + 10)
    Utils.zero_sparse_warp_mask!(mask)
    @test !Utils.warp_is_active(mask, 0)
    @test !Utils.warp_is_active(mask, 15)

    # One lane can mark for its warp only if the launch is known to give each warp cells of a single row
    device_mask = Utils.SparseWarpMaskDev(C_NULL, Int32(8), Int32(4))
    marks_whole_rows(::Utils.SparseWarpMaskDev{<:Any, WholeRows}) where WholeRows = WholeRows
    grid = RectilinearGrid(CPU(), size = (64, 32, 4), extent = (1, 1, 1))
    @test !marks_whole_rows(device_mask)
    for (workspec, workgroup, whole_rows) in ((:xyz, Val((32, 4)), true), (:xyz, Val((64, 2)), true),
                                              (:xyz, Val((16, 16)), false), (:xyz, Val((48, 4)), false),
                                              (:yz, Val((32, 4)), false), (KernelParameters(2:63, 1:32, 1:4), Val((32, 4)), false))
        loop!, worksize = Utils.configure_kernel(CPU(), grid, workspec, _mark_active_rows!; workgroup)
        mask = @inferred Utils.specialize_for_launch(device_mask, KernelAbstractions.workgroupsize(loop!), worksize)
        @test marks_whole_rows(mask) == whole_rows
        @test mask.nwarps == device_mask.nwarps
    end

    # A warp of a workgroup with 16 x 16 cells holds two rows
    if CUDA.functional()
        active = [mod(i * j, 5) == 0 && mod(j, 7) != 0 for i in 1:64, j in 1:32]
        active_rows = [any(active[32x+1:32x+32, j]) for x in 0:1, j in 1:32]
        for workgroup in ((32, 4), (16, 16), (8, 32), (64, 4))
            mask = Utils.allocate_sparse_warp_mask(GPU(), (64, 32, 1); block_size = 32)
            _mark_active_rows!(CUDA.CUDABackend(), workgroup)(mask, CUDA.CuArray(active); ndrange = size(active))
            mask = Adapt.adapt(Array, mask)
            @test [Utils.warp_is_active(mask, x + 2(j - 1)) for x in 0:1, j in 1:32] == active_rows
        end
    end

    # Work items next to each other mark rows in different words, so that threads meet in the same word
    words = 512
    mask = Utils.allocate_sparse_warp_mask(CPU(), (32, 32words, 1); block_size = 32)
    mark_rows! = _mark_rows!(KernelAbstractions.CPU(), 64, 32words)
    lost_rows = map(1:20) do _
        Utils.zero_sparse_warp_mask!(mask)
        mark_rows!(mask, words)
        count(row -> !Utils.warp_is_active(mask, row), 0:32words-1)
    end
    @test all(iszero, lost_rows)

    # PairedFieldView & Float32x2 0-ULP arithmetic (including negative lanes in batch_rcp)
    x = Utils.Float32x2(2f0, -3f0)
    y = Utils.Float32x2(4f0, 5f0)
    z = Utils.Float32x2(1f0, 2f0)
    @test Utils.lane1(x + y) === 6f0 && Utils.lane2(x + y) === 2f0
    @test Utils.lane1(x - y) === -2f0 && Utils.lane2(x - y) === -8f0
    @test Utils.lane1(x * y) === 8f0 && Utils.lane2(x * y) === -15f0
    @test Utils.lane1(fma(x, y, z)) === fma(2f0, 4f0, 1f0)
    @test Utils.lane2(fma(x, y, z)) === fma(-3f0, 5f0, 2f0)
    @test Utils.lane1(abs(x)) === 2f0 && Utils.lane2(abs(x)) === 3f0
    @test Utils.lane1(max(x, y)) === 4f0 && Utils.lane2(min(x, y)) === -3f0
    @test ifelse(true, x, y) === x
    @test ifelse(false, x, y) === y

    r0, r1, r2 = Utils.batch_rcp6_v2f32(Utils.Float32x2(-2f0, 4f0), Utils.Float32x2(5f0, -8f0), Utils.Float32x2(-10f0, -16f0))
    @test isapprox(Utils.lane1(r0), -0.5f0; rtol = 1f-6)
    @test isapprox(Utils.lane2(r0), 0.25f0; rtol = 1f-6)
    @test isapprox(Utils.lane1(r1), 0.2f0; rtol = 1f-6)
    @test isapprox(Utils.lane2(r1), -0.125f0; rtol = 1f-6)
    @test isapprox(Utils.lane1(r2), -0.1f0; rtol = 1f-6)
    @test isapprox(Utils.lane2(r2), -1f0 / 16f0; rtol = 1f-6)

    q0, q1, q2 = Utils.batch_rcp3_v2f32(Utils.Float32x2(-2f0, 4f0), Utils.Float32x2(5f0, -8f0), Utils.Float32x2(-10f0, -16f0))
    @test isapprox(Utils.lane1(q0), -0.5f0; rtol = 1f-6)
    @test isapprox(Utils.lane2(q1), -0.125f0; rtol = 1f-6)
    @test isapprox(Utils.lane2(q2), -1f0 / 16f0; rtol = 1f-6)

    f1 = fill(1f0, 4, 3, 2)
    f2 = fill(2f0, 4, 3, 2)
    pv = Utils.paired_field_view(f1, f2)
    @test size(pv) == (4, 3, 2)
    @test pv[2, 2, 1] === Utils.Float32x2(1f0, 2f0)
    pv[2, 2, 1] = Utils.Float32x2(7f0, 9f0)
    @test f1[2, 2, 1] === 7f0 && f2[2, 2, 1] === 9f0

    # GreenCtx CPU fallbacks
    @test Utils.green_ctx_create(CPU()) === nothing
    @test Utils.green_ctx_active_split(CPU(), nothing) === nothing
    @test Utils.green_ctx_retune!(CPU(), nothing, 1, 1) == false
    @test Utils.green_ctx_calibrate!(CPU(), nothing, () -> 1, () -> 2) == false
    @test Utils.green_ctx_fork_join!(CPU(), nothing, () -> 11, () -> 22) == (11, 22)

    # with_kernel_hints codegen and clustersize validation & CUDA backend handling
    @test Utils.with_kernel_hints(KernelAbstractions.CPU(); codegen = :llvmgpu, clustersize = (2, 1, 1)) === KernelAbstractions.CPU()
    @test_throws ArgumentError Utils.with_kernel_hints(KernelAbstractions.CPU(); codegen = :invalid)
    @test_throws ArgumentError Utils.with_kernel_hints(KernelAbstractions.CPU(); clustersize = 0)
    @test_throws ArgumentError Utils.with_kernel_hints(KernelAbstractions.CPU(); clustersize = (1, 0, 1))

    cb = CUDA.CUDABackend()
    hinted = Utils.with_kernel_hints(cb; maxregs = 64, codegen = :llvmgpu, clustersize = (2, 1, 1))
    @test hinted isa Union{CUDA.CUDABackend, CUDAExt.CUDACompileHintBackend}
    if hinted isa CUDAExt.CUDACompileHintBackend
        @test hinted.maxregs == 64
        @test hinted.codegen === :llvmgpu
        @test hinted.clustersize == (2, 1, 1)
        rehinted = Utils.with_kernel_hints(hinted; maxregs = 96)
        @test rehinted.maxregs == 96
        @test rehinted.codegen === :llvmgpu
        @test rehinted.clustersize == (2, 1, 1)
    end
end

# Device view of a layout in host memory
host_device_view(a) = Utils.device_view(a, reinterpret(Core.LLVMPtr{eltype(a.storage), 1}, pointer(a.storage)))

same_elements(a, b) = axes(a) == axes(b) && all(I -> a[Tuple(I)...] === b[Tuple(I)...], CartesianIndices(axes(a)))

@testset "Device views of the layouts for any GPU, blocks of $W columns, $FT" for W in (32, 64), FT in (Float32, Float64)
    dims, offsets = (74, 7, 6), (-5, -2, -3)
    p = Utils.column_blocked_params(dims, offsets; W)
    bundle = Utils.AoSoA32zTupleArray{FT, 4}(rand(FT, 4 * p.total_len), dims, offsets; W)
    pairs = Utils.AoS2ColumnBlockedOffsetArray(Vector, FT, dims, offsets; W)
    pairs.storage .= tuple.(rand(FT, p.total_len), rand(FT, p.total_len))

    layouts = map((:legacy, :aligned_pitched, :column_blocked)) do layout
        a = Utils.allocate_layout((T, dims...) -> zeros(T, dims...), FT, dims, offsets, layout; W)
        @test all(iszero, a)
        copyto!(parent(a), rand(FT, dims))
        a
    end
    @test layouts[1] isa Utils.StaticStridesOffsetArray
    @test layouts[3] isa Utils.ColumnBlockedOffsetArray{FT, W}

    for a in (layouts[2:3]..., parent(layouts[2]), parent(layouts[3]), bundle, Utils.field_view(bundle, Val(3)), pairs)
        GC.@preserve a begin
            device_array = host_device_view(a)
            @test sizeof(device_array) == 8
            @test same_elements(a, device_array)
        end
    end
end

@testset "Recording graphs with $name" for (name, capture) in (("a capture that throws the errors of its body", body -> (body(); :graph)),
                                                               ("a capture that swallows the errors of its body", body -> (try body() catch end; :graph)))
    is_capture_error(err) = err isa DomainError
    @test Utils.record_graph(() -> 1, capture, is_capture_error) === :graph
    @test Utils.record_graph(() -> throw(DomainError(1)), capture, is_capture_error) === nothing
    @test_throws ArgumentError Utils.record_graph(() -> throw(ArgumentError("")), capture, is_capture_error)
    @test Utils.record_graph(() -> 1, body -> throw(DomainError(1)), is_capture_error) === nothing
    @test_throws ArgumentError Utils.record_graph(() -> 1, body -> throw(ArgumentError("")), is_capture_error)
end

@testset "Launches of a recorded graph that wait only for those that they need, and the way back" begin
    if !isnothing(CUDAExt) && hasmethod(CUDA.capture, Tuple{Function}, (:mode, :needed_edges))
        is_on(enable, hold_off) = withenv(CUDAExt.needed_edges_only, "AEOLUS_INFRA_ENABLE" => enable, "HOLD_OFF_F154" => hold_off)
        @test is_on("F1,F154", nothing) && is_on("F154", "0")
        @test !is_on("F154", "1")
        @test !is_on("F1", nothing) && !is_on(nothing, "0")
    end
end

@testset "Lookup-table loads from a single base pointer, $T" for T in (Float32, Float64, NTuple{2, Float32}, NTuple{2, Float64},
                                                                       NTuple{4, Float32}, NTuple{4, Float64})
    # The entries of a table on a GPU are aligned to their size
    bytes = zeros(UInt8, 20 * sizeof(T) + 32)
    GC.@preserve bytes begin
        address = cld(UInt(pointer(bytes)), 32) * 32
        entries = unsafe_wrap(Array, Ptr{T}(address), 20)
        entries .= (T <: Tuple ? ntuple(m -> eltype(T)(10n + m), fieldcount(T)) : T(n) for n in 1:20)
        table = Utils.StaticDeviceArray{T, 2, (5, 4)}(Core.LLVMPtr{T, 1}(address))
        base = Utils.table_base(table, 3)
        @test base isa Core.LLVMPtr
        @test all(offset -> Utils.table_load(base, offset) === entries[3 + offset], 0:17)
    end
end

# The workgroup of a launch over `workdims` of a grid with this size, or `nothing` for launches that aren't over a `Symbol`
cuda_workgroup(size) = NDIteration.get(Utils.workgroup_layout(CUDA.CUDABackend(), size))
cuda_workgroup(size, workdims) = NDIteration.get(Utils.workgroup_layout(CUDA.CUDABackend(), size, workdims))

static_work_layout(grid, workdims) = Utils.work_layout(CUDA.CUDABackend(), grid, workdims, ())

@testset "Workgroups of CUDA launches are made of rows of 32" begin
    # launches over :xyz, and over :xy
    for (Nx, xyz, xy) in ((16, (16, 16), (16, 16)), (17, (32, 8), (32, 8)), (32, (32, 8), (32, 8)), (48, (16, 16), (16, 16)),
                          (64, (32, 8), (64, 4)), (100, (16, 16), (16, 16)), (128, (32, 8), (128, 2)), (130, (16, 16), (16, 16)),
                          (256, (32, 8), (256, 1)), (257, (16, 16), (16, 16)), (384, (32, 8), (128, 2)),
                          (768, (32, 8), (256, 1)), (769, (32, 8), (32, 8)), (778, (32, 8), (32, 8)))
        @test cuda_workgroup((Nx, 40, 10)) == cuda_workgroup((Nx, 40, 10), Val(:xyz)) == cuda_workgroup((Nx, 40, 10), Val(:xz)) == xyz
        @test cuda_workgroup((Nx, 40, 10), Val(:xy)) == xy
        @test cuda_workgroup((Nx, 40)) == xyz # `KernelParameters` with two dimensions

        # Nothing is known about rows in `x` if a launch doesn't go along `x`
        @test cuda_workgroup((Nx, 40, 10), Val(:yz)) == (16, 16)
    end

    # Flat dimensions, and launches with one dimension
    for workdims in (Val(:xyz), Val(:xy))
        @test cuda_workgroup((1, 64, 8), workdims) == (1, 64)
        @test cuda_workgroup((64, 1, 8), workdims) == (64, 1)
        @test cuda_workgroup((1, 1, 8), workdims) == (1, 1)
    end
    @test cuda_workgroup((100,)) == (100,)
    @test cuda_workgroup((1000,)) == (256,)

    # Other devices keep their own rule
    @test Utils.workgroup_layout(KernelAbstractions.CPU(), (64, 64, 8), Val(:xy)) isa NDIteration.DynamicSize

    # A launch whose workgroup isn't inferred is dispatched at runtime
    grid = RectilinearGrid(CPU(), Float32; size = (128, 64, 8), extent = (1, 1, 1))
    for workdims in (Val(:xyz), Val(:xy), Val(:xz), Val(:yz))
        workgroup, _ = @inferred static_work_layout(grid, workdims)
        @test workgroup isa StaticSize
    end
end

@kernel function _visit_cells!(cells, visits, Hx, Hy)
    i, j, k = @index(Global, NTuple)
    @inbounds cells[i, j, k] = i + 1000j + 100000k
    @inbounds @atomic visits[i + Hx, j + Hy, k] += 1
end

@kernel function _visit_columns!(cells, visits, Nz, Hx, Hy)
    i, j = @index(Global, NTuple)
    for k in 1:Nz
        @inbounds cells[i, j, k] = i + 1000j + 100000k
        @inbounds @atomic visits[i + Hx, j + Hy, k] += 1
    end
end

@testset "Launches over rows visit every cell once [$FT, $Nx x $Ny cells]" for FT in (Float32, Float64), (Nx, Ny) in ((31, 9), (32, 8), (33, 5), (64, 7), (97, 3), (256, 2), (257, 1))
    if CUDA.functional()
        Nz, H = 3, 3
        grid = RectilinearGrid(GPU(), FT; size = (Nx, Ny, Nz), halo = (H, 1, 1), extent = (1, 1, 1), topology = (Periodic, Periodic, Bounded))
        Hy = 1
        for (workspec, kernel!, ranges) in ((:xyz, _visit_cells!, (1:Nx, 1:Ny, 1:Nz)),
                                            (:xy, _visit_columns!, (1:Nx, 1:Ny, 1:Nz)),
                                            (KernelParameters(0:Nx+1, 1:Ny, 2:Nz), _visit_cells!, (0:Nx+1, 1:Ny, 2:Nz)),
                                            (KernelParameters(-2:Nx+3, 0:Ny+1, 1:Nz), _visit_cells!, (-2:Nx+3, 0:Ny+1, 1:Nz)),
                                            (KernelParameters(-1:Nx, 0:Ny), _visit_columns!, (-1:Nx, 0:Ny, 1:Nz)))
            c = Grids.with_field_layout(() -> CenterField(grid), :aligned_pitched)
            storage = Utils.active_data(parent(c)).storage
            fill!(storage, -1)
            visits = CUDA.zeros(Int32, Nx + 2H, Ny + 2Hy, Nz)
            launch!(GPU(), grid, workspec, kernel!, c, visits, (kernel! === _visit_columns! ? (Nz,) : ())..., H, Hy)

            visited = [i in ranges[1] && j in ranges[2] && k in ranges[3] for i in 1-H:Nx+H, j in 1-Hy:Ny+Hy, k in 1:Nz]
            @test Array(visits) == visited
            expected = [i in ranges[1] && j in ranges[2] && k in ranges[3] ? i + 1000j + 100000k : -1 for i in 1-H:Nx+H, j in 1-Hy:Ny+Hy, k in 0:Nz+1]
            @test Array(parent(c)) == expected
            @test count(!=(-1), Array(storage)) == prod(length, ranges) # nothing was written between the rows
        end
    end
end

@kernel function _group_of_each_cell!(groups, visits, offsets)
    i, j, k = @index(Global, NTuple)
    group = @index(Group, NTuple)
    @inbounds groups[(i, j, k) .- offsets...] = group
    @inbounds visits[(i, j, k) .- offsets...] += 1
end

# In launches over halos, no cache line of the interior is shared by two groups, and there are as many groups as before
@testset "Rows of a launch over $row in groups of $W begin where lines do" for (row, W) in ((0:97, 32), (-3:101, 32), (-4:3, 32), (33:70, 32), (2:40, 16), (0:63, 32), (1:96, 32), (-31:40, 32))
    ranges = (row, 0:5, 2:4)
    offsets = map(range -> first(range) - 1, ranges)
    worksize, workgroup = KernelAbstractions.StaticSize(ranges), KernelAbstractions.StaticSize((W, 4))
    kernel! = _group_of_each_cell!(KernelAbstractions.CPU(), workgroup, worksize)
    rows = @inferred Utils.rows_of_lines(Val(1), workgroup, worksize)
    @test isnothing(rows) == (mod(first(row) - 1, W) == 0)
    @test isnothing(Utils.rows_of_lines(Val(1), workgroup, KernelAbstractions.StaticSize((length(row), 6, 3)))) # begins at 1
    @test isnothing(Utils.launch_ndrange(kernel!, worksize)) # no such lines are known on a CPU

    function launch_it(ndrange)
        groups, visits = fill((0, 0, 0), map(length, ranges)), zeros(Int, map(length, ranges))
        kernel!(groups, visits, offsets; ndrange)
        @test all(==(1), visits)
        return groups
    end
    groups, groups_before = launch_it(rows), launch_it(nothing)
    @test maximum(first, groups) <= maximum(first, groups_before) == cld(length(row), W)
    @test map(Base.tail, groups) == map(Base.tail, groups_before)
    for i in row
        same_line = [n for n in row if fld(n - 1, W) == fld(i - 1, W)]
        @test allequal(first(groups[n - offsets[1], 1, 1]) for n in same_line)
    end
end

@testset "Rows of 32 are switched off by the environment" begin
    code = """
        using CUDA, Oceananigans
        size(workdims...) = typeof(Oceananigans.Utils.workgroup_layout(CUDA.CUDABackend(), (768, 768, 100), workdims...)).parameters[1]
        print((size(), size(Val(:xy)), Oceananigans.Utils.aligned_pitch_params(Float32, (778, 778, 110), (-5, -5, -5)).SX))
        """
    run_with(value) = readchomp(addenv(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`, "AEOLUS_INFRA_DISABLE" => value))
    @test run_with("F116") == "((16, 16), (16, 16), 784)"
    @test run_with("F108") == "((32, 8), (256, 1), 800)"
end
