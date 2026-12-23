# Do compiler passes make an ocean faster? Times each kernel of three oceans with all passes, without any, and without one at a time.
#
#   OCEAN=nonhydrostatic|hydrostatic|immersed  OCEAN_FT=Float32|Float64  OCEAN_SIZE=512x512x128  OCEAN_WITHOUT=F121,F115      a list of passes to leave out, one at a time
#
# All variants run in one process, in turns. Each begins with the same bits in all arrays that the model can reach, and its fields are compared with those of the first.
# It needs a GPU, and the folder around this clone with the packages of the passes. With DRIVERLESS_CUDA_DEVICE it only compiles.
const HERE = normpath(@__DIR__, "..", "..", "..", "..")
ENV["AEOLUS_GPU_CACHE_DIR"] = get(ENV, "OCEAN_KERNELS", joinpath(HERE, "cache", "ocean_kernels"))
"$HERE/packages/PersistentKernelCache.jl" in LOAD_PATH || push!(LOAD_PATH, "$HERE/packages/PersistentKernelCache.jl")
using CUDA, CUDACore, CUDATools, GPUCompiler, KernelPasses, Random, Statistics, Printf
using Oceananigans: Oceananigans
using Oceananigans: GPU, RectilinearGrid, LatitudeLongitudeGrid, ImmersedBoundaryGrid, GridFittedBottom, NonhydrostaticModel, HydrostaticFreeSurfaceModel, WENO, WENOVectorInvariant, BuoyancyTracer,
                    SeawaterBuoyancy, HydrostaticSphericalCoriolis, SplitExplicitFreeSurface, FieldBoundaryConditions, FluxBoundaryCondition, Periodic, Bounded, set!, time_step!, interior
using Oceananigans.TurbulenceClosures: CATKEVerticalDiffusivity
@eval using PersistentKernelCache      # (it is in the folder around this clone and not among the packages of the environment)
const DRY = haskey(ENV, "DRIVERLESS_CUDA_DEVICE")
const OCEAN, FT = get(ENV, "OCEAN", "nonhydrostatic"), getfield(Base, Symbol(get(ENV, "OCEAN_FT", "Float32")))
const SIZE = Tuple(parse.(Int, split(get(ENV, "OCEAN_SIZE", OCEAN == "nonhydrostatic" ? "512x512x128" : "512x256x100"), 'x')))
const STEPS, TURNS = 3, DRY ? 1 : 4
any(id -> id.name == "Breeze", keys(Base.loaded_modules)) && error("Breeze is loaded")
if DRY      # the stand-in driver knows no FFT and no random numbers, and runs no kernel
    include("$HERE/packages/DriverlessCUDA.jl/src/DriverlessCUDA.jl"); DriverlessCUDA.avoid_vendor_libraries!()
    @eval CUDA.cuFFT begin
        get_plan(::Type, ::Type, size, region) = cufftHandle(1)
        release_plan(handle) = nothing
        cufftGetSize(handle, bytes) = (bytes[] = 0; nothing)
        execute!(plan::CuFFTPlan{T, S, K}, x::DenseCuArray{S}, y::DenseCuArray{T}) where {T, S, K} = nothing
    end
    @eval CUDATools.Profile profile_internally(f::Function; kwargs...) = (f(); nothing)
    # (else these methods would be part of each kernel's key, and a run on the GPU would find none of the kernels)
    foreach(PersistentKernelCache.host_only!, (CUDA.cuRAND.seed!, CUDA.cuFFT.get_plan, CUDA.cuFFT.release_plan, CUDA.cuFFT.cufftGetSize, CUDA.cuFFT.execute!, CUDATools.Profile.profile_internally))
end

const usual = GPUCompiler.enabled_passes[]
const all_on = join(unique([split(usual, ','); "F115"]), ',')
without(name) = join(filter(!=(name), split(all_on, ',')), ',')
const VARIANTS = ["all on" => all_on, "all off" => "none", ("without $p" => without(p) for p in split(get(ENV, "OCEAN_WITHOUT", "F121,F121b,F115,F4,F56,F93,F93b,F120"), ','))..., "all on, again" => all_on]      # (the last one has to be as the first, in bits and in time)

surface(FT) = (; u = FieldBoundaryConditions(top = FluxBoundaryCondition(FT(-1e-4))), b = FieldBoundaryConditions(top = FluxBoundaryCondition(FT(1e-5))))
include("$HERE/hurricane/ocean_model.jl")      # the nonhydrostatic one
stretched(Nz) = [-(1 - k / Nz)^FT(1.2) * FT(2000) for k in 0:Nz]
function hydrostatic(size; bottom = nothing)
    Oceananigans.defaults.FloatType = FT
    Random.seed!(2026)
    grid = LatitudeLongitudeGrid(GPU(), FT; size, halo = (5, 5, 5), longitude = (0, 60), latitude = (-30, 30), z = stretched(size[3]))
    bottom === nothing || (grid = ImmersedBoundaryGrid(grid, GridFittedBottom(bottom)))
    model = HydrostaticFreeSurfaceModel(grid; momentum_advection = WENOVectorInvariant(FT; order = 5), tracer_advection = WENO(FT; order = 5), buoyancy = SeawaterBuoyancy(FT), tracers = (:T, :S),
                                        closure = CATKEVerticalDiffusivity(FT), coriolis = HydrostaticSphericalCoriolis(FT), free_surface = SplitExplicitFreeSurface(grid; substeps = 10),
                                        boundary_conditions = (; u = FieldBoundaryConditions(top = FluxBoundaryCondition(FT(-1e-4))), T = FieldBoundaryConditions(top = FluxBoundaryCondition(FT(1e-5)))))
    set!(model; T = (λ, φ, z) -> FT(20) + FT(5e-3) * z + FT(0.5) * sind(6λ) * cosd(6φ), S = (λ, φ, z) -> FT(35) - FT(5e-4) * z, u = (λ, φ, z) -> FT(0.1) * cosd(3φ) * exp(z / FT(500)))
    return model
end
hill(λ, φ) = -FT(2000) + FT(1500) * exp(-((λ - 30)^2 + φ^2) / FT(100))
const Δt = OCEAN == "nonhydrostatic" ? FT(0.01) : FT(60)
println("asked for: $OCEAN, $FT, $(join(SIZE, 'x')); passes: $all_on"); flush(stdout)
const model = OCEAN == "nonhydrostatic" ? build_nonhydrostatic_model(FT, SIZE...) : OCEAN == "hydrostatic" ? hydrostatic(SIZE) : hydrostatic(SIZE; bottom = hill)

function cuarrays(x, found = Base.IdSet{Any}(), seen = Base.IdSet{Any}(), depth = 0)
    (x in seen || depth > 14) && return found
    x isa CuArray && return push!(found, x)
    isbits(x) || x isa Union{Function, Type, Module, String, Symbol} || push!(seen, x)
    x isa Union{Tuple, NamedTuple} ? foreach(y -> cuarrays(y, found, seen, depth + 1), x) : x isa AbstractDict ? foreach(y -> cuarrays(y, found, seen, depth + 1), values(x)) :
        isstructtype(typeof(x)) && !(x isa AbstractString) && foreach(f -> isdefined(x, f) && cuarrays(getfield(x, f), found, seen, depth + 1), fieldnames(typeof(x)))
    return found
end
# A finished kernel is found again by the options of its launch, and not by `enabled_passes`. So every launch of the model carries the list. (Broadcasts and copies of whole arrays go another way
# and always have the usual passes)
const DEVICE = Ref{Any}(Oceananigans.Architectures.device(model.grid.architecture))
const PLAIN_DEVICE = DEVICE[]
@eval Oceananigans.Architectures.device(::Oceananigans.Architectures.GPU{<:CUDABackend}) = $DEVICE[]
with_passes(f, passes) = (DEVICE[] = Oceananigans.Utils.with_kernel_hints(PLAIN_DEVICE; passes); try Base.invokelatest(f) finally DEVICE[] = PLAIN_DEVICE end)
images() = (d = joinpath(ENV["AEOLUS_GPU_CACHE_DIR"], "v1", "nvidia_sm_90a", "images"); isdir(d) ? sum(length(readdir(joinpath(d, x))) for x in readdir(d); init = 0) : 0)
step!(n) = for _ in 1:n; time_step!(model, Δt); end
short(name) = replace(String(name), r"\(.*" => "", r"^gpu_+" => "", r"[_!]+$" => "")

function main()
    with_passes(() -> step!(2), "none"); CUDA.synchronize()       # past the first step, which is of another kind
    arrays = collect(cuarrays(model)); saved = map(copy, arrays)
    clock = Dict(f => getfield(model.clock, f) for f in fieldnames(typeof(model.clock)))
    restore() = (foreach(copyto!, arrays, saved); foreach(((f, v),) -> setfield!(model.clock, f, v), clock); CUDA.synchronize())
    fields = merge(Oceananigans.prognostic_fields(model), OCEAN == "nonhydrostatic" ? (; pNHS = model.pressures.pNHS) : (;))
    state() = map(f -> Array(interior(f)), fields)
    start = (restore(); state())
    println("$(length(arrays)) arrays, $(round(sum(sizeof, arrays) / 2^30; digits = 1)) GiB, are the same at the start of each variant"); flush(stdout)

    reference, kept = nothing, Pair{String, String}[]
    for (name, passes) in VARIANTS
        there, compiled = images(), CUDACore.compile_stats.compile_count
        try
            restore(); with_passes(() -> step!(STEPS), passes); CUDA.synchronize()
        catch err
            println("  FAILED with $name: ", first(sprint(showerror, err), 600)); flush(stdout); continue
        end
        now = state()
        reference === nothing && (reference = now)
        println("  ", rpad(name, 16), "values that differ from the first variant: ", sum(count(a .!== b) for (a, b) in zip(now, reference)), ", changed since the start: ", sum(count(a .!== b) for (a, b) in zip(now, start)),
                ", not finite: ", sum(count(!isfinite, a) for a in now), "; compiled or loaded ", CUDACore.compile_stats.compile_count - compiled, " kernels, new in the cache ", images() - there); flush(stdout)
        push!(kept, name => passes)
    end
    DRY && return println("dry run done")

    ms, steps, registers = Dict{Tuple{String, String}, Vector{Float64}}(), Dict{String, Vector{Float64}}(), Dict{Tuple{String, String}, Any}()
    for turn in 1:TURNS, (name, passes) in (isodd(turn) ? kept : reverse(kept))
        restore(); with_passes(() -> step!(1), passes); CUDA.synchronize()
        trace = with_passes(() -> CUDATools.Profile.profile_internally(() -> (step!(STEPS); CUDA.synchronize())), passes)
        d = trace.device; is = findall(!ismissing, d.grid)
        push!(get!(steps, name, Float64[]), 1000 * (maximum(d.stop[is]) - minimum(d.start[is])) / STEPS)
        sums = Dict{String, Float64}()
        for i in is
            k = short(d.name[i]); sums[k] = get(sums, k, 0.0) + 1000 * (d.stop[i] - d.start[i]) / STEPS
            push!(get!(Set{Int}, registers, (k, name)), d.registers[i])
        end
        foreach(((k, v),) -> push!(get!(ms, (k, name), Float64[]), v), sums)
    end
    med(k, v) = haskey(ms, (k, v)) ? median(ms[(k, v)]) : NaN
    names = first.(kept); kernels = sort!(unique(first.(keys(ms))); by = k -> -med(k, "all off"))
    println("\n", OCEAN, ", ", FT, ", ", join(SIZE, 'x'), ": ms for one step by the GPU's clock, median of $TURNS turns with $STEPS steps each. A step is from its first kernel to its last")
    println(rpad("", 46), join(lpad.(names, 15)))
    println(rpad("a step", 46), join(@sprintf("%15.3f", median(steps[n])) for n in names))
    println(rpad("  shortest and longest turn", 46), join(lpad(@sprintf("%.2f-%.2f", extrema(steps[n])...), 15) for n in names))
    println(rpad("steps per second", 46), join(@sprintf("%15.2f", 1000 / median(steps[n])) for n in names))
    println(rpad("all kernels", 46), join(@sprintf("%15.3f", sum(filter(!isnan, [med(k, n) for k in kernels]))) for n in names))
    for k in kernels
        med(k, "all off") < 0.02 && med(k, "all on") < 0.02 && continue
        println(rpad(first(k, 45), 46), join(@sprintf("%15.3f", med(k, n)) for n in names), "   registers ", join(sort!(collect(get(registers, (k, "all off"), []))), "/"), " -> ", join(sort!(collect(get(registers, (k, "all on"), []))), "/"))
    end
    flush(stdout)
end
Base.invokelatest(main)
