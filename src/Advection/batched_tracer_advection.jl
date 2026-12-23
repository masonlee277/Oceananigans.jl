using KernelInterface: KernelInterface as KI
using Oceananigans.TimeSteppers: time_discretization

#####
##### Batched K-scalar flux divergence (1-pass fused z-streaming for WENO5 + general :xyz fallback)
#####

const NonStreamingGrid = Union{XFG, YFG, ZFG, ActiveInteriorIBG}

@inline same_vertical_time_discretization(::ExplicitTimeDiscretization, ::ExplicitTimeDiscretization) = true

@inline function same_vertical_time_discretization(td₁::TD, td₂::TD) where {TD <: AVID}
    return td₁ === td₂ ||
           (td₁.cfl === td₂.cfl && td₁.Δt isa Ref{<:Base.IEEEFloat} && td₁.Δt[] === td₂.Δt[])
end

@inline same_vertical_time_discretization(td₁, td₂) = false

@inline all_same_vertical_time_discretization(td, ::Tuple{}) = true

@inline function all_same_vertical_time_discretization(td, schemes::Tuple)
    return same_vertical_time_discretization(td, time_discretization(first(schemes))) &&
           all_same_vertical_time_discretization(td, Base.tail(schemes))
end

@inline all_weno5(::Tuple{}) = true
@inline all_weno5(schemes::Tuple{WENO{3}, Vararg}) = all_weno5(Base.tail(schemes))
@inline all_weno5(::Tuple) = false

# On large Float32 GPU horizontal planes (≥ 256×256 columns, ≥ 512 `(32, 4)` threadblocks),
# 1-pass `:xy` z-streaming keeps each scalar's 6-point z-stencil in registers with 0 B spills
# and avoids L2 thrashing. Small planes, Float64 (where K=4 z-streaming spills), CPU, Flat
# grids, and ActiveInteriorIBG use the O(1)-register `:xyz` path.
const zstream_min_horizontal_columns = 256 * 256
const ZSTREAM_ON_EVERY_GRID = Ref(false)      # for tests, whose grids are small

@inline function use_zstream_advection(grid, schemes)
    large = child_architecture(architecture(grid)) isa GPU && size(grid, 1) * size(grid, 2) >= zstream_min_horizontal_columns
    return eltype(grid) === Float32 && (large || ZSTREAM_ON_EVERY_GRID[]) && all_weno5(schemes)
end

@inline use_zstream_advection(::NonStreamingGrid, schemes) = false

@inline add_vertical_offset(base, ::Nothing, i, j, k) = base
@inline add_vertical_offset(base, offset, i, j, k) = base + @inbounds offset[i, j, k]

@inline store_flux_divergence!(G, i, j, k, divergence, ::Val{-1}, ::Val{false}) = (@inbounds G[i, j, k] = -divergence; nothing)
@inline store_flux_divergence!(G, i, j, k, divergence, ::Val{-1}, ::Val{true})  = (@inbounds G[i, j, k] -= divergence; nothing)
@inline store_flux_divergence!(G, i, j, k, divergence, ::Val{1},  ::Val{false}) = (@inbounds G[i, j, k] = divergence;  nothing)
@inline store_flux_divergence!(G, i, j, k, divergence, ::Val{1},  ::Val{true})  = (@inbounds G[i, j, k] += divergence; nothing)

@inline tuple_zeros(grid, ::Tuple{}) = ()
@inline tuple_zeros(grid, fields::Tuple) = (zero(grid), tuple_zeros(grid, Base.tail(fields))...)

@inline function split_tuple(::Val{N}, elements::Tuple) where N
    return split_tuple_step(Val(N), (), elements)
end

@inline split_tuple_step(::Val{0}, head, ::Tuple{}) = (head, ())
@inline split_tuple_step(::Val{0}, head, tail::Tuple) = (head, tail)
@inline split_tuple_step(::Val{N}, head, ::Tuple{}) where N = (head, ())

@inline function split_tuple_step(::Val{N}, head, tail::Tuple) where N
    return split_tuple_step(Val(N - 1), (head..., first(tail)), Base.tail(tail))
end

#####
##### Shared horizontal flux divergence (closure-free tuple recursion)
#####

@inline batch_flux_div_x_step(i, j, k, grid, ::Tuple{}, ::Tuple{}, M⁻, M⁺, u⁻, u⁺) = ()

@inline function batch_flux_div_x_step(i, j, k, grid, schemes::Tuple, fields::Tuple, M⁻, M⁺, u⁻, u⁺)
    scheme = first(schemes)
    c = first(fields)
    dx = M⁺ * upwind_reconstructed_tracer_x(i+1, j, k, grid, scheme, u⁺, c) -
         M⁻ * upwind_reconstructed_tracer_x(i,   j, k, grid, scheme, u⁻, c)
    return (dx, batch_flux_div_x_step(i, j, k, grid, Base.tail(schemes), Base.tail(fields), M⁻, M⁺, u⁻, u⁺)...)
end

@inline batch_flux_div_x(i, j, k, grid::XFG, schemes, ρ, u, fields) = tuple_zeros(grid, fields)

@inline function batch_flux_div_x(i, j, k, grid, schemes, ρ, u, fields)
    u⁺ = @inbounds u[i+1, j, k]
    u⁻ = @inbounds u[i,   j, k]
    M⁺ = ℑxᶠᵃᵃ(i+1, j, k, grid, ρ) * Axᶠᶜᶜ(i+1, j, k, grid) * u⁺
    M⁻ = ℑxᶠᵃᵃ(i,   j, k, grid, ρ) * Axᶠᶜᶜ(i,   j, k, grid) * u⁻
    return batch_flux_div_x_step(i, j, k, grid, schemes, fields, M⁻, M⁺, u⁻, u⁺)
end

#####
##### Values at faces in x that a thread takes from the thread beside it
#####
#
# Where the `W` threads of a subgroup (a warp) are neighbors in x, each of them reconstructs the tracers at the western face of its cell
# only. The value at the eastern face is the western one of the next thread. The last thread has no neighbor: the subgroup computes its
# eastern values together, each thread that of one tracer on one of the next `levels_ahead` levels, so this takes one more pass for
# `W ÷ levels_ahead` tracers and that many levels.
#
# Values are exchanged and not fluxes, so that the difference of two fluxes is rounded as in a thread that computes both.

const levels_ahead = 8

struct SharedXFaces{W} end

# The thread that computes the eastern value of tracer `n` on level `k`, and what a thread computes, for levels from `k₀` on
@inline eastern_thread(n, k, k₀) = levels_ahead * (n - 1) + (k - k₀) + 1
@inline eastern_task(thread, k₀) = (thread - 1) ÷ levels_ahead + 1, k₀ + (thread - 1) % levels_ahead

@inline nth(n, elements::Tuple{Any}) = first(elements)
@inline nth(n, elements::Tuple) = ifelse(n == 1, first(elements), nth(n - 1, Base.tail(elements)))

# The value at the western face of cell `i₀`, the first one behind the subgroup, for the tracer and level of this thread. (Threads without
# a task repeat that of the last tracer or level.)
@inline function eastern_value(thread, i₀, j, k₀, grid, schemes, u, fields)
    n, k = eastern_task(thread, k₀)
    k = min(k, size(grid, 3))
    return upwind_reconstructed_tracer_x(i₀, j, k, grid, nth(n, schemes), @inbounds(u[i₀, j, k]), nth(n, fields))
end

@inline western_values(i, j, k, grid, ::Tuple{}, u⁻, ::Tuple{}) = ()
@inline western_values(i, j, k, grid, schemes::Tuple, u⁻, fields::Tuple) =
    (upwind_reconstructed_tracer_x(i, j, k, grid, first(schemes), u⁻, first(fields)),
     western_values(i, j, k, grid, Base.tail(schemes), u⁻, Base.tail(fields))...)

@inline eastern_values(::SharedXFaces, thread, k, k₀, of_last_thread, ::Tuple{}, n) = ()
@inline function eastern_values(shared::SharedXFaces{W}, thread, k, k₀, of_last_thread, western::Tuple, n) where W
    c⁺ = ifelse(thread == W, KI.shfl(of_last_thread, eastern_thread(n, k, k₀)), KI.shfl_down(first(western), 1))
    return (c⁺, eastern_values(shared, thread, k, k₀, of_last_thread, Base.tail(western), n + 1)...)
end

# The horizontal part of the divergence along x, and what is known about later levels
@inline batch_flux_div_x(::Nothing, i, j, k, grid, schemes, ρ, u, fields, later) =
    batch_flux_div_x(i, j, k, grid, schemes, ρ, u, fields), later

@inline function batch_flux_div_x(shared::SharedXFaces{W}, i, j, k, grid, schemes, ρ, u, fields, later) where W
    thread = KI.get_sub_group_local_id()
    k₀ = k - (k - 1) % levels_ahead
    of_last_thread = k == k₀ ? eastern_value(thread, i - thread + W + 1, j, k₀, grid, schemes, u, fields) : later

    u⁺ = @inbounds u[i+1, j, k]
    u⁻ = @inbounds u[i,   j, k]
    M⁺ = ℑxᶠᵃᵃ(i+1, j, k, grid, ρ) * Axᶠᶜᶜ(i+1, j, k, grid) * u⁺
    M⁻ = ℑxᶠᵃᵃ(i,   j, k, grid, ρ) * Axᶠᶜᶜ(i,   j, k, grid) * u⁻
    western = western_values(i, j, k, grid, schemes, u⁻, fields)
    eastern = eastern_values(shared, thread, k, k₀, of_last_thread, western, 1)
    return map(@inline((c⁺, c⁻) -> M⁺ * c⁺ - M⁻ * c⁻), eastern, western), of_last_thread
end

# Listing `F122` in the environment variable `AEOLUS_INFRA_DISABLE` when Julia starts turns it off.
shares_x_faces() = true

@inline first_threads(::Any) = 0
@inline first_threads(::Val{W}) where W = first(W)

# Kernels don't see the boundary conditions of a field
have_one_type(elements) = allequal(map(element -> typeof(Adapt.adapt(nothing, element)), elements))

# Every subgroup has to be full, because its threads wait for each other, and a thread chooses its tracer from arrays of one type
function shared_x_faces(arch, grid, workgroup, schemes::NTuple{K, Any}, fields) where K
    W = first_threads(workgroup)
    (shares_x_faces() && W ≥ levels_ahead * K && size(grid, 1) % W == 0) || return nothing
    have_one_type(schemes) && have_one_type(fields) || return nothing
    dev = device(arch)
    return KI.sub_group_size(dev) == W && KI.supports_shuffle(dev, eltype(grid)) ? SharedXFaces{W}() : nothing
end

@inline batch_add_flux_div_y_step(i, j, k, grid, ::Tuple{}, ::Tuple{}, ::Tuple{}, M⁻, M⁺, v⁻, v⁺) = ()

@inline function batch_add_flux_div_y_step(i, j, k, grid, totals::Tuple, schemes::Tuple, fields::Tuple, M⁻, M⁺, v⁻, v⁺)
    scheme = first(schemes)
    c = first(fields)
    dy = M⁺ * upwind_reconstructed_tracer_y(i, j+1, k, grid, scheme, v⁺, c) -
         M⁻ * upwind_reconstructed_tracer_y(i, j,   k, grid, scheme, v⁻, c)
    return (first(totals) + dy,
            batch_add_flux_div_y_step(i, j, k, grid, Base.tail(totals), Base.tail(schemes), Base.tail(fields), M⁻, M⁺, v⁻, v⁺)...)
end

@inline batch_add_flux_div_y(i, j, k, grid::YFG, totals, schemes, ρ, v, fields) = totals

@inline function batch_add_flux_div_y(i, j, k, grid, totals, schemes, ρ, v, fields)
    v⁺ = @inbounds v[i, j+1, k]
    v⁻ = @inbounds v[i, j,   k]
    M⁺ = ℑyᵃᶠᵃ(i, j+1, k, grid, ρ) * Ayᶜᶠᶜ(i, j+1, k, grid) * v⁺
    M⁻ = ℑyᵃᶠᵃ(i, j,   k, grid, ρ) * Ayᶜᶠᶜ(i, j,   k, grid) * v⁻
    return batch_add_flux_div_y_step(i, j, k, grid, totals, schemes, fields, M⁻, M⁺, v⁻, v⁺)
end

#####
##### 1-pass fused :xy z-streaming kernel for WENO5
#####

@inline init_z6_stencils(i, j, ::Tuple{}) = ()

@inline function init_z6_stencils(i, j, fields::Tuple)
    c = first(fields)
    ψ = @inbounds (c[i, j, -2], c[i, j, -1], c[i, j, 0], c[i, j, 1], c[i, j, 2], c[i, j, 3])
    return (ψ, init_z6_stencils(i, j, Base.tail(fields))...)
end

@inline advance_z6_stencils(i, j, k, ::Tuple{}, ::Tuple{}) = ()

@inline function advance_z6_stencils(i, j, k, stencils::Tuple, fields::Tuple)
    ψ = first(stencils)
    c = first(fields)
    shifted = @inbounds (ψ[2], ψ[3], ψ[4], ψ[5], ψ[6], c[i, j, k + 3])
    return (shifted, advance_z6_stencils(i, j, k, Base.tail(stencils), Base.tail(fields))...)
end

@inline load_limiter_value(::WENO{3}, i, j, k) = nothing
@inline load_limiter_value(scheme::BoundsPreservingWENO5, i, j, k) = @inbounds scheme.bounds.limiter[i, j, k]

@inline load_z_limiters(i, j, k, ::Tuple{}) = ()

@inline function load_z_limiters(i, j, k, schemes::Tuple)
    return (load_limiter_value(first(schemes), i, j, k), load_z_limiters(i, j, k, Base.tail(schemes))...)
end

@inline rescale_streaming_z(::WENO{3}, cᴿ, ψ, w̃, θ⁻, θ⁺) = cᴿ

@inline function rescale_streaming_z(::BoundsPreservingWENO5, cᴿ, ψ, w̃, θ⁻, θ⁺)
    c₀ = ifelse(w̃ > 0, @inbounds(ψ[3]), @inbounds(ψ[4]))
    θ₀ = ifelse(w̃ > 0, θ⁻, θ⁺)
    return θ₀ * (cᴿ - c₀) + c₀
end

@inline function streaming_z_flux(i, j, k, grid, scheme::WENO{3}, M, w̃, c, ψ, θ⁻, θ⁺)
    ψₛ = extrapolate_stencil(ψ, i, j, k, grid, scheme, Val(3), (Center(), Center(), Center()), c)
    cᴿ = weno_reconstruct_stencil(ψₛ, grid, scheme, bias(w̃))
    c̃ = rescale_streaming_z(scheme, cᴿ, ψ, w̃, θ⁻, θ⁺)
    return mask_vertical_tracer_flux(i, j, k, grid, M * c̃)
end

@inline batch_streaming_z_shared(i, j, k, grid, ::Tuple{}, M, w̃, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ()

@inline function batch_streaming_z_shared(i, j, k, grid, schemes::Tuple, M, w̃, fields::Tuple, stencils::Tuple, θ⁻::Tuple, θ⁺::Tuple)
    F = streaming_z_flux(i, j, k, grid, first(schemes), M, w̃, first(fields), first(stencils), first(θ⁻), first(θ⁺))
    return (F, batch_streaming_z_shared(i, j, k, grid, Base.tail(schemes), M, w̃, Base.tail(fields), Base.tail(stencils), Base.tail(θ⁻), Base.tail(θ⁺))...)
end

@inline batch_streaming_z_distinct(i, j, k, grid, ::Tuple{}, ρAz, Δz⁻¹, w, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ()

@inline function batch_streaming_z_distinct(i, j, k, grid, schemes::Tuple, ρAz, Δz⁻¹, w, offsets::Tuple, fields::Tuple, stencils::Tuple, θ⁻::Tuple, θ⁺::Tuple)
    scheme = first(schemes)
    wᵀ = add_vertical_offset(w, first(offsets), i, j, k)
    w̃ = explicit_velocity_scale_scalar(wᵀ, Δz⁻¹, time_discretization(scheme)) * wᵀ
    F = streaming_z_flux(i, j, k, grid, scheme, ρAz * w̃, w̃, first(fields), first(stencils), first(θ⁻), first(θ⁺))
    return (F, batch_streaming_z_distinct(i, j, k, grid, Base.tail(schemes), ρAz, Δz⁻¹, w, Base.tail(offsets), Base.tail(fields), Base.tail(stencils), Base.tail(θ⁻), Base.tail(θ⁺))...)
end

# Dispatch on `offset::Tuple` vs shared `offset` so one z-streaming kernel serves both paths.
@inline function face_streaming_z_fluxes(i, j, k, grid, schemes, ρ, w, offset, fields, stencils, θ⁻, θ⁺)
    td = time_discretization(@inbounds schemes[1])
    wᵀ = add_vertical_offset(@inbounds(w[i, j, k]), offset, i, j, k)
    w̃ = explicit_velocity_scale_scalar(wᵀ, Δz⁻¹ᶜᶜᶠ(i, j, k, grid), td) * wᵀ
    M = ℑzᵃᵃᶠ(i, j, k, grid, ρ) * Azᶜᶜᶠ(i, j, k, grid) * w̃
    return batch_streaming_z_shared(i, j, k, grid, schemes, M, w̃, fields, stencils, θ⁻, θ⁺)
end

@inline function face_streaming_z_fluxes(i, j, k, grid, schemes, ρ, w, offsets::Tuple, fields, stencils, θ⁻, θ⁺)
    w₀ = @inbounds w[i, j, k]
    ρAz = ℑzᵃᵃᶠ(i, j, k, grid, ρ) * Azᶜᶜᶠ(i, j, k, grid)
    Δz⁻¹ = Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
    return batch_streaming_z_distinct(i, j, k, grid, schemes, ρAz, Δz⁻¹, w₀, offsets, fields, stencils, θ⁻, θ⁺)
end

@inline batch_store_zstream!(i, j, k, V⁻¹, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, sign, accumulate) = nothing

@inline function batch_store_zstream!(i, j, k, V⁻¹, Gs::Tuple, totals::Tuple, F⁻::Tuple, F⁺::Tuple, sign, accumulate)
    divergence = V⁻¹ * (first(totals) + (first(F⁺) - first(F⁻)))
    store_flux_divergence!(first(Gs), i, j, k, divergence, sign, accumulate)
    return batch_store_zstream!(i, j, k, V⁻¹, Base.tail(Gs), Base.tail(totals), Base.tail(F⁻), Base.tail(F⁺), sign, accumulate)
end

@kernel function _zstream_batched_flux_divergence!(Gs::NTuple{K, Any}, grid, schemes::NTuple{K, Any},
                                                   ρ, u, v, w, offset, fields::NTuple{K, Any},
                                                   sign::Val, accumulate::Val, x_faces) where K
    i, j = @index(Global, NTuple)
    zstream_flux_divergence!(i, j, Gs, grid, schemes, ρ, u, v, w, offset, fields, sign, accumulate, x_faces)
end

# The same, unless each of the tracers visits its own lines (see `TracerLines`)
@kernel function _zstream_unless_lines_are_visited!(Gs::NTuple{K, Any}, grid, schemes::NTuple{K, Any},
                                                    ρ, u, v, w, offset, fields::NTuple{K, Any}, counts,
                                                    sign::Val, accumulate::Val, x_faces) where K
    i, j = @index(Global, NTuple)
    if !visit_lines(counts, Val(REACHED), grid)
        zstream_flux_divergence!(i, j, Gs, grid, schemes, ρ, u, v, w, offset, fields, sign, accumulate, x_faces)
    end
end

@inline function zstream_flux_divergence!(i, j, Gs, grid, schemes, ρ, u, v, w, offset, fields, sign, accumulate, x_faces)
    Nz = size(grid, 3)
    later = zero(grid)

    stencils = init_z6_stencils(i, j, fields)
    θ⁻ = load_z_limiters(i, j, 0, schemes)
    θ⁰ = load_z_limiters(i, j, 1, schemes)

    F⁻ = face_streaming_z_fluxes(i, j, 1, grid, schemes, ρ, w, offset, fields, stencils, θ⁻, θ⁰)

    for k in 1:Nz
        totals, later = batch_flux_div_x(x_faces, i, j, k, grid, schemes, ρ, u, fields, later)
        totals = batch_add_flux_div_y(i, j, k, grid, totals, schemes, ρ, v, fields)

        stencils = advance_z6_stencils(i, j, k, stencils, fields)
        θ⁺ = load_z_limiters(i, j, k + 1, schemes)

        F⁺ = face_streaming_z_fluxes(i, j, k + 1, grid, schemes, ρ, w, offset, fields, stencils, θ⁰, θ⁺)
        V⁻¹ = V⁻¹ᶜᶜᶜ(i, j, k, grid)
        batch_store_zstream!(i, j, k, V⁻¹, Gs, totals, F⁻, F⁺, sign, accumulate)

        F⁻ = F⁺
        θ⁰ = θ⁺
    end
    return nothing
end

#####
##### General :xyz batched flux divergence (O(1)-register scalar-sequential sweep)
#####

@inline load_x_face_metrics(i, j, k, ::XFG, ρ, u) = nothing

@inline function load_x_face_metrics(i, j, k, grid, ρ, u)
    u⁺ = @inbounds u[i + 1, j, k]
    u⁻ = @inbounds u[i,     j, k]
    M⁺ = ℑxᶠᵃᵃ(i + 1, j, k, grid, ρ) * Axᶠᶜᶜ(i + 1, j, k, grid) * u⁺
    M⁻ = ℑxᶠᵃᵃ(i,     j, k, grid, ρ) * Axᶠᶜᶜ(i,     j, k, grid) * u⁻
    return (M⁻, M⁺, u⁻, u⁺)
end

@inline load_y_face_metrics(i, j, k, ::YFG, ρ, v) = nothing

@inline function load_y_face_metrics(i, j, k, grid, ρ, v)
    v⁺ = @inbounds v[i, j + 1, k]
    v⁻ = @inbounds v[i, j,     k]
    M⁺ = ℑyᵃᶠᵃ(i, j + 1, k, grid, ρ) * Ayᶜᶠᶜ(i, j + 1, k, grid) * v⁺
    M⁻ = ℑyᵃᶠᵃ(i, j,     k, grid, ρ) * Ayᶜᶠᶜ(i, j,     k, grid) * v⁻
    return (M⁻, M⁺, v⁻, v⁺)
end

@inline load_z_face_metrics(i, j, k, ::ZFG, schemes, ρ, w, offset) = nothing
@inline load_z_face_metrics(i, j, k, ::ZFG, schemes, ρ, w, offsets::Tuple) = nothing

@inline function load_z_face_metrics(i, j, k, grid, schemes, ρ, w, offset)
    td = time_discretization(@inbounds schemes[1])
    wᵀ⁺ = add_vertical_offset(@inbounds(w[i, j, k + 1]), offset, i, j, k + 1)
    wᵀ⁻ = add_vertical_offset(@inbounds(w[i, j, k]),     offset, i, j, k)
    w̃⁺ = explicit_velocity_scale_scalar(wᵀ⁺, Δz⁻¹ᶜᶜᶠ(i, j, k + 1, grid), td) * wᵀ⁺
    w̃⁻ = explicit_velocity_scale_scalar(wᵀ⁻, Δz⁻¹ᶜᶜᶠ(i, j, k,     grid), td) * wᵀ⁻
    M⁺ = ℑzᵃᵃᶠ(i, j, k + 1, grid, ρ) * Azᶜᶜᶠ(i, j, k + 1, grid) * w̃⁺
    M⁻ = ℑzᵃᵃᶠ(i, j, k,     grid, ρ) * Azᶜᶜᶠ(i, j, k,     grid) * w̃⁻
    return (M⁻, M⁺, w̃⁻, w̃⁺)
end

@inline function load_z_face_metrics(i, j, k, grid, schemes, ρ, w, offsets::Tuple)
    w⁺ = @inbounds w[i, j, k + 1]
    w⁻ = @inbounds w[i, j, k]
    ρAz⁺ = ℑzᵃᵃᶠ(i, j, k + 1, grid, ρ) * Azᶜᶜᶠ(i, j, k + 1, grid)
    ρAz⁻ = ℑzᵃᵃᶠ(i, j, k,     grid, ρ) * Azᶜᶜᶠ(i, j, k,     grid)
    Δz⁻¹⁺ = Δz⁻¹ᶜᶜᶠ(i, j, k + 1, grid)
    Δz⁻¹⁻ = Δz⁻¹ᶜᶜᶠ(i, j, k,     grid)
    return (ρAz⁻, ρAz⁺, Δz⁻¹⁻, Δz⁻¹⁺, w⁻, w⁺)
end

@inline scalar_flux_div_x(i, j, k, grid, scheme, c, ::Nothing) = zero(grid)

@inline function scalar_flux_div_x(i, j, k, grid, scheme, c, x_metrics)
    M⁻, M⁺, u⁻, u⁺ = x_metrics
    return M⁺ * upwind_reconstructed_tracer_x(i + 1, j, k, grid, scheme, u⁺, c) -
           M⁻ * upwind_reconstructed_tracer_x(i,     j, k, grid, scheme, u⁻, c)
end

@inline scalar_flux_div_y(i, j, k, grid, scheme, c, ::Nothing) = zero(grid)

@inline function scalar_flux_div_y(i, j, k, grid, scheme, c, y_metrics)
    M⁻, M⁺, v⁻, v⁺ = y_metrics
    return M⁺ * upwind_reconstructed_tracer_y(i, j + 1, k, grid, scheme, v⁺, c) -
           M⁻ * upwind_reconstructed_tracer_y(i, j,     k, grid, scheme, v⁻, c)
end

@inline scalar_flux_div_z(i, j, k, grid, scheme, c, ::Nothing, offset) = zero(grid)

@inline function scalar_flux_div_z(i, j, k, grid, scheme, c, z_metrics::NTuple{4, Any}, offset)
    M⁻, M⁺, w̃⁻, w̃⁺ = z_metrics
    F⁺ = mask_vertical_tracer_flux(i, j, k + 1, grid, M⁺ * upwind_reconstructed_tracer_z(i, j, k + 1, grid, scheme, w̃⁺, c))
    F⁻ = mask_vertical_tracer_flux(i, j, k,     grid, M⁻ * upwind_reconstructed_tracer_z(i, j, k,     grid, scheme, w̃⁻, c))
    return F⁺ - F⁻
end

@inline function scalar_flux_div_z(i, j, k, grid, scheme, c, z_metrics::NTuple{6, Any}, offset)
    ρAz⁻, ρAz⁺, Δz⁻¹⁻, Δz⁻¹⁺, w⁻, w⁺ = z_metrics
    td = time_discretization(scheme)
    wᵀ⁺ = add_vertical_offset(w⁺, offset, i, j, k + 1)
    wᵀ⁻ = add_vertical_offset(w⁻, offset, i, j, k)
    w̃⁺ = explicit_velocity_scale_scalar(wᵀ⁺, Δz⁻¹⁺, td) * wᵀ⁺
    w̃⁻ = explicit_velocity_scale_scalar(wᵀ⁻, Δz⁻¹⁻, td) * wᵀ⁻
    F⁺ = mask_vertical_tracer_flux(i, j, k + 1, grid, (ρAz⁺ * w̃⁺) * upwind_reconstructed_tracer_z(i, j, k + 1, grid, scheme, w̃⁺, c))
    F⁻ = mask_vertical_tracer_flux(i, j, k,     grid, (ρAz⁻ * w̃⁻) * upwind_reconstructed_tracer_z(i, j, k,     grid, scheme, w̃⁻, c))
    return F⁺ - F⁻
end

@inline head_offset(offset) = offset
@inline head_offset(offsets::Tuple) = first(offsets)
@inline tail_offset(offset) = offset
@inline tail_offset(offsets::Tuple) = Base.tail(offsets)

@inline store_batched_xyz_flux_divergence!(i, j, k, grid, V⁻¹, ::Tuple{}, ::Tuple{}, ::Tuple{}, x_metrics, y_metrics, z_metrics, offset, sign, accumulate) = nothing

@inline function store_batched_xyz_flux_divergence!(i, j, k, grid, V⁻¹, Gs::Tuple, schemes::Tuple, fields::Tuple,
                                                    x_metrics, y_metrics, z_metrics, offset, sign, accumulate)
    scheme = first(schemes)
    c = first(fields)
    dx = scalar_flux_div_x(i, j, k, grid, scheme, c, x_metrics)
    dy = scalar_flux_div_y(i, j, k, grid, scheme, c, y_metrics)
    dz = scalar_flux_div_z(i, j, k, grid, scheme, c, z_metrics, head_offset(offset))
    store_flux_divergence!(first(Gs), i, j, k, V⁻¹ * (dx + dy + dz), sign, accumulate)
    return store_batched_xyz_flux_divergence!(i, j, k, grid, V⁻¹, Base.tail(Gs), Base.tail(schemes), Base.tail(fields),
                                              x_metrics, y_metrics, z_metrics, tail_offset(offset), sign, accumulate)
end

@kernel function _xyz_batched_flux_divergence!(Gs::NTuple{K, Any}, grid, schemes::NTuple{K, Any},
                                               ρ, u, v, w, offset, fields::NTuple{K, Any},
                                               sign::Val, accumulate::Val) where K
    i, j, k = @index(Global, NTuple)
    x_metrics = load_x_face_metrics(i, j, k, grid, ρ, u)
    y_metrics = load_y_face_metrics(i, j, k, grid, ρ, v)
    z_metrics = load_z_face_metrics(i, j, k, grid, schemes, ρ, w, offset)
    V⁻¹ = V⁻¹ᶜᶜᶜ(i, j, k, grid)
    store_batched_xyz_flux_divergence!(i, j, k, grid, V⁻¹, Gs, schemes, fields,
                                       x_metrics, y_metrics, z_metrics, offset, sign, accumulate)
end

@inline Utils.kernel_backend(arch, grid, ::typeof(_xyz_batched_flux_divergence!)) =
    Utils.with_kernel_hints(device(arch); Utils.division_hints()..., dual_scalar_slp = true)

# Nothing spills with 96 registers. With 64, up to 440 bytes do.
@inline Utils.kernel_backend(arch, grid, ::Union{typeof(_zstream_batched_flux_divergence!), typeof(_zstream_unless_lines_are_visited!)}) =
    Utils.with_kernel_hints(device(arch); Utils.division_hints()..., dual_scalar_slp = true, maxregs = 96)

# With fewer registers more warps fit, but a thread waits more often on each level, because `ptxas` spreads its loads. On an H100
# with 96 registers, 3 scalars have 8 waits per level and 20 warps, and 4 scalars 13 waits. 4 scalars with 128 have 8 waits and 16 warps.
# Listing `F112` in the environment variable `AEOLUS_INFRA_DISABLE` gives all of them 96.
zstream_registers(::Val{K}) where K = K > 3 && !Utils.switched_off("F112") ? 128 : 96

@inline function launch_flux_divergence_batch!(Gs::NTuple{K, Any}, grid, schemes::NTuple{K, Any},
                                               U, fields::NTuple{K, Any}, density, offset,
                                               sign::Val, accumulate::Val) where K
    arch = architecture(grid)
    workgroup = advection_workgroup(arch)
    shared = !(offset isa Tuple) &&
             all_same_vertical_time_discretization(time_discretization(first(schemes)), Base.tail(schemes))
    zstream = use_zstream_advection(grid, schemes) && (shared ? K <= 4 : K <= 3)
    lines = map(tracer_lines, schemes)
    maxregs = zstream_registers(Val(K))
    x_faces = zstream ? shared_x_faces(arch, grid, workgroup, schemes, fields) : nothing

    if zstream && all(map(are_current, lines, fields))
        offsets = offset isa Tuple || shared ? offset : ntuple(_ -> offset, Val(K))
        launch_visits_or_batch!(arch, grid, Gs, schemes, U, fields, density, offsets, lines, sign, accumulate; x_faces, maxregs)
    elseif shared
        if zstream
            launch!(arch, grid, :xy, _zstream_batched_flux_divergence!,
                    Gs, grid, schemes, density, U.u, U.v, U.w, offset, fields, sign, accumulate, x_faces; workgroup, maxregs)
        else
            launch!(arch, grid, :xyz, _xyz_batched_flux_divergence!,
                    Gs, grid, schemes, density, U.u, U.v, U.w, offset, fields, sign, accumulate; workgroup)
        end
    else
        offsets = offset isa Tuple ? offset : ntuple(_ -> offset, Val(K))
        if zstream
            launch!(arch, grid, :xy, _zstream_batched_flux_divergence!,
                    Gs, grid, schemes, density, U.u, U.v, U.w, offsets, fields, sign, accumulate, x_faces; workgroup, maxregs)
        else
            launch!(arch, grid, :xyz, _xyz_batched_flux_divergence!,
                    Gs, grid, schemes, density, U.u, U.v, U.w, offsets, fields, sign, accumulate; workgroup)
        end
    end

    return nothing
end

@inline split_offset(::Val, offset) = (offset, offset)
@inline split_offset(batch_size::Val, offsets::Tuple) = split_tuple(batch_size, offsets)

@inline launch_flux_divergence_chunks!(::Tuple{}, grid, ::Tuple{}, U, ::Tuple{}, density, offset, sign::Val, accumulate::Val, ::Val) = nothing

@inline function launch_flux_divergence_chunks!(Gs::Tuple, grid, schemes::Tuple, U, fields::Tuple,
                                                density, offset, sign::Val, accumulate::Val, batch_size::Val)
    head_tendencies, tail_tendencies = split_tuple(batch_size, Gs)
    head_schemes, tail_schemes = split_tuple(batch_size, schemes)
    head_fields, tail_fields = split_tuple(batch_size, fields)
    head_offset, tail_offset = split_offset(batch_size, offset)
    launch_flux_divergence_batch!(head_tendencies, grid, head_schemes, U, head_fields, density, head_offset, sign, accumulate)
    return launch_flux_divergence_chunks!(tail_tendencies, grid, tail_schemes, U, tail_fields, density, tail_offset, sign, accumulate, batch_size)
end

"""
$(SIGNATURES)

Compute the advective flux divergence of `K` tracers `fields` into `Gs` using fused batched
kernels of up to `batch_size` scalars per launch, sharing horizontal velocities, `density`
(default `1` for Boussinesq models), grid metrics, and (when `vertical_velocity_offset` is
shared across a batch) the vertical velocity and adaptive implicit split.

Output fields `Gs` must not alias any input field in `fields`. Set `vertical_velocity_offset`
to `nothing`, a single `ZFaceField` shared across all `K` tracers, or an `NTuple{K}` of
per-tracer optional `ZFaceField`s/`nothing`. `sign = Val(-1)` stores `-div` (default) and
`accumulate = Val(true)` adds onto `Gs`.
"""
function batched_tracer_flux_divergence!(Gs::NTuple{K, Any}, grid,
                                         schemes::NTuple{K, AbstractUpwindBiasedAdvectionScheme},
                                         U, fields::NTuple{K, Any};
                                         density = 1,
                                         vertical_velocity_offset = nothing,
                                         sign::Val = Val(-1),
                                         accumulate::Val = Val(false),
                                         batch_size::Val{B} = Val(4)) where {K, B}
    B > 0 || throw(ArgumentError("batch_size must be positive"))
    K == 0 && return nothing
    if vertical_velocity_offset isa Tuple && length(vertical_velocity_offset) != K
        throw(ArgumentError("vertical_velocity_offset tuple length must match the number of tracers ($K)"))
    end
    # Tracers that leave out lines get batches of their own, because the others keep a whole batch busy
    offsets = vertical_velocity_offset
    chunks!((Gs, schemes, fields), offsets) =
        launch_flux_divergence_chunks!(Gs, grid, schemes, U, fields, density, offsets, sign, accumulate, batch_size)
    if offsets isa Tuple
        with, without = split_by_lines(schemes, Gs, schemes, fields, offsets)
        foreach(part -> chunks!(Base.front(part), last(part)), (with, without))
    else
        foreach(part -> chunks!(part, offsets), split_by_lines(schemes, Gs, schemes, fields))
    end
    return nothing
end

#####
##### Batched K-scalar bounds-preserving limiters
#####

@inline step_batched_limiters!(i, j, k, grid, ::Tuple{}, ::Tuple{}, ::Tuple{}) = nothing

@inline function step_batched_limiters!(i, j, k, grid, limiters::Tuple, schemes::Tuple, fields::Tuple)
    @inbounds first(limiters)[i, j, k] = bounds_preserving_limiter(i, j, k, grid, first(schemes), first(fields))
    return step_batched_limiters!(i, j, k, grid, Base.tail(limiters), Base.tail(schemes), Base.tail(fields))
end

@kernel function _compute_batched_bounds_preserving_limiter!(limiters::NTuple{K, Any}, grid, schemes::NTuple{K, Any}, fields::NTuple{K, Any}) where K
    i, j, k = @index(Global, NTuple)
    step_batched_limiters!(i, j, k, grid, limiters, schemes, fields)
end

# The same, unless each of the tracers visits its own lines (see `TracerLines`). Launched over columns, because then
# a hundredth of the workgroups starts only to return
@kernel function _compute_limiter_unless_lines_are_visited!(limiters::NTuple{K, Any}, grid, schemes::NTuple{K, Any}, fields::NTuple{K, Any}, counts) where K
    i, j = @index(Global, NTuple)
    if !visit_lines(counts, Val(OCCUPIED), grid)
        for k in 1:size(grid, 3)
            step_batched_limiters!(i, j, k, grid, limiters, schemes, fields)
        end
    end
end

@inline Utils.kernel_backend(arch, grid, ::Union{typeof(_compute_batched_bounds_preserving_limiter!), typeof(_compute_limiter_unless_lines_are_visited!)}) =
    Utils.with_kernel_hints(device(arch); Utils.math_hints()...)

@inline function launch_limiter_batch!(schemes::NTuple{K, BoundsPreservingWENO}, grid, fields::NTuple{K, Any}) where K
    limiters = map(scheme -> scheme.bounds.limiter, schemes)
    parameters = horizontally_extended_interior_kernel_parameters(grid)
    lines = map(tracer_lines, schemes)
    if all(!isnothing, lines)
        launch_limiter_visits_or_batch!(parameters, limiters, grid, schemes, fields, lines)
    else
        launch!(architecture(grid), grid, parameters, _compute_batched_bounds_preserving_limiter!, limiters, grid, schemes, fields)
        foreach(forget_lines!, lines)
    end
    return limiters
end

@inline launch_limiter_chunks!(::Tuple{}, grid, ::Tuple{}, ::Val) = ()

@inline function launch_limiter_chunks!(schemes::Tuple, grid, fields::Tuple, batch_size::Val)
    head_schemes, tail_schemes = split_tuple(batch_size, schemes)
    head_fields, tail_fields = split_tuple(batch_size, fields)
    limiters = launch_limiter_batch!(head_schemes, grid, head_fields)
    return (limiters..., launch_limiter_chunks!(tail_schemes, grid, tail_fields, batch_size)...)
end

"""
$(SIGNATURES)

Compute the bounds-preserving rescaling factors ``θ`` for a tuple of bounds-preserving
`schemes` and corresponding tracers `fields` using batched kernels of up to `batch_size`
scalars per launch, without filling halos. Call `fill_bottom_and_top_halo!` once on all
returned limiter fields afterwards.
"""
function compute_bounds_preserving_limiters!(schemes::NTuple{K, BoundsPreservingWENO}, grid, fields::NTuple{K, Any};
                                             batch_size::Val{B} = Val(2)) where {K, B}
    B > 0 || throw(ArgumentError("batch_size must be positive"))
    K == 0 && return ()
    # Only the launch for tracers that leave out lines finds these lines, so they get batches of their own
    with, without = split_by_lines(schemes, schemes, fields)
    launch_limiter_chunks!(without[1], grid, without[2], batch_size)
    launch_limiter_chunks!(with[1], grid, with[2], batch_size)
    find_reached_lines!(map(tracer_lines, with[1]), grid)
    return map(scheme -> scheme.bounds.limiter, schemes)
end

@inline unwrap_limiter_scheme(scheme) = scheme
@inline unwrap_limiter_scheme(scheme::FluxFormAdvection) = scheme.z

@inline select_bounds_preserving(::Tuple{}, ::Tuple{}) = ((), ())

@inline function select_bounds_preserving(schemes::Tuple, fields::Tuple)
    scheme = unwrap_limiter_scheme(first(schemes))
    field = first(fields)
    rest_schemes, rest_fields = select_bounds_preserving(Base.tail(schemes), Base.tail(fields))
    if scheme isa BoundsPreservingWENO && !isnothing(field)
        return ((scheme, rest_schemes...), (field, rest_fields...))
    else
        return (rest_schemes, rest_fields)
    end
end

"""
$(SIGNATURES)

Refresh the bounds-preserving rescaling factors ``θ`` for every bounds-preserving entry in
`schemes` using batched limiter kernels (up to `batch_size` scalars per launch) followed by
a single batched `fill_bottom_and_top_halo!` over all limiter fields.
"""
function update_bounds_preserving_limiters!(schemes::Tuple, grid, fields::Tuple; batch_size::Val{B} = Val(2)) where B
    B > 0 || throw(ArgumentError("batch_size must be positive"))
    limited_schemes, limited_fields = select_bounds_preserving(schemes, fields)
    isempty(limited_schemes) && return nothing
    limiters = compute_bounds_preserving_limiters!(limited_schemes, grid, limited_fields; batch_size)
    fill_bottom_and_top_halo!(limiters)
    return nothing
end
