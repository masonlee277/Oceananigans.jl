const BoundsPreservingWENO5 = WENO{3, <:Any, <:Any, <:Any, <:BoundsPreservation}

use_streaming_vertical_weno() = get(ENV, "OCEANANIGANS_WENO5_Z_STREAMING", "0") == "1"
use_async_horizontal_weno()   = get(ENV, "OCEANANIGANS_WENO5_CP_ASYNC", "0") == "1"

#####
##### Register-sliding z-streaming vertical WENO5 flux divergence
#####

@inline immersed_vertical_flux(i, j, k, grid, F) = F
@inline immersed_vertical_flux(i, j, k, ibg::ImmersedTopIBG, F) = conditional_flux_ccf(i, j, k, ibg, zero(ibg), F)

@inline initial_vertical_limiter(i, j, ::WENO{3}) = nothing
@inline initial_vertical_limiter(i, j, scheme::BoundsPreservingWENO5) = @inbounds (scheme.bounds.limiter[i, j, 0], scheme.bounds.limiter[i, j, 1])

@inline advance_vertical_limiter(i, j, k, ::WENO{3}, θ) = nothing
@inline advance_vertical_limiter(i, j, k, scheme::BoundsPreservingWENO5, θ) = @inbounds (θ[2], scheme.bounds.limiter[i, j, k + 1])

@inline function streaming_vertical_face_flux(i, j, k, grid, scheme::WENO{3}, w, c, ψ, θ)
    @inbounds w̃ = w[i, j, k]
    ψₛ = extrapolate_stencil(ψ, i, j, k, grid, scheme, Val(3), (Center(), Center(), Center()), c)
    cᴿ = weno_reconstruct_stencil(ψₛ, grid, scheme, bias(w̃))
    F = Azᶜᶜᶠ(i, j, k, grid) * w̃ * cᴿ
    s = explicit_velocity_scaleᶜᶜᶠ(i, j, k, grid, scheme, TimeSteppers.time_discretization(scheme), w)
    return immersed_vertical_flux(i, j, k, grid, s * F)
end

@inline function streaming_vertical_face_flux(i, j, k, grid, scheme::BoundsPreservingWENO5, w, c, ψ, θ)
    ψₛ = extrapolate_stencil(ψ, i, j, k, grid, scheme, Val(3), (Center(), Center(), Center()), c)
    cᴸ = rescaled_reconstruction(weno_reconstruct_stencil(ψₛ, grid, scheme, LeftBias),  @inbounds(ψ[3]), θ[1])
    cᴿ = rescaled_reconstruction(weno_reconstruct_stencil(ψₛ, grid, scheme, RightBias), @inbounds(ψ[4]), θ[2])
    wᶠ = @inbounds explicit_velocity_scaleᶜᶜᶠ(i, j, k, grid, scheme, scheme.time_discretization, w) * w[i, j, k]
    return Azᶜᶜᶠ(i, j, k, grid) * upwind_biased_product(wᶠ, cᴸ, cᴿ)
end

@kernel function _streaming_vertical_weno5_flux_divergence!(divergence, grid, scheme, w, c, ::Val{accumulate}) where accumulate
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    c₁ = @inbounds c[i, j, -2]
    c₂ = @inbounds c[i, j, -1]
    c₃ = @inbounds c[i, j,  0]
    c₄ = @inbounds c[i, j,  1]
    c₅ = @inbounds c[i, j,  2]
    c₆ = @inbounds c[i, j,  3]

    θ  = initial_vertical_limiter(i, j, scheme)
    F⁻ = streaming_vertical_face_flux(i, j, 1, grid, scheme, w, c, (c₁, c₂, c₃, c₄, c₅, c₆), θ)

    for k in 1:Nz
        c₁, c₂, c₃, c₄, c₅ = c₂, c₃, c₄, c₅, c₆
        c₆ = @inbounds c[i, j, k + 3]
        θ  = advance_vertical_limiter(i, j, k, scheme, θ)
        F⁺ = streaming_vertical_face_flux(i, j, k + 1, grid, scheme, w, c, (c₁, c₂, c₃, c₄, c₅, c₆), θ)

        if !inactive_cell(i, j, k, grid)
            ∇F = V⁻¹ᶜᶜᶜ(i, j, k, grid) * (F⁺ - F⁻)
            if accumulate
                @inbounds divergence[i, j, k] += ∇F
            else
                @inbounds divergence[i, j, k] = ∇F
            end
        end

        F⁻ = F⁺
    end
end

"""
$(SIGNATURES)

Compute the vertical WENO tracer flux divergence ``V⁻¹ δz(Az w c)`` into `divergence`. For
fifth-order WENO (`WENO(order=5)`), march each `(i, j)` column vertically in registers; other
WENO orders fall back to the standard 3D vertical kernel. When `accumulate` is `true`, add the
result to `divergence`; otherwise overwrite it.
"""
function streaming_vertical_weno_flux_divergence!(divergence, grid, scheme::WENO{3}, w, c; accumulate::Bool=false)
    if grid isa ZFG || w isa ZeroField || c isa ZeroField
        accumulate || fill!(divergence, zero(grid))
        return divergence
    end

    launch!(architecture(grid), grid, :xy, _streaming_vertical_weno5_flux_divergence!,
            divergence, grid, scheme, w, c, Val(accumulate))
    return divergence
end

function streaming_vertical_weno_flux_divergence!(divergence, grid, scheme::WENO, w, c; accumulate::Bool=false)
    if grid isa ZFG || w isa ZeroField || c isa ZeroField
        accumulate || fill!(divergence, zero(grid))
        return divergence
    end

    launch!(architecture(grid), grid, :xyz, _vertical_weno_flux_divergence!,
            divergence, grid, scheme, w, c, Val(accumulate))
    return divergence
end

#####
##### Horizontal WENO flux divergence and opt-in 3D tracer dispatcher
#####

@inline function horizontal_weno_flux_divergence_cell(i, j, k, grid, scheme::WENO, u, v, c)
    ∇F = δxᶜᵃᵃ(i, j, k, grid, _advective_tracer_flux_x, scheme, u, c) + δyᵃᶜᵃ(i, j, k, grid, _advective_tracer_flux_y, scheme, v, c)
    return V⁻¹ᶜᶜᶜ(i, j, k, grid) * ∇F
end

@inline function horizontal_weno_flux_divergence_cell(i, j, k, grid, scheme::BoundsPreservingWENO, u, v, c)
    ∇F = bounded_tracer_flux_divergence_x(i, j, k, grid, scheme, 1, u, c) + bounded_tracer_flux_divergence_y(i, j, k, grid, scheme, 1, v, c)
    return V⁻¹ᶜᶜᶜ(i, j, k, grid) * ∇F
end

@inline vertical_weno_flux_divergence_cell(i, j, k, grid, scheme::WENO, w, c) = V⁻¹ᶜᶜᶜ(i, j, k, grid) * δzᵃᵃᶜ(i, j, k, grid, _advective_tracer_flux_z, scheme, w, c)
@inline vertical_weno_flux_divergence_cell(i, j, k, grid, scheme::BoundsPreservingWENO, w, c) = V⁻¹ᶜᶜᶜ(i, j, k, grid) * bounded_tracer_flux_divergence_z(i, j, k, grid, scheme, 1, w, c)

@kernel function _horizontal_weno_flux_divergence!(divergence, grid, scheme, u, v, c, ::Val{accumulate}) where accumulate
    i, j, k = @index(Global, NTuple)
    ∇F = horizontal_weno_flux_divergence_cell(i, j, k, grid, scheme, u, v, c)
    if accumulate
        @inbounds divergence[i, j, k] += ∇F
    else
        @inbounds divergence[i, j, k] = ∇F
    end
end

@kernel function _vertical_weno_flux_divergence!(divergence, grid, scheme, w, c, ::Val{accumulate}) where accumulate
    i, j, k = @index(Global, NTuple)
    ∇F = vertical_weno_flux_divergence_cell(i, j, k, grid, scheme, w, c)
    if accumulate
        @inbounds divergence[i, j, k] += ∇F
    else
        @inbounds divergence[i, j, k] = ∇F
    end
end

@kernel function _standard_weno_flux_divergence!(divergence, grid, scheme, velocities, c)
    i, j, k = @index(Global, NTuple)
    @inbounds divergence[i, j, k] = div_Uc(i, j, k, grid, scheme, velocities, c)
end

function launch_horizontal_weno_flux_divergence!(arch, grid, scheme, divergence, u, v, c, accumulate::Val, use_async::Bool)
    launch!(arch, grid, :xyz, _horizontal_weno_flux_divergence!, divergence, grid, scheme, u, v, c, accumulate)
    return nothing
end

"""
$(SIGNATURES)

Compute the horizontal WENO tracer flux divergence ``V⁻¹ (δx(Ax u c) + δy(Ay v c))`` into
`divergence`. When `use_async` is `true` for fifth-order WENO on supported GPU architectures
(`sm_80+`), prefetch horizontal tiles into shared memory using asynchronous copies; otherwise use
the portable kernel.
"""
function horizontal_weno_flux_divergence!(divergence, grid, scheme::WENO, u, v, c;
                                          accumulate::Bool = false,
                                          use_async::Bool = use_async_horizontal_weno())
    if c isa ZeroField || (u isa ZeroField && v isa ZeroField)
        accumulate || fill!(divergence, zero(grid))
        return divergence
    end

    launch_horizontal_weno_flux_divergence!(architecture(grid), grid, scheme, divergence, u, v, c, Val(accumulate), use_async)
    return divergence
end

"""
$(SIGNATURES)

Compute the three-dimensional WENO tracer flux divergence ``∇⋅(u c)`` into `divergence`. By default
(`vertical_streaming=false`, `async_horizontal=false`), launch the standard single-pass 3D kernel.
Setting `vertical_streaming=true` (or `ENV["OCEANANIGANS_WENO5_Z_STREAMING"] = "1"`) enables the
register-sliding vertical pass for fifth-order WENO; setting `async_horizontal=true` (or
`ENV["OCEANANIGANS_WENO5_CP_ASYNC"] = "1"`) enables asynchronous shared-memory horizontal tiling
for fifth-order WENO on `sm_80+` CUDA GPUs.
"""
function tracer_weno_flux_divergence!(divergence, grid, scheme::WENO, velocities, c;
                                      vertical_streaming::Bool = use_streaming_vertical_weno(),
                                      async_horizontal::Bool = use_async_horizontal_weno())
    arch = architecture(grid)
    if !vertical_streaming && !async_horizontal
        launch!(arch, grid, :xyz, _standard_weno_flux_divergence!, divergence, grid, scheme, velocities, c)
        return divergence
    end

    horizontal_weno_flux_divergence!(divergence, grid, scheme, velocities.u, velocities.v, c;
                                     accumulate=false, use_async=async_horizontal)

    if vertical_streaming
        streaming_vertical_weno_flux_divergence!(divergence, grid, scheme, velocities.w, c; accumulate=true)
    elseif !(grid isa ZFG || velocities.w isa ZeroField || c isa ZeroField)
        launch!(arch, grid, :xyz, _vertical_weno_flux_divergence!, divergence, grid, scheme, velocities.w, c, Val(true))
    end

    return divergence
end

#####
##### Direction-parameterized momentum WENO5 (+ AIVA) z-streaming and horizontal dispatch
#####

const MomentumDirection = Union{Val{1}, Val{2}, Val{3}}

@inline momentum_location(::Val{1}) = (Face(),   Center(), Center())
@inline momentum_location(::Val{2}) = (Center(), Face(),   Center())
@inline momentum_location(::Val{3}) = (Center(), Center(), Face())

@inline momentum_inverse_volume(i, j, k, grid, ::Val{1}) = V⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline momentum_inverse_volume(i, j, k, grid, ::Val{2}) = V⁻¹ᶜᶠᶜ(i, j, k, grid)
@inline momentum_inverse_volume(i, j, k, grid, ::Val{3}) = V⁻¹ᶜᶜᶠ(i, j, k, grid)

@inline momentum_vertical_flux_index(k, ::Union{Val{1}, Val{2}}) = k
@inline momentum_vertical_flux_index(k, ::Val{3}) = k - 1

@inline function momentum_periphery_offsets(grid, direction, exclude_periphery::Bool)
    exclude_periphery || return (0, 0, 0)
    ℓx, ℓy, ℓz = momentum_location(direction)
    return (Utils.periphery_offset(ℓx, grid, Val(1)),
            Utils.periphery_offset(ℓy, grid, Val(2)),
            Utils.periphery_offset(ℓz, grid, Val(3)))
end

@inline initial_momentum_vertical_transport(i, j, start_z, grid, W, ::Union{Val{1}, Val{2}}) = nothing
@inline initial_momentum_vertical_transport(i, j, start_z, grid, W, ::Val{3}) = Az_qᶜᶜᶠ(i, j, start_z - 1, grid, W)

@inline momentum_vertical_transport(i, j, k, grid, W, ::Val{1}, previous) = ℑxᶠᵃᵃ(i, j, k, grid, Az_qᶜᶜᶠ, W), nothing
@inline momentum_vertical_transport(i, j, k, grid, W, ::Val{2}, previous) = ℑyᵃᶠᵃ(i, j, k, grid, Az_qᶜᶜᶠ, W), nothing

@inline function momentum_vertical_transport(i, j, k, grid, W, ::Val{3}, previous)
    next = Az_qᶜᶜᶠ(i, j, k, grid, W)
    return convert(eltype(grid), 1//2) * (previous + next), next
end

@inline momentum_vertical_velocity_scale(i, j, k, grid, scheme, td, w, ::Val{1}) = explicit_velocity_scaleᶠᶜᶠ(i, j, k, grid, scheme, td, w)
@inline momentum_vertical_velocity_scale(i, j, k, grid, scheme, td, w, ::Val{2}) = explicit_velocity_scaleᶜᶠᶠ(i, j, k, grid, scheme, td, w)
@inline momentum_vertical_velocity_scale(i, j, k, grid, scheme, td, w, ::Val{3}) = explicit_velocity_scaleᶜᶜᶜ(i, j, k, grid, scheme, td, w)

@inline scaled_momentum_vertical_flux(i, j, k, grid, scheme, ::Val{1}, W, vertical_velocity, u) = explicit_velocity_scaleᶠᶜᶠ(i, j, k, grid, scheme, TimeSteppers.time_discretization(scheme), vertical_velocity) * advective_momentum_flux_Wu(i, j, k, grid, scheme, ExplicitTimeDiscretization(), W, u)
@inline scaled_momentum_vertical_flux(i, j, k, grid, scheme, ::Val{2}, W, vertical_velocity, v) = explicit_velocity_scaleᶜᶠᶠ(i, j, k, grid, scheme, TimeSteppers.time_discretization(scheme), vertical_velocity) * advective_momentum_flux_Wv(i, j, k, grid, scheme, ExplicitTimeDiscretization(), W, v)
@inline scaled_momentum_vertical_flux(i, j, k, grid, scheme, ::Val{3}, W, vertical_velocity, w) = explicit_velocity_scaleᶜᶜᶜ(i, j, k, grid, scheme, TimeSteppers.time_discretization(scheme), vertical_velocity) * advective_momentum_flux_Ww(i, j, k, grid, scheme, ExplicitTimeDiscretization(), W, w)

@inline horizontal_momentum_flux_sum(i, j, k, grid, scheme, ::Val{1}, U, V, u) = δxᶠᵃᵃ(i, j, k, grid, _advective_momentum_flux_Uu, scheme, U, u) + δyᵃᶜᵃ(i, j, k, grid, _advective_momentum_flux_Vu, scheme, V, u)
@inline horizontal_momentum_flux_sum(i, j, k, grid, scheme, ::Val{2}, U, V, v) = δxᶜᵃᵃ(i, j, k, grid, _advective_momentum_flux_Uv, scheme, U, v) + δyᵃᶠᵃ(i, j, k, grid, _advective_momentum_flux_Vv, scheme, V, v)
@inline horizontal_momentum_flux_sum(i, j, k, grid, scheme, ::Val{3}, U, V, w) = δxᶜᵃᵃ(i, j, k, grid, _advective_momentum_flux_Uw, scheme, U, w) + δyᵃᶜᵃ(i, j, k, grid, _advective_momentum_flux_Vw, scheme, V, w)

@inline vertical_momentum_flux_difference(i, j, k, grid, scheme, direction::Union{Val{1}, Val{2}}, W, vertical_velocity, ϕ) = δzᵃᵃᶜ(i, j, k, grid, scaled_momentum_vertical_flux, scheme, direction, W, vertical_velocity, ϕ)
@inline vertical_momentum_flux_difference(i, j, k, grid, scheme, direction::Val{3}, W, vertical_velocity, ϕ) = δzᵃᵃᶠ(i, j, k, grid, scaled_momentum_vertical_flux, scheme, direction, W, vertical_velocity, ϕ)

@inline function momentum_vertical_face_flux(i, j, k, grid, scheme::WENO{3}, direction, w̃, vertical_velocity, ϕ, ψ)
    flux_index = momentum_vertical_flux_index(k, direction)
    ψₛ = extrapolate_stencil(ψ, i, j, k, grid, scheme, Val(3), momentum_location(direction), ϕ)
    ϕᴿ = weno_reconstruct_stencil(ψₛ, grid, scheme, bias(w̃))
    s  = momentum_vertical_velocity_scale(i, j, flux_index, grid, scheme, TimeSteppers.time_discretization(scheme), vertical_velocity, direction)
    return s * (w̃ * ϕᴿ)
end

@inline function streaming_momentum_vertical_face_flux(i, j, k, grid, scheme::WENO{3}, direction, W, vertical_velocity, ϕ, ψ, previous_transport)
    w̃, next_transport = momentum_vertical_transport(i, j, k, grid, W, direction, previous_transport)
    return momentum_vertical_face_flux(i, j, k, grid, scheme, direction, w̃, vertical_velocity, ϕ, ψ), next_transport
end

@kernel function _zero_momentum_divergence!(divergence)
    i, j, k = @index(Global, NTuple)
    @inbounds divergence[i, j, k] = zero(eltype(divergence))
end

function zero_momentum_divergence!(divergence, grid, exclude_periphery::Bool)
    launch!(architecture(grid), grid, :xyz, _zero_momentum_divergence!, divergence; exclude_periphery)
    return divergence
end

@kernel function _streaming_momentum_weno5_flux_divergence!(divergence, grid, scheme, direction, U, V, W, vertical_velocity, ϕ,
                                                            start_z, ::Val{include_horizontal}, ::Val{accumulate},
                                                            ::Val{skip_inactive}) where {include_horizontal, accumulate, skip_inactive}
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    ϕ₁ = @inbounds ϕ[i, j, start_z - 3]
    ϕ₂ = @inbounds ϕ[i, j, start_z - 2]
    ϕ₃ = @inbounds ϕ[i, j, start_z - 1]
    ϕ₄ = @inbounds ϕ[i, j, start_z]
    ϕ₅ = @inbounds ϕ[i, j, start_z + 1]
    ϕ₆ = @inbounds ϕ[i, j, start_z + 2]

    transport = initial_momentum_vertical_transport(i, j, start_z, grid, W, direction)
    F⁻, transport = streaming_momentum_vertical_face_flux(i, j, start_z, grid, scheme, direction, W, vertical_velocity, ϕ,
                                                          (ϕ₁, ϕ₂, ϕ₃, ϕ₄, ϕ₅, ϕ₆), transport)

    for k in start_z:Nz
        ϕ₁, ϕ₂, ϕ₃, ϕ₄, ϕ₅ = ϕ₂, ϕ₃, ϕ₄, ϕ₅, ϕ₆
        ϕ₆ = @inbounds ϕ[i, j, k + 3]
        F⁺, transport = streaming_momentum_vertical_face_flux(i, j, k + 1, grid, scheme, direction, W, vertical_velocity, ϕ,
                                                              (ϕ₁, ϕ₂, ϕ₃, ϕ₄, ϕ₅, ϕ₆), transport)

        if !skip_inactive || !inactive_cell(i, j, k, grid)
            δF = F⁺ - F⁻
            if include_horizontal
                δF = horizontal_momentum_flux_sum(i, j, k, grid, scheme, direction, U, V, ϕ) + δF
            end
            ∇F = momentum_inverse_volume(i, j, k, grid, direction) * δF
            if accumulate
                @inbounds divergence[i, j, k] += ∇F
            else
                @inbounds divergence[i, j, k] = ∇F
            end
        end

        F⁻ = F⁺
    end
end

@kernel function _horizontal_momentum_weno_flux_divergence!(divergence, grid, scheme, direction, U, V, ϕ, ::Val{accumulate}) where accumulate
    i, j, k = @index(Global, NTuple)
    ∇F = momentum_inverse_volume(i, j, k, grid, direction) * horizontal_momentum_flux_sum(i, j, k, grid, scheme, direction, U, V, ϕ)
    if accumulate
        @inbounds divergence[i, j, k] += ∇F
    else
        @inbounds divergence[i, j, k] = ∇F
    end
end

@kernel function _vertical_momentum_weno_flux_divergence!(divergence, grid, scheme, direction, W, vertical_velocity, ϕ, ::Val{accumulate}) where accumulate
    i, j, k = @index(Global, NTuple)
    ∇F = momentum_inverse_volume(i, j, k, grid, direction) * vertical_momentum_flux_difference(i, j, k, grid, scheme, direction, W, vertical_velocity, ϕ)
    if accumulate
        @inbounds divergence[i, j, k] += ∇F
    else
        @inbounds divergence[i, j, k] = ∇F
    end
end

@kernel function _standard_momentum_weno_flux_divergence!(divergence, grid, scheme, direction, velocities, vertical_velocity, ϕ, ::Val{accumulate}) where accumulate
    i, j, k = @index(Global, NTuple)
    δF = horizontal_momentum_flux_sum(i, j, k, grid, scheme, direction, velocities[1], velocities[2], ϕ) +
         vertical_momentum_flux_difference(i, j, k, grid, scheme, direction, velocities[3], vertical_velocity, ϕ)
    ∇F = momentum_inverse_volume(i, j, k, grid, direction) * δF
    if accumulate
        @inbounds divergence[i, j, k] += ∇F
    else
        @inbounds divergence[i, j, k] = ∇F
    end
end

function launch_horizontal_momentum_weno_flux_divergence!(arch, grid, scheme, direction, divergence, U, V, ϕ,
                                                          accumulate::Val, use_async::Bool, exclude_periphery::Bool)
    launch!(arch, grid, :xyz, _horizontal_momentum_weno_flux_divergence!, divergence, grid, scheme, direction, U, V, ϕ, accumulate;
            exclude_periphery)
    return nothing
end

function launch_streaming_momentum_weno_flux_divergence!(arch, grid, scheme::WENO{3}, direction, divergence,
                                                         U, V, W, vertical_velocity, ϕ,
                                                         accumulate::Val, use_async::Bool, exclude_periphery::Bool)
    _, _, oz = momentum_periphery_offsets(grid, direction, exclude_periphery)
    skip_inactive = !exclude_periphery && !isnothing(Utils.get_active_cells_map(grid, Val(:xyz)))
    launch!(arch, grid, :xy, _streaming_momentum_weno5_flux_divergence!,
            divergence, grid, scheme, direction, U, V, W, vertical_velocity, ϕ,
            1 + oz, Val(true), accumulate, Val(skip_inactive); exclude_periphery)
    return nothing
end

"""
$(SIGNATURES)

Compute the vertical WENO momentum flux divergence for momentum component `direction` (`Val(1)` for
``u``, `Val(2)` for ``v``, `Val(3)` for ``w``) into `divergence`. For fifth-order WENO
(`WENO(order=5)`), march each `(i, j)` column vertically in registers; other WENO orders fall back
to the standard 3D vertical kernel. Pass `vertical_velocity` when the adaptive-implicit Courant
velocity differs from the advecting vertical transport `W` (for example in mass-flux formulations),
and set `exclude_periphery=true` to leave peripheral boundary faces untouched.

Examples
========

```jldoctest
julia> using Oceananigans

julia> using Oceananigans.Advection: materialize_advection, streaming_vertical_momentum_weno_flux_divergence!

julia> grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1), halo=(3, 3, 3));

julia> u, w, divergence = XFaceField(grid), ZFaceField(grid), XFaceField(grid);

julia> scheme = materialize_advection(WENO(order=5), grid);

julia> summary(streaming_vertical_momentum_weno_flux_divergence!(divergence, grid, scheme, Val(1), w, u))
"4×4×4 Field{Face, Center, Center} on RectilinearGrid on CPU"
```
"""
function streaming_vertical_momentum_weno_flux_divergence!(divergence, grid, scheme::WENO{3}, direction::MomentumDirection, W, ϕ;
                                                           accumulate::Bool = false,
                                                           vertical_velocity = W,
                                                           exclude_periphery::Bool = false)
    if grid isa ZFG || W isa ZeroField || ϕ isa ZeroField
        accumulate || zero_momentum_divergence!(divergence, grid, exclude_periphery)
        return divergence
    end

    _, _, oz = momentum_periphery_offsets(grid, direction, exclude_periphery)
    skip_inactive = !exclude_periphery && !isnothing(Utils.get_active_cells_map(grid, Val(:xyz)))
    launch!(architecture(grid), grid, :xy, _streaming_momentum_weno5_flux_divergence!,
            divergence, grid, scheme, direction, ZeroField(), ZeroField(), W, vertical_velocity, ϕ,
            1 + oz, Val(false), Val(accumulate), Val(skip_inactive); exclude_periphery)
    return divergence
end

function streaming_vertical_momentum_weno_flux_divergence!(divergence, grid, scheme::WENO, direction::MomentumDirection, W, ϕ;
                                                           accumulate::Bool = false,
                                                           vertical_velocity = W,
                                                           exclude_periphery::Bool = false)
    if grid isa ZFG || W isa ZeroField || ϕ isa ZeroField
        accumulate || zero_momentum_divergence!(divergence, grid, exclude_periphery)
        return divergence
    end

    launch!(architecture(grid), grid, :xyz, _vertical_momentum_weno_flux_divergence!,
            divergence, grid, scheme, direction, W, vertical_velocity, ϕ, Val(accumulate); exclude_periphery)
    return divergence
end

"""
$(SIGNATURES)

Compute the horizontal WENO momentum flux divergence for momentum component `direction` (`Val(1)`
for ``u``, `Val(2)` for ``v``, `Val(3)` for ``w``) into `divergence`. When `use_async` is `true`
for fifth-order WENO on supported CUDA architectures (`sm_80+`), prefetch horizontal tiles into
double-buffered shared memory using asynchronous copies; otherwise use the portable 3D kernel.
Set `exclude_periphery=true` to leave peripheral boundary faces untouched.
"""
function horizontal_momentum_weno_flux_divergence!(divergence, grid, scheme::WENO, direction::MomentumDirection, U, V, ϕ;
                                                   accumulate::Bool = false,
                                                   use_async::Bool = use_async_horizontal_weno(),
                                                   exclude_periphery::Bool = false)
    if ϕ isa ZeroField || (U isa ZeroField && V isa ZeroField)
        accumulate || zero_momentum_divergence!(divergence, grid, exclude_periphery)
        return divergence
    end

    launch_horizontal_momentum_weno_flux_divergence!(architecture(grid), grid, scheme, direction, divergence, U, V, ϕ,
                                                     Val(accumulate), use_async, exclude_periphery)
    return divergence
end

"""
$(SIGNATURES)

Compute the three-dimensional WENO momentum flux divergence ``𝛁⋅(𝐯 ϕ)`` for component `direction`
(`Val(1)` for ``u``, `Val(2)` for ``v``, `Val(3)` for ``w``) into `divergence`. By default
(`vertical_streaming=false`, `async_horizontal=false`), launch the standard 3D kernel. Setting
`vertical_streaming=true` (or `ENV["OCEANANIGANS_WENO5_Z_STREAMING"] = "1"`) enables single-pass
register-sliding vertical streaming for fifth-order WENO; setting `async_horizontal=true` (or
`ENV["OCEANANIGANS_WENO5_CP_ASYNC"] = "1"`) enables double-buffered `cp.async` shared-memory
horizontal tiling on `sm_80+` CUDA GPUs. Pass `vertical_velocity` when the adaptive-implicit
Courant velocity differs from `velocities[3]`, and set `exclude_periphery=true` to leave
peripheral boundary faces untouched.
"""
function momentum_weno_flux_divergence!(divergence, grid, scheme::WENO, direction::MomentumDirection, velocities, ϕ;
                                        accumulate::Bool = false,
                                        vertical_streaming::Bool = use_streaming_vertical_weno(),
                                        async_horizontal::Bool = use_async_horizontal_weno(),
                                        vertical_velocity = velocities[3],
                                        exclude_periphery::Bool = false)
    U, V, W = velocities[1], velocities[2], velocities[3]
    if ϕ isa ZeroField || (U isa ZeroField && V isa ZeroField && W isa ZeroField)
        accumulate || zero_momentum_divergence!(divergence, grid, exclude_periphery)
        return divergence
    end

    arch = architecture(grid)
    if !vertical_streaming && !async_horizontal
        launch!(arch, grid, :xyz, _standard_momentum_weno_flux_divergence!,
                divergence, grid, scheme, direction, velocities, vertical_velocity, ϕ, Val(accumulate); exclude_periphery)
        return divergence
    end

    if grid isa ZFG || W isa ZeroField
        horizontal_momentum_weno_flux_divergence!(divergence, grid, scheme, direction, U, V, ϕ;
                                                  accumulate, use_async=async_horizontal, exclude_periphery)
        return divergence
    end

    if U isa ZeroField && V isa ZeroField
        if vertical_streaming
            streaming_vertical_momentum_weno_flux_divergence!(divergence, grid, scheme, direction, W, ϕ;
                                                              accumulate, vertical_velocity, exclude_periphery)
        else
            launch!(arch, grid, :xyz, _vertical_momentum_weno_flux_divergence!,
                    divergence, grid, scheme, direction, W, vertical_velocity, ϕ, Val(accumulate); exclude_periphery)
        end
        return divergence
    end

    if vertical_streaming && scheme isa WENO{3}
        launch_streaming_momentum_weno_flux_divergence!(arch, grid, scheme, direction, divergence,
                                                        U, V, W, vertical_velocity, ϕ,
                                                        Val(accumulate), async_horizontal, exclude_periphery)
        return divergence
    end

    horizontal_momentum_weno_flux_divergence!(divergence, grid, scheme, direction, U, V, ϕ;
                                              accumulate, use_async=async_horizontal, exclude_periphery)
    launch!(arch, grid, :xyz, _vertical_momentum_weno_flux_divergence!,
            divergence, grid, scheme, direction, W, vertical_velocity, ϕ, Val(true); exclude_periphery)
    return divergence
end
