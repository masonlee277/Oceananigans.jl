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
