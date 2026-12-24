using Oceananigans.BoundaryConditions: fill_bottom_and_top_halo!
using Oceananigans.Fields: CenterField
using Oceananigans.Utils: launch!
using KernelAbstractions: @index, @kernel

"""
    BoundsPreservation(minimum_value, maximum_value, maximum_courant_number; limiter = nothing, lines = nothing)

The interval a tracer is restricted to, the Courant number ``ω̂₁`` up to which the bound holds, and the field
`limiter` holding the cell-wise rescaling factor ``θ``. `limiter` is `nothing` until the scheme is materialized
on a grid. `lines` are the [`TracerLines`](@ref) of a tracer that is zero in most places, see [`with_tracer_lines`](@ref).
"""
struct BoundsPreservation{FT, L, Z}
    minimum_value :: FT
    maximum_value :: FT
    maximum_courant_number :: FT
    harmless_distance :: FT # see `harmless_slope`
    limiter :: L
    lines :: Z
end

Utils.keeps_its_numbers(::Type{<:BoundsPreservation}) = true

# (with keywords, so that no call can take one field for another)
BoundsPreservation(minimum_value, maximum_value, maximum_courant_number; limiter=nothing, lines=nothing) =
    BoundsPreservation(minimum_value, maximum_value, maximum_courant_number, harmless_distance(maximum_courant_number), limiter, lines)

# How far c⁻ and c⁺ may be from a cell, as a part of its distance from the nearer bound, so that no candidate reaches the bound: p̃ is
# 2ω̂₁ / (1 - 2ω̂₁) times as far from the cell as they are. 1 % is left for rounding.
harmless_distance(ω̂₁::FT) where FT = convert(FT, 0.99) * min(one(FT), (1 - 2ω̂₁) / 2ω̂₁)

Base.show(io::IO, bounds::BoundsPreservation) = print(io, "(", bounds.minimum_value, ", ", bounds.maximum_value, ")")

# Kernels that ask the lines get them as an argument of their own, so that the others don't depend on them
Adapt.adapt_structure(to, bounds::BoundsPreservation) =
    BoundsPreservation(Adapt.adapt(to, bounds.minimum_value),
                       Adapt.adapt(to, bounds.maximum_value),
                       Adapt.adapt(to, bounds.maximum_courant_number),
                       Adapt.adapt(to, bounds.harmless_distance),
                       Adapt.adapt(to, bounds.limiter),
                       nothing)

Architectures.on_architecture(to, bounds::BoundsPreservation) =
    BoundsPreservation(on_architecture(to, bounds.minimum_value),
                       on_architecture(to, bounds.maximum_value),
                       on_architecture(to, bounds.maximum_courant_number),
                       on_architecture(to, bounds.harmless_distance),
                       on_architecture(to, bounds.limiter),
                       on_architecture(to, bounds.lines))

const _ε₂ = 1e-20

# Note: this can probably be generalized to include UpwindBiased
# The same without a maximum, for the launch of a limiter whose maximum is infinite: a scheme in a model keeps its type
struct BoundsPreservationFromBelow{FT, L, Z}
    minimum_value :: FT
    maximum_courant_number :: FT
    harmless_distance :: FT
    limiter :: L
    lines :: Z
end

Adapt.adapt_structure(to, bounds::BoundsPreservationFromBelow) =
    BoundsPreservationFromBelow(Adapt.adapt(to, bounds.minimum_value), Adapt.adapt(to, bounds.maximum_courant_number), Adapt.adapt(to, bounds.harmless_distance),
                                Adapt.adapt(to, bounds.limiter), nothing)

without_infinite_maximum(scheme) = scheme
function without_infinite_maximum(scheme::WENO{N, FT, WCT, <:Any, <:BoundsPreservation}) where {N, FT, WCT}
    b = scheme.bounds
    isinf(b.maximum_value) && b.maximum_value > 0 || return scheme
    bounds = BoundsPreservationFromBelow(b.minimum_value, b.maximum_courant_number, b.harmless_distance, b.limiter, b.lines)
    return WENO{N, FT, WCT}(bounds, scheme.boundary_extrapolation, scheme.advecting_velocity_scheme, scheme.time_discretization)
end

const BoundsPreservingWENO  = WENO{<:Any, <:Any, <:Any, <:Any, <:Union{BoundsPreservation, BoundsPreservationFromBelow}}
const BoundsPreservingWENO5 = WENO{3, <:Any, <:Any, <:Any, <:BoundsPreservation}

# The factor is one wherever nothing had to be limited
Utils.smooth_storage(scheme::BoundsPreservingWENO) = (scheme.bounds.limiter,)

# The limiter is also computed in the first horizontal halo layer, whose reconstructions reach one cell further
@inline Grids.required_halo_size_x(::WENO{N, <:Any, <:Any, <:Any, <:BoundsPreservation}) where N = N + 1
@inline Grids.required_halo_size_y(::WENO{N, <:Any, <:Any, <:Any, <:BoundsPreservation}) where N = N + 1

#####
##### Cell-wise rescaling factor, from cᵢ = ω̂₁ c⁻ + ω̂₁ c⁺ + (1 - 2ω̂₁) p̃ in each direction
#####

# Both face reconstructions (c⁻ at face i, c⁺ at face i+1) of cell i share the centered (2N - 1)-point
# stencil ψₛ, its differences δ, its smoothness indicators β (reversed for c⁻), and its Z-WENO ratios.
@inline function paired_weno_reconstructions(scheme::WENO{N, FT, WCT}, ψₛ) where {N, FT, WCT}
    δ = ntuple(@inline(m -> @inbounds ψₛ[m + 1] - ψₛ[m]), Val(2N - 2))
    β = beta_loop(scheme, δ)
    τ = global_smoothness_indicator(Val(N), β)
    ϵ★ = zweno_regularization(scheme, τ)
    r = ntuple(@inline(s -> zweno_ratio_term(newton_div(WCT, τ, @inbounds(β[s]) + ϵ★))), Val(N))

    α⁺ = ntuple(@inline(s -> C★(scheme, Val(s - 1)) * @inbounds(r[s])), Val(N))
    ω⁺ = α⁺ .* weight_normalization(scheme, α⁺)
    c⁺ = weno_reconstruction(scheme, @inbounds(ψₛ[N]), δ, ω⁺)

    α⁻ = ntuple(@inline(s -> C★(scheme, Val(s - 1)) * @inbounds(r[N - s + 1])), Val(N))
    ω⁻ = α⁻ .* weight_normalization(scheme, α⁻)
    δᴿ = ntuple(@inline(m -> -@inbounds(δ[2N - 1 - m])), Val(2N - 2))
    c⁻ = weno_reconstruction(scheme, @inbounds(ψₛ[N]), δᴿ, ω⁻)

    return c⁻, c⁺
end

@inline function centered_stencil_has_data(i, j, k, grid::AbstractUnderlyingGrid, ::WENO{N}, dir) where N
    return has_data(i, j, k, grid, dir, (Center(), Center(), Center()), -(N - 1)) &
           has_data(i, j, k, grid, dir, (Center(), Center(), Center()), N - 1)
end
@inline centered_stencil_has_data(i, j, k, grid, scheme, dir) = false

# Between two walls, the lowest node of a stencil can only lie below the first cell, and the highest one above the last
@inline centered_stencil_has_data(i, j, k, grid::AbstractUnderlyingGrid{<:Any, <:Any, <:Any, Bounded}, ::WENO{N, <:Any, <:Any, <:Any, <:BoundsPreservationFromBelow}, ::Val{3}) where N =
    (k - N >= 0) & ((k + N - 1) % Int32 <= size(grid, 3) % Int32)

@inline function centered_stencil_values(i, j, k, grid, ::WENO{N}, dir, c, cᵢ) where N
    return ntuple(@inline(m -> m == N ? cᵢ : getvalue(c, shifted_indices(i, j, k, dir, m - N)..., grid)), Val(2N - 1))
end

# Bitwise `&` rather than short-circuiting `all` so the check stays branch-free on GPU
@inline constant_stencil(::Tuple{}, cᵢ) = true
@inline constant_stencil(ψₛ::Tuple, cᵢ) = (first(ψₛ) == cᵢ) & constant_stencil(Base.tail(ψₛ), cᵢ)

#####
##### Stencils that can't change θ, because they stay close to their cell
#####
##### θ = min(1, |cᵐⁱⁿ - cᵢ| / |m - cᵢ - ε₂|, |cᵐᵃˣ - cᵢ| / |M - cᵢ + ε₂|) is 1 as long as no candidate for m and M is farther from
##### cᵢ than the nearer bound. c⁻ and c⁺ are means of the reconstructions from N stencils, whose weights are positive and have the sum 1,
##### so they are no farther from cᵢ than the farthest of those, and p̃ - cᵢ = -ω̂₁ α (c⁻ - cᵢ + c⁺ - cᵢ). If each neighbor, m cells away,
##### is within m times a slope of cᵢ, the farthest candidate is within `farthest_reconstruction` times that slope times max(1, 2 ω̂₁ α).
##### Then the direction needs no reconstruction, and θ has the same bits.
#####

# How far a reconstruction is from its cell at most, if each neighbor differs from it by its distance in cells: the largest ∑ |cⱼ| |mⱼ|
function farthest_reconstruction(buffer::Int)
    distances = map(0:buffer - 1) do stencil
        c = stencil_coefficients(BigFloat, 50, stencil, collect(1:100), collect(1:100); order=buffer)
        return sum(abs(c[j]) * abs(j - 1 - stencil) for j in 1:buffer)
    end
    return maximum(distances)
end

for buffer in advection_buffers[2:end], FT in fully_supported_float_types
    @eval @inline inverse_farthest_reconstruction(::WENO{$buffer, $FT}) = $(FT(1 / farthest_reconstruction(buffer)))
end

@inline distance_from_bounds(bounds, cᵢ) = min(abs(cᵢ - bounds.minimum_value), abs(bounds.maximum_value - cᵢ))
@inline distance_from_bounds(bounds::BoundsPreservationFromBelow, cᵢ) = abs(cᵢ - bounds.minimum_value)

"""
    harmless_slope(scheme, cᵢ)

How much the value may change from cell to cell around a cell with the value `cᵢ`, so that the reconstructions of the
bounds-preserving `scheme` can't change its rescaling factor.
"""
@inline function harmless_slope(scheme::BoundsPreservingWENO, cᵢ::FT) where FT
    (; harmless_distance) = scheme.bounds
    ε₂ = convert(FT, _ε₂)
    # the smoothness indicators of values beyond √floatmax overflow
    largest = convert(FT, 1e17)
    distance = min(distance_from_bounds(scheme.bounds, cᵢ), largest)
    slope_at_one = harmless_distance * inverse_farthest_reconstruction(scheme)

    # The second term, and the 1 % in `harmless_distance`, are more than all sums, products and approximate divisions are rounded by,
    # and the third is more than ε₂ changes
    slope = max(muladd(distance, slope_at_one, -muladd(100 * eps(FT), abs(cᵢ), 1000 * ε₂)), zero(FT))
    # Below, m - cᵢ - ε₂ and M - cᵢ + ε₂ are rounded to -ε₂ and ε₂ if m - cᵢ and M - cᵢ are small enough
    slope = max(slope, ifelse(abs(cᵢ) <= ε₂ / 100, convert(FT, 0.2) * ε₂ * eps(FT) * slope_at_one, zero(FT)))
    # The factor of a cell at one of its bounds is zero
    return ifelse(distance == 0, largest, slope)
end

# Listing `F132` in the environment variable `AEOLUS_INFRA_DISABLE` when Julia starts turns it off: then only constant stencils are left out
leaves_out_harmless_stencils() = true

@inline possible_slope(scheme, cᵢ) = leaves_out_harmless_stencils() ? harmless_slope(scheme, cᵢ) : nothing

@inline is_harmless(ψₛ, cᵢ, ::Nothing) = constant_stencil(ψₛ, cᵢ)
@inline is_harmless(ψₛ::NTuple{L, Any}, cᵢ, slope::Number) where L =
    reduce(&, ntuple(@inline(m -> 2m == L + 1 || abs(@inbounds(ψₛ[m]) - cᵢ) <= abs(m - (L + 1) ÷ 2) * slope), Val(L)))

# With `loads_first` the values along all directions are loaded before the first one is looked at. That takes one wait for
# memory and not three, but also loads values for nothing where a stencil doesn't fit into the domain
@inline centered_stencils(i, j, k, grid, scheme, c, cᵢ, ::Val{false}) = (nothing, nothing, nothing)
@inline centered_stencils(i, j, k, grid, scheme, c, cᵢ, ψz::Tuple) =        # the vertical values are there already
    (centered_stencil_values(i, j, k, grid, scheme, Val(1), c, cᵢ), centered_stencil_values(i, j, k, grid, scheme, Val(2), c, cᵢ), ψz)
@inline centered_stencils(i, j, k, grid, scheme, c, cᵢ, ::Val{true}) =
    (centered_stencil_values(i, j, k, grid, scheme, Val(1), c, cᵢ),
     centered_stencil_values(i, j, k, grid, scheme, Val(2), c, cᵢ),
     centered_stencil_values(i, j, k, grid, scheme, Val(3), c, cᵢ))

@inline center_value(i, j, k, c, loads_first) = @inbounds c[i, j, k]
@inline center_value(i, j, k, c, ψz::NTuple{5, Any}) = @inbounds ψz[3]

@inline loaded_stencil(ψₛ::Tuple, i, j, k, grid, scheme, dir, c, cᵢ) = ψₛ
@inline loaded_stencil(::Nothing, i, j, k, grid, scheme, dir, c, cᵢ) = centered_stencil_values(i, j, k, grid, scheme, dir, c, cᵢ)

@inline function reconstruction_extrema(i, j, k, grid, scheme, dir, c, cᵢ, m, M, ψₛ, slope)
    if centered_stencil_has_data(i, j, k, grid, scheme, dir)
        ψₛ = loaded_stencil(ψₛ, i, j, k, grid, scheme, dir, c, cᵢ)
        is_harmless(ψₛ, cᵢ, slope) && return m, M
        c⁻, c⁺ = paired_weno_reconstructions(scheme, ψₛ)
    else
        c⁻ = biased_interpolate(i, j, k, grid, scheme, RightBias, dir, (Center(), Center(), Center()), c)
        c⁺ = biased_interpolate(shifted_indices(i, j, k, dir, 1)..., grid, scheme, LeftBias, dir, (Center(), Center(), Center()), c)
    end

    ω̂₁ = scheme.bounds.maximum_courant_number
    α = one(cᵢ) / (one(cᵢ) - 2ω̂₁) # not before a direction needs it: most don't
    p̃ = (cᵢ - ω̂₁ * (c⁻ + c⁺)) * α
    return min(m, p̃, c⁻, c⁺), max(M, p̃, c⁻, c⁺)
end

# Support for Flat directions
@inline reconstruction_extrema(i, j, k, ::XFG, scheme, ::Val{1}, c, cᵢ, m, M, args...) = (m, M)
@inline reconstruction_extrema(i, j, k, ::YFG, scheme, ::Val{2}, c, cᵢ, m, M, args...) = (m, M)
@inline reconstruction_extrema(i, j, k, ::ZFG, scheme, ::Val{3}, c, cᵢ, m, M, args...) = (m, M)

@inline bounds_preserving_limiter(i, j, k, grid, scheme::BoundsPreservingWENO, c, loads_first = Val(false)) =
    bounds_preserving_limiter(i, j, k, grid, scheme, c, loads_first, possible_slope(scheme, center_value(i, j, k, c, loads_first)))

# With the `slope` up to which a stencil is harmless, or `nothing`
@inline function bounds_preserving_limiter(i, j, k, grid, scheme::BoundsPreservingWENO, c, loads_first, slope)
    FT = eltype(c)
    ε₂ = convert(FT, _ε₂)

    cᵢ = center_value(i, j, k, c, loads_first)

    ψx, ψy, ψz = centered_stencils(i, j, k, grid, scheme, c, cᵢ, loads_first)
    m, M = cᵢ, cᵢ
    m, M = reconstruction_extrema(i, j, k, grid, scheme, Val(1), c, cᵢ, m, M, ψx, slope)
    m, M = reconstruction_extrema(i, j, k, grid, scheme, Val(2), c, cᵢ, m, M, ψy, slope)
    m, M = reconstruction_extrema(i, j, k, grid, scheme, Val(3), c, cᵢ, m, M, ψz, slope)

    return rescaling_factor(scheme.bounds, cᵢ, m, M, ε₂)
end

@inline function rescaling_factor(bounds, cᵢ, m, M, ε₂)
    θᵐᵃˣ = abs((bounds.maximum_value - cᵢ) / (M - cᵢ + ε₂))
    θᵐⁱⁿ = abs((bounds.minimum_value - cᵢ) / (m - cᵢ - ε₂))
    return min(θᵐᵃˣ, θᵐⁱⁿ, one(cᵢ))
end

# (with an infinite maximum θᵐᵃˣ is infinite, too, as long as M - cᵢ is finite)
@inline rescaling_factor(bounds::BoundsPreservationFromBelow, cᵢ, m, M, ε₂) = min(abs((bounds.minimum_value - cᵢ) / (m - cᵢ - ε₂)), one(cᵢ))

@kernel function _compute_bounds_preserving_limiter!(θ, grid, scheme, c)
    i, j, k = @index(Global, NTuple)
    @inbounds θ[i, j, k] = bounds_preserving_limiter(i, j, k, grid, scheme, c)
end

update_bounds_preserving_limiter!(scheme, grid, c) = nothing

update_bounds_preserving_limiter!(scheme::FluxFormAdvection, grid, c) = update_bounds_preserving_limiter!(scheme.z, grid, c)

"""
$(TYPEDSIGNATURES)

Fill the rescaling factor ``θ`` carried by a bounds-preserving `scheme` from the tracer `c`.
``θ`` is computed in the first horizontal halo layer too, from the halos of `c`, so that
only its bottom and top halos are filled afterwards and no halo is communicated.
"""
function update_bounds_preserving_limiter!(scheme::BoundsPreservingWENO, grid, c)
    isnothing(c) && return nothing # the `momentum` entry has no tracer to limit
    θ = scheme.bounds.limiter
    if isnothing(tracer_lines(scheme))
        parameters = horizontally_extended_interior_kernel_parameters(grid)
        launch!(architecture(grid), grid, parameters, _compute_bounds_preserving_limiter!, θ, grid, scheme, c)
    else # the fluxes rely on the lines as they rely on the limiter
        compute_bounds_preserving_limiters!((scheme,), grid, (c,))
    end
    fill_bottom_and_top_halo!(θ.data, θ.boundary_conditions, θ.indices, (Center(), Center(), Center()), grid)
    return nothing
end

@inline rescaled_reconstruction(ĉ, cᵢ, θᵢ) = θᵢ * (ĉ - cᵢ) + cᵢ

@inline function rescaled_reconstruction(ĉ, i, j, k, grid, θ, c)
    cᵢ = @inbounds c[i, j, k]
    θᵢ = @inbounds θ[i, j, k]
    return rescaled_reconstruction(ĉ, cᵢ, θᵢ)
end

#####
##### Flux divergence
#####

@inline div_Uc(i, j, k, grid, advection::BoundsPreservingWENO, U, ::ZeroField) = zero(grid)
@inline div_Uc(i, j, k, grid, advection::BoundsPreservingWENO, ::ZeroU, c) = zero(grid)
@inline div_Uc(i, j, k, grid, advection::BoundsPreservingWENO, ::ZeroU, ::ZeroField) = zero(grid)

@inline function div_Uc(i, j, k, grid, advection::BoundsPreservingWENO, U, c)
    div_x = bounded_tracer_flux_divergence_x(i, j, k, grid, advection, 1, U.u, c)
    div_y = bounded_tracer_flux_divergence_y(i, j, k, grid, advection, 1, U.v, c)
    div_z = bounded_tracer_flux_divergence_z(i, j, k, grid, advection, 1, U.w, c)

    return V⁻¹ᶜᶜᶜ(i, j, k, grid) * (div_x + div_y + div_z)
end

@inline upwind_reconstructed_tracer_x(i, j, k, grid, scheme::UpwindScheme, ũ, c) = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme, bias(ũ), c)
@inline upwind_reconstructed_tracer_y(i, j, k, grid, scheme::UpwindScheme, ṽ, c) = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme, bias(ṽ), c)
@inline upwind_reconstructed_tracer_z(i, j, k, grid, scheme::UpwindScheme, w̃, c) = biased_interpolate_zᶜᶜᶠ(i, j, k, grid, scheme, bias(w̃), c)

# The velocity decides which of the two cells at a face is upwind. The limiters of both are loaded before it is known: an address that
# depends on the velocity would have to wait for it, and only then for the limiter.
@inline function rescaled_upwind_reconstruction(ĉ, velocity, θ⁻, θ⁺, c⁻, c⁺)
    cᵢ, θᵢ = ifelse(velocity > 0, c⁻, c⁺), ifelse(velocity > 0, θ⁻, θ⁺)
    return rescaled_reconstruction(ĉ, cᵢ, θᵢ)
end

@inline function upwind_reconstructed_tracer_x(i, j, k, grid, scheme::BoundsPreservingWENO, ũ, c)
    cᴿ = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme, bias(ũ), c)
    θ = scheme.bounds.limiter
    return @inbounds rescaled_upwind_reconstruction(cᴿ, ũ, θ[i-1, j, k], θ[i, j, k], c[i-1, j, k], c[i, j, k])
end

@inline function upwind_reconstructed_tracer_y(i, j, k, grid, scheme::BoundsPreservingWENO, ṽ, c)
    cᴿ = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme, bias(ṽ), c)
    θ = scheme.bounds.limiter
    return @inbounds rescaled_upwind_reconstruction(cᴿ, ṽ, θ[i, j-1, k], θ[i, j, k], c[i, j-1, k], c[i, j, k])
end

@inline function upwind_reconstructed_tracer_z(i, j, k, grid, scheme::BoundsPreservingWENO, w̃, c)
    cᴿ = biased_interpolate_zᶜᶜᶠ(i, j, k, grid, scheme, bias(w̃), c)
    θ = scheme.bounds.limiter
    return @inbounds rescaled_upwind_reconstruction(cᴿ, w̃, θ[i, j, k-1], θ[i, j, k], c[i, j, k-1], c[i, j, k])
end

@inline function bounded_advective_tracer_flux_x(i, j, k, grid, advection::BoundsPreservingWENO, ρ, u, c)
    ũ = @inbounds u[i, j, k]
    cᴿ = upwind_reconstructed_tracer_x(i, j, k, grid, advection, ũ, c)
    return ℑxᶠᵃᵃ(i, j, k, grid, ρ) * Axᶠᶜᶜ(i, j, k, grid) * (ũ * cᴿ)
end

@inline function bounded_advective_tracer_flux_y(i, j, k, grid, advection::BoundsPreservingWENO, ρ, v, c)
    ṽ = @inbounds v[i, j, k]
    cᴿ = upwind_reconstructed_tracer_y(i, j, k, grid, advection, ṽ, c)
    return ℑyᵃᶠᵃ(i, j, k, grid, ρ) * Ayᶜᶠᶜ(i, j, k, grid) * (ṽ * cᴿ)
end

@inline mask_vertical_tracer_flux(i, j, k, grid, flux) = flux

@inline function bounded_advective_tracer_flux_z(i, j, k, grid, advection::BoundsPreservingWENO, ρ, w, c)
    td = advection.time_discretization
    w̃ = @inbounds explicit_velocity_scaleᶜᶜᶠ(i, j, k, grid, advection, td, w) * w[i, j, k]
    cᴿ = upwind_reconstructed_tracer_z(i, j, k, grid, advection, w̃, c)
    return mask_vertical_tracer_flux(i, j, k, grid, ℑzᵃᵃᶠ(i, j, k, grid, ρ) * Azᶜᶜᶠ(i, j, k, grid) * (w̃ * cᴿ))
end

# Support for Flat directions
@inline bounded_tracer_flux_divergence_x(i, j, k, ::AbstractGrid{FT, Flat, TY, TZ}, advection::BoundsPreservingWENO, args...) where {FT, TY, TZ} = zero(FT)
@inline bounded_tracer_flux_divergence_y(i, j, k, ::AbstractGrid{FT, TX, Flat, TZ}, advection::BoundsPreservingWENO, args...) where {FT, TX, TZ} = zero(FT)
@inline bounded_tracer_flux_divergence_z(i, j, k, ::AbstractGrid{FT, TX, TY, Flat}, advection::BoundsPreservingWENO, args...) where {FT, TX, TY} = zero(FT)

@inline function bounded_tracer_flux_divergence_x(i, j, k, grid, advection::BoundsPreservingWENO, ρ, u, c)
    return bounded_advective_tracer_flux_x(i+1, j, k, grid, advection, ρ, u, c) -
           bounded_advective_tracer_flux_x(i,   j, k, grid, advection, ρ, u, c)
end

@inline function bounded_tracer_flux_divergence_y(i, j, k, grid, advection::BoundsPreservingWENO, ρ, v, c)
    return bounded_advective_tracer_flux_y(i, j+1, k, grid, advection, ρ, v, c) -
           bounded_advective_tracer_flux_y(i, j,   k, grid, advection, ρ, v, c)
end

@inline function bounded_tracer_flux_divergence_z(i, j, k, grid, advection::BoundsPreservingWENO, ρ, w, c)
    return bounded_advective_tracer_flux_z(i, j, k+1, grid, advection, ρ, w, c) -
           bounded_advective_tracer_flux_z(i, j, k,   grid, advection, ρ, w, c)
end

#####
##### Paired multi-scalar flux divergence (shared velocity, density, metrics, and AIVA split)
#####

@inline paired_flux_divergence_x(i, j, k, grid::XFG, scheme_1, scheme_2, ρ, u, c₁, c₂) = (zero(grid), zero(grid))
@inline paired_flux_divergence_y(i, j, k, grid::YFG, scheme_1, scheme_2, ρ, v, c₁, c₂) = (zero(grid), zero(grid))
@inline paired_flux_divergence_z(i, j, k, grid::ZFG, scheme_1, scheme_2, ρ, w, c₁, c₂) = (zero(grid), zero(grid))

@inline function paired_flux_divergence_x(i, j, k, grid, scheme_1, scheme_2, ρ, u, c₁, c₂)
    u⁺ = @inbounds u[i+1, j, k]
    u⁻ = @inbounds u[i,   j, k]
    M⁺ = ℑxᶠᵃᵃ(i+1, j, k, grid, ρ) * Axᶠᶜᶜ(i+1, j, k, grid) * u⁺
    M⁻ = ℑxᶠᵃᵃ(i,   j, k, grid, ρ) * Axᶠᶜᶜ(i,   j, k, grid) * u⁻
    d₁ = M⁺ * upwind_reconstructed_tracer_x(i+1, j, k, grid, scheme_1, u⁺, c₁) - M⁻ * upwind_reconstructed_tracer_x(i, j, k, grid, scheme_1, u⁻, c₁)
    d₂ = M⁺ * upwind_reconstructed_tracer_x(i+1, j, k, grid, scheme_2, u⁺, c₂) - M⁻ * upwind_reconstructed_tracer_x(i, j, k, grid, scheme_2, u⁻, c₂)
    return d₁, d₂
end

@inline function paired_flux_divergence_y(i, j, k, grid, scheme_1, scheme_2, ρ, v, c₁, c₂)
    v⁺ = @inbounds v[i, j+1, k]
    v⁻ = @inbounds v[i, j,   k]
    M⁺ = ℑyᵃᶠᵃ(i, j+1, k, grid, ρ) * Ayᶜᶠᶜ(i, j+1, k, grid) * v⁺
    M⁻ = ℑyᵃᶠᵃ(i, j,   k, grid, ρ) * Ayᶜᶠᶜ(i, j,   k, grid) * v⁻
    d₁ = M⁺ * upwind_reconstructed_tracer_y(i, j+1, k, grid, scheme_1, v⁺, c₁) - M⁻ * upwind_reconstructed_tracer_y(i, j, k, grid, scheme_1, v⁻, c₁)
    d₂ = M⁺ * upwind_reconstructed_tracer_y(i, j+1, k, grid, scheme_2, v⁺, c₂) - M⁻ * upwind_reconstructed_tracer_y(i, j, k, grid, scheme_2, v⁻, c₂)
    return d₁, d₂
end

@inline function paired_flux_divergence_z(i, j, k, grid, scheme_1, scheme_2, ρ, w, c₁, c₂)
    td = TimeSteppers.time_discretization(scheme_1)
    w⁺ = @inbounds explicit_velocity_scaleᶜᶜᶠ(i, j, k+1, grid, scheme_1, td, w) * w[i, j, k+1]
    w⁻ = @inbounds explicit_velocity_scaleᶜᶜᶠ(i, j, k,   grid, scheme_1, td, w) * w[i, j, k]
    M⁺ = ℑzᵃᵃᶠ(i, j, k+1, grid, ρ) * Azᶜᶜᶠ(i, j, k+1, grid) * w⁺
    M⁻ = ℑzᵃᵃᶠ(i, j, k,   grid, ρ) * Azᶜᶜᶠ(i, j, k,   grid) * w⁻
    F₁⁺ = mask_vertical_tracer_flux(i, j, k+1, grid, M⁺ * upwind_reconstructed_tracer_z(i, j, k+1, grid, scheme_1, w⁺, c₁))
    F₁⁻ = mask_vertical_tracer_flux(i, j, k,   grid, M⁻ * upwind_reconstructed_tracer_z(i, j, k,   grid, scheme_1, w⁻, c₁))
    F₂⁺ = mask_vertical_tracer_flux(i, j, k+1, grid, M⁺ * upwind_reconstructed_tracer_z(i, j, k+1, grid, scheme_2, w⁺, c₂))
    F₂⁻ = mask_vertical_tracer_flux(i, j, k,   grid, M⁻ * upwind_reconstructed_tracer_z(i, j, k,   grid, scheme_2, w⁻, c₂))
    return F₁⁺ - F₁⁻, F₂⁺ - F₂⁻
end

# Direction-split so each direction's velocity and metric registers die before the next direction begins.
# Both schemes must share the same vertical time discretization.
@inline function paired_tracer_flux_divergence(i, j, k, grid, scheme_1, scheme_2, ρ, U, c₁, c₂)
    dx₁, dx₂ = paired_flux_divergence_x(i, j, k, grid, scheme_1, scheme_2, ρ, U.u, c₁, c₂)
    dy₁, dy₂ = paired_flux_divergence_y(i, j, k, grid, scheme_1, scheme_2, ρ, U.v, c₁, c₂)
    dxy₁ = dx₁ + dy₁
    dxy₂ = dx₂ + dy₂
    dz₁, dz₂ = paired_flux_divergence_z(i, j, k, grid, scheme_1, scheme_2, ρ, U.w, c₁, c₂)
    V⁻¹ = V⁻¹ᶜᶜᶜ(i, j, k, grid)
    return V⁻¹ * (dxy₁ + dz₁), V⁻¹ * (dxy₂ + dz₂)
end

advection_workgroup(arch) = _advection_workgroup(Architectures.child_architecture(arch))
_advection_workgroup(arch) = nothing
