using Oceananigans.BoundaryConditions: fill_bottom_and_top_halo!
using Oceananigans.Fields: CenterField
using Oceananigans.Utils: launch!
using KernelAbstractions: @index, @kernel

"""
    BoundsPreservation(minimum_value, maximum_value, maximum_courant_number, limiter)

The interval a tracer is restricted to, the Courant number ``ω̂₁`` up to which the bound holds, and the field
`limiter` holding the cell-wise rescaling factor ``θ``. `limiter` is `nothing` until the scheme is materialized
on a grid.
"""
struct BoundsPreservation{FT, L}
    minimum_value :: FT
    maximum_value :: FT
    maximum_courant_number :: FT
    limiter :: L
end

Base.show(io::IO, bounds::BoundsPreservation) = print(io, "(", bounds.minimum_value, ", ", bounds.maximum_value, ")")

Adapt.adapt_structure(to, bounds::BoundsPreservation) =
    BoundsPreservation(Adapt.adapt(to, bounds.minimum_value),
                       Adapt.adapt(to, bounds.maximum_value),
                       Adapt.adapt(to, bounds.maximum_courant_number),
                       Adapt.adapt(to, bounds.limiter))

Architectures.on_architecture(to, bounds::BoundsPreservation) =
    BoundsPreservation(on_architecture(to, bounds.minimum_value),
                       on_architecture(to, bounds.maximum_value),
                       on_architecture(to, bounds.maximum_courant_number),
                       on_architecture(to, bounds.limiter))

const _ε₂ = 1e-20

# Note: this can probably be generalized to include UpwindBiased
const BoundsPreservingWENO  = WENO{<:Any, <:Any, <:Any, <:Any, <:BoundsPreservation}
const BoundsPreservingWENO5 = WENO{3, <:Any, <:Any, <:Any, <:BoundsPreservation}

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

@inline function paired_weno_reconstructions(scheme::WENO{3, FT, BatchedReciprocalDivision}, ψₛ) where {FT <: Union{Float32, Float64}}
    δ = ntuple(@inline(m -> @inbounds ψₛ[m + 1] - ψₛ[m]), Val(4))
    β = beta_loop(scheme, δ)
    τ = global_smoothness_indicator(Val(3), β)
    r₁, r₂, r₃ = zweno_batched_ratios(scheme, β, τ)

    α⁺ = (C★(scheme, Val(0)) * r₁, C★(scheme, Val(1)) * r₂, C★(scheme, Val(2)) * r₃)
    α⁻ = (C★(scheme, Val(0)) * r₃, C★(scheme, Val(1)) * r₂, C★(scheme, Val(2)) * r₁)
    m⁺, e⁺ = split_mantissa_inverse_exponent(sum(α⁺))
    m⁻, e⁻ = split_mantissa_inverse_exponent(sum(α⁻))
    inverse_product = newton_div(BatchedReciprocalDivision, one(FT), m⁺ * m⁻)
    ω⁺ = α⁺ .* ((m⁻ * inverse_product) * e⁺)
    ω⁻ = α⁻ .* ((m⁺ * inverse_product) * e⁻)

    c⁺ = weno_reconstruction(scheme, @inbounds(ψₛ[3]), δ, ω⁺)
    δᴿ = ntuple(@inline(m -> -@inbounds(δ[5 - m])), Val(4))
    c⁻ = weno_reconstruction(scheme, @inbounds(ψₛ[3]), δᴿ, ω⁻)
    return c⁻, c⁺
end

@inline function centered_stencil_has_data(i, j, k, grid::AbstractUnderlyingGrid, ::WENO{N}, dir) where N
    return has_data(i, j, k, grid, dir, (Center(), Center(), Center()), -(N - 1)) &
           has_data(i, j, k, grid, dir, (Center(), Center(), Center()), N - 1)
end
@inline centered_stencil_has_data(i, j, k, grid, scheme, dir) = false

@inline function centered_stencil_values(i, j, k, grid, ::WENO{N}, dir, c, cᵢ) where N
    return ntuple(@inline(m -> m == N ? cᵢ : getvalue(c, shifted_indices(i, j, k, dir, m - N)..., grid)), Val(2N - 1))
end

# Bitwise `&` rather than short-circuiting `all` so the check stays branch-free on GPU
@inline constant_stencil(::Tuple{}, cᵢ) = true
@inline constant_stencil(ψₛ::Tuple, cᵢ) = (first(ψₛ) == cᵢ) & constant_stencil(Base.tail(ψₛ), cᵢ)

@inline function reconstruction_extrema(i, j, k, grid, scheme, dir, c, cᵢ, m, M, ω̂₁, α)
    if centered_stencil_has_data(i, j, k, grid, scheme, dir)
        ψₛ = centered_stencil_values(i, j, k, grid, scheme, dir, c, cᵢ)
        constant_stencil(ψₛ, cᵢ) && return m, M
        c⁻, c⁺ = paired_weno_reconstructions(scheme, ψₛ)
    else
        c⁻ = biased_interpolate(i, j, k, grid, scheme, RightBias, dir, (Center(), Center(), Center()), c)
        c⁺ = biased_interpolate(shifted_indices(i, j, k, dir, 1)..., grid, scheme, LeftBias, dir, (Center(), Center(), Center()), c)
    end

    p̃ = (cᵢ - ω̂₁ * (c⁻ + c⁺)) * α
    return min(m, p̃, c⁻, c⁺), max(M, p̃, c⁻, c⁺)
end

# Support for Flat directions
@inline reconstruction_extrema(i, j, k, ::XFG, scheme, ::Val{1}, c, cᵢ, m, M, ω̂₁, α) = (m, M)
@inline reconstruction_extrema(i, j, k, ::YFG, scheme, ::Val{2}, c, cᵢ, m, M, ω̂₁, α) = (m, M)
@inline reconstruction_extrema(i, j, k, ::ZFG, scheme, ::Val{3}, c, cᵢ, m, M, ω̂₁, α) = (m, M)

@inline function bounds_preserving_limiter(i, j, k, grid, scheme::BoundsPreservingWENO, c)
    FT = eltype(c)
    ε₂ = convert(FT, _ε₂)

    cᵐⁱⁿ = scheme.bounds.minimum_value
    cᵐᵃˣ = scheme.bounds.maximum_value
    ω̂₁ = scheme.bounds.maximum_courant_number
    α = one(FT) / (one(FT) - 2ω̂₁)

    cᵢ = @inbounds c[i, j, k]

    m, M = cᵢ, cᵢ
    m, M = reconstruction_extrema(i, j, k, grid, scheme, Val(1), c, cᵢ, m, M, ω̂₁, α)
    m, M = reconstruction_extrema(i, j, k, grid, scheme, Val(2), c, cᵢ, m, M, ω̂₁, α)
    m, M = reconstruction_extrema(i, j, k, grid, scheme, Val(3), c, cᵢ, m, M, ω̂₁, α)

    θᵐᵃˣ = abs((cᵐᵃˣ - cᵢ) / (M - cᵢ + ε₂))
    θᵐⁱⁿ = abs((cᵐⁱⁿ - cᵢ) / (m - cᵢ - ε₂))

    return min(θᵐᵃˣ, θᵐⁱⁿ, one(FT))
end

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
    parameters = horizontally_extended_interior_kernel_parameters(grid)
    launch!(architecture(grid), grid, parameters, _compute_bounds_preserving_limiter!, θ, grid, scheme, c)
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

@inline function upwind_reconstructed_tracer_x(i, j, k, grid, scheme::BoundsPreservingWENO, ũ, c)
    cᴿ = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme, bias(ũ), c)
    return rescaled_reconstruction(cᴿ, ifelse(ũ > 0, i - 1, i), j, k, grid, scheme.bounds.limiter, c)
end

@inline function upwind_reconstructed_tracer_y(i, j, k, grid, scheme::BoundsPreservingWENO, ṽ, c)
    cᴿ = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme, bias(ṽ), c)
    return rescaled_reconstruction(cᴿ, i, ifelse(ṽ > 0, j - 1, j), k, grid, scheme.bounds.limiter, c)
end

@inline function upwind_reconstructed_tracer_z(i, j, k, grid, scheme::BoundsPreservingWENO, w̃, c)
    cᴿ = biased_interpolate_zᶜᶜᶠ(i, j, k, grid, scheme, bias(w̃), c)
    return rescaled_reconstruction(cᴿ, i, j, ifelse(w̃ > 0, k - 1, k), grid, scheme.bounds.limiter, c)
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

#####
##### Opt-in FaceBatchRCP6 (K = 2 paired Float32 WENO5 v2f32 Montgomery batch reciprocal)
#####

const Vec2Float32 = NTuple{2, VecElement{Float32}}

@inline v2f32(a::Float32, b::Float32) = (VecElement(a), VecElement(b))

@inline v2f32_mul(a::Vec2Float32, b::Vec2Float32) = Base.llvmcall("%r = fmul <2 x float> %0, %1\nret <2 x float> %r", Vec2Float32, Tuple{Vec2Float32, Vec2Float32}, a, b)

@inline function split_mantissa_inverse_exponent_v2f32(x::Vec2Float32)
    mantissa = Base.llvmcall(
        """
        %xb = bitcast <2 x float> %0 to <2 x i32>
        %eb = and <2 x i32> %xb, <i32 2139095040, i32 2139095040>
        %e254 = icmp eq <2 x i32> %eb, <i32 2130706432, i32 2130706432>
        %mexp = select <2 x i1> %e254, <2 x i32> <i32 1073741824, i32 1073741824>, <2 x i32> <i32 1065353216, i32 1065353216>
        %mb = and <2 x i32> %xb, <i32 8388607, i32 8388607>
        %mo = or <2 x i32> %mb, %mexp
        %mf = bitcast <2 x i32> %mo to <2 x float>
        ret <2 x float> %mf
        """, Vec2Float32, Tuple{Vec2Float32}, x)
    inverse_exponent = Base.llvmcall(
        """
        %xb = bitcast <2 x float> %0 to <2 x i32>
        %sb = and <2 x i32> %xb, <i32 -2147483648, i32 -2147483648>
        %eb = and <2 x i32> %xb, <i32 2139095040, i32 2139095040>
        %e254 = icmp eq <2 x i32> %eb, <i32 2130706432, i32 2130706432>
        %raw = sub <2 x i32> <i32 2130706432, i32 2130706432>, %eb
        %iexp = select <2 x i1> %e254, <2 x i32> <i32 8388608, i32 8388608>, <2 x i32> %raw
        %sie = or <2 x i32> %sb, %iexp
        %ief = bitcast <2 x i32> %sie to <2 x float>
        ret <2 x float> %ief
        """, Vec2Float32, Tuple{Vec2Float32}, x)
    return mantissa, inverse_exponent
end

@inline function batch_rcp6_v2f32(::Type{WCT}, x₁::Vec2Float32, x₂::Vec2Float32, x₃::Vec2Float32) where WCT
    m₁, e₁ = split_mantissa_inverse_exponent_v2f32(x₁)
    m₂, e₂ = split_mantissa_inverse_exponent_v2f32(x₂)
    m₃, e₃ = split_mantissa_inverse_exponent_v2f32(x₃)
    m₁₂ = v2f32_mul(m₁, m₂)
    m₁₂₃ = v2f32_mul(m₁₂, m₃)
    a = @inbounds m₁₂₃[1].value
    b = @inbounds m₁₂₃[2].value
    inverse_product = newton_div(WCT, one(Float32), a * b)
    inverse_triple = v2f32(b * inverse_product, a * inverse_product)
    r₃ = v2f32_mul(v2f32_mul(m₁₂, inverse_triple), e₃)
    inverse_pair = v2f32_mul(inverse_triple, m₃)
    r₂ = v2f32_mul(v2f32_mul(m₁, inverse_pair), e₂)
    r₁ = v2f32_mul(v2f32_mul(inverse_pair, m₂), e₁)
    return r₁, r₂, r₃
end

@inline function batch_rcp2_v2f32(::Type{WCT}, s::Vec2Float32) where WCT
    m, e = split_mantissa_inverse_exponent_v2f32(s)
    a = @inbounds m[1].value
    b = @inbounds m[2].value
    inverse_product = newton_div(WCT, one(Float32), a * b)
    return v2f32_mul(v2f32(b * inverse_product, a * inverse_product), e)
end

@inline function weno5_reconstruct_stencil_pair_rcp6(ψ₁, ψ₂, grid, scheme₁::WENO{3, Float32, WCT}, scheme₂::WENO{3, Float32}, bias) where WCT
    ψᵤ₁ = ifelse(bias == LeftBias, ψ₁, reverse(ψ₁))
    ψᵤ₂ = ifelse(bias == LeftBias, ψ₂, reverse(ψ₂))
    δ₁ = weno_differences(scheme₁, ψᵤ₁)
    δ₂ = weno_differences(scheme₂, ψᵤ₂)
    β₁ = beta_loop(scheme₁, δ₁)
    β₂ = beta_loop(scheme₂, δ₂)
    τ₁ = global_smoothness_indicator(Val(3), β₁)
    τ₂ = global_smoothness_indicator(Val(3), β₂)
    ϵ₁ = zweno_regularization(scheme₁, τ₁)
    ϵ₂ = zweno_regularization(scheme₂, τ₂)

    i₁, i₂, i₃ = batch_rcp6_v2f32(WCT,
                                  v2f32(@inbounds(β₁[1]) + ϵ₁, @inbounds(β₂[1]) + ϵ₂),
                                  v2f32(@inbounds(β₁[2]) + ϵ₁, @inbounds(β₂[2]) + ϵ₂),
                                  v2f32(@inbounds(β₁[3]) + ϵ₁, @inbounds(β₂[3]) + ϵ₂))

    α₁ = (C★(scheme₁, Val(0)) * zweno_ratio_term(τ₁ * @inbounds(i₁[1].value)),
          C★(scheme₁, Val(1)) * zweno_ratio_term(τ₁ * @inbounds(i₂[1].value)),
          C★(scheme₁, Val(2)) * zweno_ratio_term(τ₁ * @inbounds(i₃[1].value)))
    α₂ = (C★(scheme₂, Val(0)) * zweno_ratio_term(τ₂ * @inbounds(i₁[2].value)),
          C★(scheme₂, Val(1)) * zweno_ratio_term(τ₂ * @inbounds(i₂[2].value)),
          C★(scheme₂, Val(2)) * zweno_ratio_term(τ₂ * @inbounds(i₃[2].value)))

    inverse_sums = batch_rcp2_v2f32(WCT, v2f32(sum(α₁), sum(α₂)))
    ω₁ = α₁ .* @inbounds(inverse_sums[1].value)
    ω₂ = α₂ .* @inbounds(inverse_sums[2].value)
    return weno_reconstruction(scheme₁, weno_anchor(scheme₁, ψᵤ₁), δ₁, ω₁),
           weno_reconstruction(scheme₂, weno_anchor(scheme₂, ψᵤ₂), δ₂, ω₂)
end

@inline rescale_face_tracer(::WENO{3}, cᴿ, i, j, k, grid, dir, ṽ, c) = cᴿ

@inline function rescale_face_tracer(scheme::BoundsPreservingWENO5, cᴿ, i, j, k, grid, dir, ṽ, c)
    i⁻, j⁻, k⁻ = shifted_indices(i, j, k, dir, -1)
    iu = ifelse(ṽ > 0, i⁻, i)
    ju = ifelse(ṽ > 0, j⁻, j)
    ku = ifelse(ṽ > 0, k⁻, k)
    return rescaled_reconstruction(cᴿ, iu, ju, ku, grid, scheme.bounds.limiter, c)
end

@inline function paired_upwind_reconstructed_tracer_rcp6(i, j, k, grid, scheme₁::WENO{3, Float32}, scheme₂::WENO{3, Float32}, dir, ṽ, c₁, c₂)
    ℓ = (Center(), Center(), Center())
    ψ₁ = stencil_values(i, j, k, grid, scheme₁, dir, ℓ, c₁)
    ψ₂ = stencil_values(i, j, k, grid, scheme₂, dir, ℓ, c₂)
    c₁ᴿ, c₂ᴿ = weno5_reconstruct_stencil_pair_rcp6(ψ₁, ψ₂, grid, scheme₁, scheme₂, bias(ṽ))
    return rescale_face_tracer(scheme₁, c₁ᴿ, i, j, k, grid, dir, ṽ, c₁),
           rescale_face_tracer(scheme₂, c₂ᴿ, i, j, k, grid, dir, ṽ, c₂)
end

@inline paired_flux_divergence_x_rcp6(i, j, k, grid::XFG, scheme₁, scheme₂, ρ, u, c₁, c₂) = (zero(grid), zero(grid))
@inline paired_flux_divergence_y_rcp6(i, j, k, grid::YFG, scheme₁, scheme₂, ρ, v, c₁, c₂) = (zero(grid), zero(grid))
@inline paired_flux_divergence_z_rcp6(i, j, k, grid::ZFG, scheme₁, scheme₂, ρ, w, offset, c₁, c₂) = (zero(grid), zero(grid))

@inline function paired_flux_divergence_x_rcp6(i, j, k, grid, scheme₁, scheme₂, ρ, u, c₁, c₂)
    u⁺ = @inbounds u[i + 1, j, k]
    u⁻ = @inbounds u[i,     j, k]
    M⁺ = ℑxᶠᵃᵃ(i + 1, j, k, grid, ρ) * Axᶠᶜᶜ(i + 1, j, k, grid) * u⁺
    M⁻ = ℑxᶠᵃᵃ(i,     j, k, grid, ρ) * Axᶠᶜᶜ(i,     j, k, grid) * u⁻
    c₁⁺, c₂⁺ = paired_upwind_reconstructed_tracer_rcp6(i + 1, j, k, grid, scheme₁, scheme₂, Val(1), u⁺, c₁, c₂)
    c₁⁻, c₂⁻ = paired_upwind_reconstructed_tracer_rcp6(i,     j, k, grid, scheme₁, scheme₂, Val(1), u⁻, c₁, c₂)
    return M⁺ * c₁⁺ - M⁻ * c₁⁻, M⁺ * c₂⁺ - M⁻ * c₂⁻
end

@inline function paired_flux_divergence_y_rcp6(i, j, k, grid, scheme₁, scheme₂, ρ, v, c₁, c₂)
    v⁺ = @inbounds v[i, j + 1, k]
    v⁻ = @inbounds v[i, j,     k]
    M⁺ = ℑyᵃᶠᵃ(i, j + 1, k, grid, ρ) * Ayᶜᶠᶜ(i, j + 1, k, grid) * v⁺
    M⁻ = ℑyᵃᶠᵃ(i, j,     k, grid, ρ) * Ayᶜᶠᶜ(i, j,     k, grid) * v⁻
    c₁⁺, c₂⁺ = paired_upwind_reconstructed_tracer_rcp6(i, j + 1, k, grid, scheme₁, scheme₂, Val(2), v⁺, c₁, c₂)
    c₁⁻, c₂⁻ = paired_upwind_reconstructed_tracer_rcp6(i, j,     k, grid, scheme₁, scheme₂, Val(2), v⁻, c₁, c₂)
    return M⁺ * c₁⁺ - M⁻ * c₁⁻, M⁺ * c₂⁺ - M⁻ * c₂⁻
end

@inline function paired_flux_divergence_z_rcp6(i, j, k, grid, scheme₁, scheme₂, ρ, w, offset, c₁, c₂)
    td = TimeSteppers.time_discretization(scheme₁)
    wᵀ⁺ = add_vertical_offset(@inbounds(w[i, j, k + 1]), offset, i, j, k + 1)
    wᵀ⁻ = add_vertical_offset(@inbounds(w[i, j, k]),     offset, i, j, k)
    w̃⁺ = explicit_velocity_scale_scalar(wᵀ⁺, Δz⁻¹ᶜᶜᶠ(i, j, k + 1, grid), td) * wᵀ⁺
    w̃⁻ = explicit_velocity_scale_scalar(wᵀ⁻, Δz⁻¹ᶜᶜᶠ(i, j, k,     grid), td) * wᵀ⁻
    M⁺ = ℑzᵃᵃᶠ(i, j, k + 1, grid, ρ) * Azᶜᶜᶠ(i, j, k + 1, grid) * w̃⁺
    M⁻ = ℑzᵃᵃᶠ(i, j, k,     grid, ρ) * Azᶜᶜᶠ(i, j, k,     grid) * w̃⁻
    c₁⁺, c₂⁺ = paired_upwind_reconstructed_tracer_rcp6(i, j, k + 1, grid, scheme₁, scheme₂, Val(3), w̃⁺, c₁, c₂)
    c₁⁻, c₂⁻ = paired_upwind_reconstructed_tracer_rcp6(i, j, k,     grid, scheme₁, scheme₂, Val(3), w̃⁻, c₁, c₂)
    F₁⁺ = mask_vertical_tracer_flux(i, j, k + 1, grid, M⁺ * c₁⁺)
    F₁⁻ = mask_vertical_tracer_flux(i, j, k,     grid, M⁻ * c₁⁻)
    F₂⁺ = mask_vertical_tracer_flux(i, j, k + 1, grid, M⁺ * c₂⁺)
    F₂⁻ = mask_vertical_tracer_flux(i, j, k,     grid, M⁻ * c₂⁻)
    return F₁⁺ - F₁⁻, F₂⁺ - F₂⁻
end

@inline function paired_tracer_flux_divergence_rcp6(i, j, k, grid, scheme₁, scheme₂, ρ, U, c₁, c₂, offset = nothing)
    dx₁, dx₂ = paired_flux_divergence_x_rcp6(i, j, k, grid, scheme₁, scheme₂, ρ, U.u, c₁, c₂)
    dy₁, dy₂ = paired_flux_divergence_y_rcp6(i, j, k, grid, scheme₁, scheme₂, ρ, U.v, c₁, c₂)
    dz₁, dz₂ = paired_flux_divergence_z_rcp6(i, j, k, grid, scheme₁, scheme₂, ρ, U.w, offset, c₁, c₂)
    V⁻¹ = V⁻¹ᶜᶜᶜ(i, j, k, grid)
    return V⁻¹ * (dx₁ + dy₁ + dz₁), V⁻¹ * (dx₂ + dy₂ + dz₂)
end

advection_workgroup(arch) = _advection_workgroup(Architectures.child_architecture(arch))
_advection_workgroup(arch) = nothing
