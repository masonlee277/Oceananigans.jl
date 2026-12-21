include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Random: MersenneTwister
using Oceananigans.Advection: Advection, BatchedReciprocalDivision, biased_weno_weights,
                              paired_weno_reconstructions, weno_reconstruct_stencil,
                              weno5_reconstruct_stencil_pair_rcp6, batch_rcp6_v2f32, batch_rcp2_v2f32, v2f32,
                              batched_tracer_flux_divergence!, launch_zstream_batched_weno5!,
                              update_bounds_preserving_limiters!, materialize_advection, LeftBias, RightBias
using Oceananigans.Utils: BackendOptimizedDivision, NormalDivision

function float32_ulp_distance(a::Float32, b::Float32)
    (isnan(a) || isnan(b)) && return typemax(Int64)
    a == b && return Int64(0)
    ia = reinterpret(Int32, a)
    ib = reinterpret(Int32, b)
    ua = ia < 0 ? Int64(0x80000000) - Int64(reinterpret(UInt32, a)) : Int64(reinterpret(UInt32, a))
    ub = ib < 0 ? Int64(0x80000000) - Int64(reinterpret(UInt32, b)) : Int64(reinterpret(UInt32, b))
    return abs(ua - ub)
end

@testset "BatchedReciprocalDivision (1-MUFU WENO-Z)" begin
    grid = RectilinearGrid(CPU(), Float32; size=(8, 8, 8), halo=(5, 5, 5), extent=(1, 1, 1))

    # Default weight computation remains BackendOptimizedDivision; ENV toggle selects BatchedReciprocalDivision
    withenv("OCEANANIGANS_WENO5_BATCH_RCP" => nothing) do
        mat = materialize_advection(WENO(Float32; order=5), grid)
        @test mat isa WENO{3, Float32, BackendOptimizedDivision}
    end
    withenv("OCEANANIGANS_WENO5_BATCH_RCP" => "1") do
        mat = materialize_advection(WENO(Float32; order=5), grid)
        @test mat isa WENO{3, Float32, BatchedReciprocalDivision}
    end

    scheme_ref = WENO(Float32; order=5, weight_computation=BackendOptimizedDivision)
    scheme_bat = WENO(Float32; order=5, weight_computation=BatchedReciprocalDivision)

    # Constant, subnormal, smooth, shocked, symmetric cusp, and large-magnitude stencils
    deterministic_stencils = [
        (0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0),
        (300.0f0, 300.0f0, 300.0f0, 300.0f0, 300.0f0),
        (-12.5f0, -12.5f0, -12.5f0, -12.5f0, -12.5f0),
        (1.0f-40, 1.0f-40, 1.0f-40, 1.0f-40, 1.0f-40),
        (1.0f-40, 2.0f-40, 1.5f-40, 3.0f-40, 1.0f-40),
        (1.0f-35, 2.0f-35, 1.5f-35, 3.0f-35, 1.0f-35),
        (-1.0f0, 0.0f0, 0.0f0, 0.0f0, 1.0f0),
        (-1.0f0, 0.0f0, 0.0f0, 0.0f0, nextfloat(1.0f0)),
        (0.0f0, 0.0f0, 0.0f0, 1.0f0, 1.0f0),
        (0.0f0, 0.0f0, 0.0f0, -1.0f0, -1.0f0),
        (10.0f0, 10.0f0, 10.0f0, 20.0f0, 20.0f0),
        (0.0f0, 0.0f0, 0.0f0, 1.0f18, 1.0f18),
        (1.0f0, 1.1f0, 1.25f0, 1.45f0, 1.7f0),
        (-2.0f0, -0.5f0, 0.25f0, 1.5f0, -0.75f0),
    ]

    for ψ₅ in deterministic_stencils
        δ = ntuple(m -> ψ₅[m + 1] - ψ₅[m], Val(4))
        ω_ref = biased_weno_weights(δ, nothing, scheme_ref)
        ω_bat = biased_weno_weights(δ, nothing, scheme_bat)
        @test all(isfinite, ω_bat)
        @test sum(ω_bat) ≈ 1.0f0 atol=8 * eps(Float32)

        # Single-face reconstruction (LeftBias and RightBias) on 6-point stencil
        ψ₆ = (ψ₅..., ψ₅[5])
        for b in (LeftBias, RightBias)
            c_ref = weno_reconstruct_stencil(ψ₆, nothing, scheme_ref, b)
            c_bat = weno_reconstruct_stencil(ψ₆, nothing, scheme_bat, b)
            @test isfinite(c_bat)
            @test float32_ulp_distance(c_bat, c_ref) ≤ 5
        end

        # Paired reconstructions (c⁻, c⁺) used by bounds_preserving_limiter
        c⁻_ref, c⁺_ref = paired_weno_reconstructions(scheme_ref, ψ₅)
        c⁻_bat, c⁺_bat = paired_weno_reconstructions(scheme_bat, ψ₅)
        @test isfinite(c⁻_bat) && isfinite(c⁺_bat)
        @test float32_ulp_distance(c⁻_bat, c⁻_ref) ≤ 5
        @test float32_ulp_distance(c⁺_bat, c⁺_ref) ≤ 5
    end

    # Randomized smooth, shocked, subnormal, and constant ensemble
    rng = MersenneTwister(2026)
    max_single_ulp = Int64(0)
    max_paired_ulp = Int64(0)
    for _ in 1:2_000
        scale = 10.0f0 ^ (-14.0f0 + 24.0f0 * rand(rng, Float32))
        ψ₅ = ntuple(m -> scale * (10.0f0 + 0.25f0 * sin(0.6f0 * m + rand(rng, Float32))), Val(5))
        ψ₆ = (ψ₅..., ψ₅[5] + scale * 0.05f0 * randn(rng, Float32))
        for b in (LeftBias, RightBias)
            c_ref = weno_reconstruct_stencil(ψ₆, nothing, scheme_ref, b)
            c_bat = weno_reconstruct_stencil(ψ₆, nothing, scheme_bat, b)
            @test isfinite(c_bat)
            max_single_ulp = max(max_single_ulp, float32_ulp_distance(c_bat, c_ref))
        end
        c⁻_ref, c⁺_ref = paired_weno_reconstructions(scheme_ref, ψ₅)
        c⁻_bat, c⁺_bat = paired_weno_reconstructions(scheme_bat, ψ₅)
        @test isfinite(c⁻_bat) && isfinite(c⁺_bat)
        max_paired_ulp = max(max_paired_ulp, float32_ulp_distance(c⁻_bat, c⁻_ref), float32_ulp_distance(c⁺_bat, c⁺_ref))
    end
    @test max_single_ulp ≤ 5
    @test max_paired_ulp ≤ 5

    # Float64 and constant-field end-to-end bounds-preserving limiter (zero NaN)
    scheme_f64_ref = WENO(Float64; order=5, weight_computation=NormalDivision)
    scheme_f64_bat = WENO(Float64; order=5, weight_computation=BatchedReciprocalDivision)
    ψ₆₄ = (1.0, 1.2, 1.5, 1.9, 2.4)
    c⁻₆₄_ref, c⁺₆₄_ref = paired_weno_reconstructions(scheme_f64_ref, ψ₆₄)
    c⁻₆₄_bat, c⁺₆₄_bat = paired_weno_reconstructions(scheme_f64_bat, ψ₆₄)
    @test isapprox(c⁻₆₄_bat, c⁻₆₄_ref; rtol=8 * eps(Float64))
    @test isapprox(c⁺₆₄_bat, c⁺₆₄_ref; rtol=8 * eps(Float64))

    # Constant-field end-to-end bounds-preserving limiter (zero NaN; interior constant matches 1.0f0, boundary constant matches reference)
    for (constant_value, expected_limiter) in ((0.0f0, 0.0f0), (0.5f0, 1.0f0))
        c_const = CenterField(grid)
        set!(c_const, constant_value)
        fill_halo_regions!(c_const)
        s_bp_ref = materialize_advection(WENO(Float32; order=5, bounds=(0.0f0, 1.0f0), weight_computation=BackendOptimizedDivision), grid)
        s_bp_bat = materialize_advection(WENO(Float32; order=5, bounds=(0.0f0, 1.0f0), weight_computation=BatchedReciprocalDivision), grid)
        update_bounds_preserving_limiters!((s_bp_ref,), grid, (c_const,))
        update_bounds_preserving_limiters!((s_bp_bat,), grid, (c_const,))
        θ_ref = Array(interior(s_bp_ref.bounds.limiter))
        θ_bat = Array(interior(s_bp_bat.bounds.limiter))
        @test all(isfinite, θ_bat)
        @test all(==(expected_limiter), θ_bat)
        @test θ_bat == θ_ref
    end
end

@testset "FaceBatchRCP6 (K = 2 v2f32 batch reciprocal)" begin
    rng = MersenneTwister(2027)

    # Raw 6-way and 2-way batch reciprocals across positive, negative, mixed-sign, and E = 254 extremes
    edge_batches = [
        (1.0f0, 2.0f0, 3.0f0, 4.0f0, 5.0f0, 6.0f0),
        (-1.0f0, -2.0f0, -3.0f0, -4.0f0, -5.0f0, -6.0f0),
        (-1.0f0, 2.0f0, -3.0f0, 4.0f0, -5.0f0, 6.0f0),
        (floatmin(Float32), -floatmin(Float32), 1.0f20, -1.0f-20, 1.5f38, -2.5f38),
    ]
    for xs in edge_batches
        r₁, r₂, r₃ = batch_rcp6_v2f32(BackendOptimizedDivision, v2f32(xs[1], xs[4]), v2f32(xs[2], xs[5]), v2f32(xs[3], xs[6]))
        got = (r₁[1].value, r₂[1].value, r₃[1].value, r₁[2].value, r₂[2].value, r₃[2].value)
        for m in 1:6
            ref = 1.0f0 / xs[m]
            @test isfinite(got[m])
            @test signbit(got[m]) == signbit(ref)
            @test float32_ulp_distance(got[m], ref) ≤ 5
        end
        r₂w = batch_rcp2_v2f32(BackendOptimizedDivision, v2f32(xs[1], xs[6]))
        @test signbit(r₂w[1].value) == signbit(1.0f0 / xs[1])
        @test signbit(r₂w[2].value) == signbit(1.0f0 / xs[6])
        @test float32_ulp_distance(r₂w[1].value, 1.0f0 / xs[1]) ≤ 5
        @test float32_ulp_distance(r₂w[2].value, 1.0f0 / xs[6]) ≤ 5
    end

    max_rcp6_ulp = Int64(0)
    for _ in 1:5_000
        xs = ntuple(_ -> (rand(rng, Bool) ? 1.0f0 : -1.0f0) * ldexp(1.0f0 + rand(rng, Float32), rand(rng, -125:125)), Val(6))
        r₁, r₂, r₃ = batch_rcp6_v2f32(BackendOptimizedDivision, v2f32(xs[1], xs[4]), v2f32(xs[2], xs[5]), v2f32(xs[3], xs[6]))
        got = (r₁[1].value, r₂[1].value, r₃[1].value, r₁[2].value, r₂[2].value, r₃[2].value)
        for m in 1:6
            ref = 1.0f0 / xs[m]
            @test signbit(got[m]) == signbit(ref)
            max_rcp6_ulp = max(max_rcp6_ulp, float32_ulp_distance(got[m], ref))
        end
    end
    @test max_rcp6_ulp ≤ 5

    # Paired WENO5 reconstruction across positive, negative, mixed-sign, shocked, and constant stencils
    scheme = WENO(Float32; order=5, weight_computation=BackendOptimizedDivision)
    stencil_pairs = [
        ((10.0f0, 10.2f0, 10.5f0, 10.9f0, 11.4f0, 12.0f0), (5.0f0, 5.1f0, 5.3f0, 5.6f0, 6.0f0, 6.5f0)),
        ((-10.0f0, -10.2f0, -10.5f0, -10.9f0, -11.4f0, -12.0f0), (-5.0f0, -5.1f0, -5.3f0, -5.6f0, -6.0f0, -6.5f0)),
        ((-2.0f0, -1.0f0, 0.5f0, 1.5f0, 2.5f0, 3.5f0), (3.5f0, 2.2f0, 0.8f0, -0.6f0, -1.9f0, -3.1f0)),
        ((0.0f0, 0.0f0, 0.0f0, 1.0f0, 1.0f0, 1.0f0), (0.0f0, 0.0f0, 0.0f0, -1.0f0, -1.0f0, -1.0f0)),
        ((0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0), (-7.0f0, -7.0f0, -7.0f0, -7.0f0, -7.0f0, -7.0f0)),
    ]
    for (ψ₁, ψ₂) in stencil_pairs, b in (LeftBias, RightBias)
        c₁_ref = weno_reconstruct_stencil(ψ₁, nothing, scheme, b)
        c₂_ref = weno_reconstruct_stencil(ψ₂, nothing, scheme, b)
        c₁_got, c₂_got = weno5_reconstruct_stencil_pair_rcp6(ψ₁, ψ₂, nothing, scheme, scheme, b)
        @test isfinite(c₁_got) && isfinite(c₂_got)
        @test float32_ulp_distance(c₁_got, c₁_ref) ≤ 5
        @test float32_ulp_distance(c₂_got, c₂_ref) ≤ 5
    end

    # Near-zero-crossing mixed-sign cancellation stencil stays within 1 ULP of stencil amplitude
    ψ_cross₁ = (-2.0f0, -1.2f0, -0.4f0, 0.5f0, 1.5f0, 2.6f0)
    ψ_cross₂ = (3.0f0, 1.8f0, 0.7f0, -0.4f0, -1.6f0, -2.9f0)
    for b in (LeftBias, RightBias)
        c₁_ref = weno_reconstruct_stencil(ψ_cross₁, nothing, scheme, b)
        c₂_ref = weno_reconstruct_stencil(ψ_cross₂, nothing, scheme, b)
        c₁_got, c₂_got = weno5_reconstruct_stencil_pair_rcp6(ψ_cross₁, ψ_cross₂, nothing, scheme, scheme, b)
        @test abs(c₁_got - c₁_ref) ≤ eps(Float32) * maximum(abs, ψ_cross₁)
        @test abs(c₂_got - c₂_ref) ≤ eps(Float32) * maximum(abs, ψ_cross₂)
    end

    # End-to-end batched_tracer_flux_divergence! opt-in ENV toggle (K = 2 and K = 4) and launch_zstream_batched_weno5! seam
    grid = RectilinearGrid(CPU(), Float32; size=(12, 10, 8), halo=(5, 5, 5),
                           x=(0, 1), y=(0, 1), z=(0, 1),
                           topology=(Periodic, Periodic, Bounded))
    U = (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
    set!(U.u, (x, y, z) -> 0.5f0 * sin(2f0 * Float32(π) * x))
    set!(U.v, (x, y, z) -> -0.4f0 * cos(2f0 * Float32(π) * y))
    set!(U.w, (x, y, z) -> 0.3f0 * sin(Float32(π) * z))
    foreach(fill_halo_regions!, U)

    ρ = CenterField(grid)
    set!(ρ, (x, y, z) -> 1.1f0 + 0.1f0 * cos(Float32(π) * z))
    fill_halo_regions!(ρ)

    cs = ntuple(4) do n
        f = CenterField(grid)
        sign_factor = isodd(n) ? 1.0f0 : -1.0f0
        set!(f, (x, y, z) -> sign_factor * (0.4f0 + 0.6f0 * sin(2f0 * Float32(π) * n * x) * cos(2f0 * Float32(π) * y) * sin(Float32(π) * z)))
        fill_halo_regions!(f)
        f
    end
    schemes = ntuple(n -> materialize_advection(WENO(Float32; order=5, bounds=(-2.0f0, 2.0f0)), grid), 4)
    update_bounds_preserving_limiters!(schemes, grid, cs)

    for K in (2, 4)
        Gs_ref = ntuple(_ -> CenterField(grid), K)
        Gs_rcp = ntuple(_ -> CenterField(grid), K)
        withenv("OCEANANIGANS_WENO5_FACE_RCP6" => "0") do
            batched_tracer_flux_divergence!(Gs_ref, grid, schemes[1:K], U, cs[1:K]; density=ρ)
        end
        withenv("OCEANANIGANS_WENO5_FACE_RCP6" => "1") do
            batched_tracer_flux_divergence!(Gs_rcp, grid, schemes[1:K], U, cs[1:K]; density=ρ)
        end
        for n in 1:K
            ref = Array(interior(Gs_ref[n]))
            got = Array(interior(Gs_rcp[n]))
            scale = max(maximum(abs, ref), 1.0f0)
            @test all(isfinite, got)
            @test isapprox(got, ref; rtol=32 * eps(Float32), atol=32 * eps(Float32) * scale)
        end
    end

    # Direct launch_zstream_batched_weno5! dispatch seam parity on CPU
    Gs_zref = ntuple(_ -> CenterField(grid), 2)
    Gs_zgot = ntuple(_ -> CenterField(grid), 2)
    withenv("OCEANANIGANS_WENO5_FACE_RCP6" => "0") do
        batched_tracer_flux_divergence!(Gs_zref, grid, schemes[1:2], U, cs[1:2]; density=ρ)
    end
    launch_zstream_batched_weno5!(CPU(), Gs_zgot, grid, schemes[1:2], ρ, U.u, U.v, U.w, nothing, cs[1:2], Val(-1), Val(false))
    for n in 1:2
        ref = Array(interior(Gs_zref[n]))
        got = Array(interior(Gs_zgot[n]))
        scale = max(maximum(abs, ref), 1.0f0)
        @test isapprox(got, ref; rtol=32 * eps(Float32), atol=32 * eps(Float32) * scale)
    end
end
