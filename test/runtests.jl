using Aqua
using DisorderedKinetics
using Documenter
using ExplicitImports
using ForwardDiff
using LinearAlgebra
using OffsetArrays
using SoilBiogeochemistry
using TOML
using Test

struct _TestCustomExpXi{T<:Real} <: DisorderedKinetics.TemperatureResponse
    slope::T
    t_ref::T
end
DisorderedKinetics.xi(r::_TestCustomExpXi, T) = exp(r.slope * (T - r.t_ref))

struct _TestCustomModel{T<:Real} <: DisorderedKinetics.CompartmentalModel
    k1::T
    k2::T
    a21::T
    slope::T
    t_ref::T
end
function DisorderedKinetics.compartmental_matrix(m::_TestCustomModel, T)
    f = exp(m.slope * (T - m.t_ref))
    k1t = m.k1 * f
    k2t = m.k2 * f
    return [-k1t zero(k1t); m.a21 * k1t -k2t]
end
DisorderedKinetics.input_partition(::_TestCustomModel) = [0.7, 0.3]
DisorderedKinetics.labels(::_TestCustomModel) = ["fast", "slow"]

@testset "SoilBiogeochemistry.jl" begin
    @testset "Package QA (Aqua, ExplicitImports, Docs, Doctests)" begin
        Aqua.test_all(SoilBiogeochemistry)

        if VERSION >= v"1.11"
            @test check_no_implicit_imports(SoilBiogeochemistry) === nothing
            @test check_no_stale_explicit_imports(SoilBiogeochemistry) === nothing
            @test check_all_explicit_imports_via_owners(SoilBiogeochemistry) === nothing
            @test check_all_explicit_imports_are_public(SoilBiogeochemistry) === nothing
            @test check_all_qualified_accesses_via_owners(SoilBiogeochemistry) === nothing
            @test check_all_qualified_accesses_are_public(SoilBiogeochemistry) === nothing
            @test isempty(Docs.undocumented_names(SoilBiogeochemistry))
        end

        DocMeta.setdocmeta!(
            SoilBiogeochemistry,
            :DocTestSetup,
            :(using SoilBiogeochemistry);
            recursive = true,
        )
        doctest(SoilBiogeochemistry; manual = false)
    end

    @testset "Scalar precision & input validation contracts" begin
        @test_throws MethodError ConstantTempScalar(1)
        @test_throws MethodError ConstantTempScalar(true)
        @test_throws MethodError ConstantTempScalar(1 // 2)
        @test_throws MethodError Q10TempScalar(2.0, 283.15f0, 273.15, 2.0)

        q64 = Q10TempScalar(2.0, 283.15, 273.15, 2.0)
        q32 = Q10TempScalar(2.0f0, 283.15f0, 273.15f0, 2.0f0)
        @test_throws MethodError temperature_scalar(q64, 293.15f0)
        @test_throws MethodError temperature_scalar(q32, 293.15)
        @test isnan(temperature_scalar(q64, -5.0))
        @test isnan(temperature_scalar(q64, 0.0))

        @test_throws ArgumentError ConstantTempScalar(-0.1)
        @test_throws ArgumentError Q10TempScalar(-1.5, 283.15, 273.15, 1.5)
        @test_throws ArgumentError LogMatricPotentialMoisture(-0.01, -2.5)
        @test_throws ArgumentError LogMatricPotentialMoisture(-2.5, 0.1)
        @test_throws ArgumentError SoilEnvironment(;
            t_soil = 285.0, theta_liq = 0.2, theta_sat = 0.0,
            theta_fc = 0.3, theta_wilt = 0.1, psi_mpa = -0.1,
        )
    end

    @testset "TRENDY v15 environmental rate laws & kinks (Float32 / Float64)" begin
        params = load_soil_reference_params()
        @test haskey(params, "temperature")
        @test haskey(params, "moisture")

        for FT in (Float32, Float64)
            rtol = FT === Float32 ? 1.0f-5 : 1.0e-12
            env_base = SoilEnvironment(;
                t_soil = FT(293.15),
                t_air = FT(295.15),
                theta_liq = FT(0.30),
                theta_ice = FT(0.0),
                theta_sat = FT(0.45),
                theta_fc = FT(0.32),
                theta_wilt = FT(0.10),
                psi_mpa = FT(-0.05),
                precip_rate = FT(1.2),
                o2_scalar = FT(0.9),
                t_top_soil = FT(293.15),
            )

            # 1. ORCHIDEE 30 degC hard ceiling & monotone quadratic moisture on [0, 1]
            orch_t = CappedExponentialTempScalar(FT(0.69), FT(303.15), FT(1.0))
            @test @inferred(temperature_scalar(orch_t, FT(303.15))) == one(FT)
            @test @inferred(temperature_scalar(orch_t, FT(313.15))) == one(FT)
            @test ForwardDiff.derivative(t -> temperature_scalar(orch_t, t), FT(308.15)) == zero(FT)
            orch_w = QuadraticWFPSMoisture(FT(-1.1), FT(2.4), FT(-0.29), FT(0.25), FT(1.0))
            env_sat = SoilEnvironment(;
                t_soil = FT(293.15), theta_liq = FT(0.45), theta_sat = FT(0.45),
                theta_fc = FT(0.32), theta_wilt = FT(0.10), psi_mpa = FT(-0.002),
            )
            @test @inferred(moisture_scalar(orch_w, env_sat)) == one(FT)

            # 2. LPJmL combined min(1, f_T * f_W) cap zeroing d(xi)/dT in warm moist soil
            lpj_t = LloydTaylorTempScalar(FT(308.56), FT(283.15), FT(217.13), FT(233.15), zero(FT))
            lpj_w = CubicAvailableWFPSMoisture(
                FT(0.04021601), FT(0.71890122), FT(4.26937932), FT(-5.00505434), zero(FT), one(FT),
            )
            lpj_mod = CappedModifier(MultiplicativeModifier(lpj_t, lpj_w, NoOxygenScalar()), one(FT))
            env_warm = SoilEnvironment(;
                t_soil = FT(298.15), theta_liq = FT(0.30), theta_sat = FT(0.45),
                theta_fc = FT(0.32), theta_wilt = FT(0.10), psi_mpa = FT(-0.03),
            )
            @test @inferred(environmental_modifier(lpj_mod, env_warm)) == one(FT)
            d_warm = ForwardDiff.derivative(
                t -> environmental_modifier(
                    lpj_mod,
                    SoilEnvironment(;
                        t_soil = t, theta_liq = FT(0.30), theta_sat = FT(0.45),
                        theta_fc = FT(0.32), theta_wilt = FT(0.10), psi_mpa = FT(-0.03),
                    ),
                ),
                FT(298.15),
            )
            @test iszero(d_warm)

            # 3. iMAPLE 0 degC moisture step jump & clipped linear [0, 30] degC ramp
            im_t = ClippedLinearTempScalar(FT(273.15), FT(303.15), FT(0.046), one(FT))
            im_w = FreezeStepLinearMoisture(FT(273.15), FT(0.01), FT(0.70), FT(0.01), one(FT))
            env_above0 = SoilEnvironment(;
                t_soil = FT(273.25), theta_liq = FT(0.315), theta_sat = FT(0.45),
                theta_fc = FT(0.32), theta_wilt = FT(0.10), psi_mpa = FT(-0.05),
            )
            env_below0 = SoilEnvironment(;
                t_soil = FT(273.05), theta_liq = FT(0.315), theta_sat = FT(0.45),
                theta_fc = FT(0.32), theta_wilt = FT(0.10), psi_mpa = FT(-0.05),
            )
            @test @inferred(moisture_scalar(im_w, env_above0)) == one(FT)
            @test moisture_scalar(im_w, env_below0) < FT(0.03)
            @test temperature_scalar(im_t, FT(260.0)) ≈ FT(0.046) rtol = rtol
            @test temperature_scalar(im_t, FT(315.0)) == one(FT)

            # 4. AirTempRouting zero soil-T sensitivity vs TopLayerFreezeGateRouting shutoff
            q_law = Q10TempScalar(FT(2.0), FT(283.15), FT(273.15), FT(2.0))
            d_air_wrt_soil = ForwardDiff.derivative(
                ts -> temperature_scalar(
                    q_law,
                    SoilEnvironment(;
                        t_soil = ts, t_air = FT(293.15), theta_liq = FT(0.3),
                        theta_sat = FT(0.45), theta_fc = FT(0.32), theta_wilt = FT(0.1),
                        psi_mpa = FT(-0.05),
                    ),
                    AirTempRouting(),
                ),
                FT(285.0),
            )
            @test iszero(d_air_wrt_soil)

            gate = TopLayerFreezeGateRouting(FT(273.15))
            env_top_frozen = SoilEnvironment(;
                t_soil = FT(280.0), theta_liq = FT(0.3), theta_sat = FT(0.45),
                theta_fc = FT(0.32), theta_wilt = FT(0.1), psi_mpa = FT(-0.05),
                t_top_soil = FT(271.0),
            )
            @test iszero(temperature_scalar(q_law, env_top_frozen, gate))
            @test temperature_scalar(q_law, env_base, gate) > zero(FT)

            # 5. Remaining temperature, moisture & oxygen laws
            arr = ArrheniusTempScalar(FT(55000.0), FT(288.15), FT(8.3144626))
            pk = PeakedArrheniusTempScalar(FT(60000.0), FT(200000.0), FT(650.0), FT(288.15), FT(8.3144626))
            th_p = params["temperature"]["classic_tanh_q10"]
            th = TanhQ10TempScalar(
                FT(th_p["q10_base"]), FT(th_p["q10_amp"]), FT(th_p["t_inflect"]),
                FT(th_p["t_width"]), FT(th_p["t_ref"]), FT(th_p["t_freeze_gate"]), FT(th_p["freeze_factor"]),
            )
            # CLASSIC source-verified +1 K sensitivity at 20 degC is +8.73%/K:
            classic_plus1k = temperature_scalar(th, FT(294.16)) / temperature_scalar(th, FT(293.16)) - one(FT)
            @test isapprox(classic_plus1k, FT(0.0873); atol = FT(5e-4))
            yg = GaussianTempScalar(FT(0.095), FT(0.0014), FT(273.15))
            cm_p = params["temperature"]["lpj_guess_cm"]
            cm = CominsMcMurtrieTempScalar(
                FT(cm_p["c0"]), FT(cm_p["c1"]), FT(cm_p["exp_pos"]), FT(cm_p["t_max_scale"]),
                FT(cm_p["exp_neg"]), FT(cm_p["t_freeze"]), FT(cm_p["t_min_decomp"]), FT(cm_p["q10_frozen"]),
            )
            cm_plus1k = temperature_scalar(cm, FT(294.15)) / temperature_scalar(cm, FT(293.15)) - one(FT)
            @test isapprox(cm_plus1k, FT(0.0755); atol = FT(5e-4))
            @test iszero(temperature_scalar(cm, FT(265.15)))
            @test isfinite(ForwardDiff.derivative(t -> temperature_scalar(cm, t), FT(271.15)))
            sdgvm_t = PiecewiseSDGVMTempScalar(FT(273.15))
            sdgvm_plus1k = temperature_scalar(sdgvm_t, FT(294.15)) / temperature_scalar(sdgvm_t, FT(293.15)) - one(FT)
            @test isapprox(sdgvm_plus1k, FT(0.0760); atol = FT(5e-4))
            @test iszero(temperature_scalar(sdgvm_t, FT(270.15)))
            @test @inferred(temperature_scalar(arr, FT(288.15))) ≈ one(FT) rtol = rtol
            @test @inferred(temperature_scalar(pk, FT(288.15))) ≈ one(FT) rtol = rtol
            @test temperature_scalar(th, FT(271.15)) < FT(0.2) * temperature_scalar(th, FT(273.15))
            @test @inferred(temperature_scalar(yg, FT(273.15))) ≈ one(FT) rtol = rtol

            clm_w = LogMatricPotentialMoisture(FT(-2.5), FT(-0.002))
            cent_w = CenturyWFPSMoisture(FT(60.0), FT(800.0), FT(0.000371), FT(-0.0748), FT(4.13))
            env_opt60 = SoilEnvironment(;
                t_soil = FT(290.0), theta_liq = FT(0.2699), theta_sat = FT(0.45),
                theta_fc = FT(0.32), theta_wilt = FT(0.10), psi_mpa = FT(-0.05),
            )
            @test isapprox(moisture_scalar(cent_w, env_opt60), one(FT); atol = FT(1e-4))
            @test isapprox(moisture_scalar(cent_w, env_sat), FT(0.36); atol = FT(1e-3))
            jules_w = PiecewiseTentMoisture(FT(1.7), FT(0.2), FT(0.8), FT(0.8), true)
            # Heavy-clay check (s_wilt = 0.50 => s_opt = 0.75 < 1.7 * s_wilt): matches JULES microbe_jls.F90:195-201
            env_clay_wet = SoilEnvironment(;
                t_soil = FT(290.0), theta_liq = FT(0.40), theta_sat = FT(0.50),
                theta_fc = FT(0.38), theta_wilt = FT(0.25), psi_mpa = FT(-0.05),
            )
            @test isapprox(moisture_scalar(jules_w, env_clay_wet), one(FT) - FT(0.8) * (FT(0.80) - FT(0.75)); rtol = rtol)
            foley_w = ExponentialSaturationMoisture(one(FT))
            visit_w = DualMonodMoisture(FT(0.5), FT(0.05), FT(0.2), FT(0.8), FT(0.6), FT(0.4))
            yasso_w = PrecipitationMoisture(FT(1.21))
            o2_mm = PoreSpaceMonodOxygen(FT(1.67), FT(0.209), FT(4 / 3), FT(0.121))
            @test zero(FT) <= @inferred(moisture_scalar(clm_w, env_base)) <= one(FT)
            @test FT(0.2) <= @inferred(moisture_scalar(jules_w, env_base)) <= one(FT)
            @test zero(FT) < @inferred(moisture_scalar(foley_w, env_base)) <= one(FT)
            @test FT(0.2) <= @inferred(moisture_scalar(visit_w, env_base)) <= one(FT)
            @test zero(FT) < @inferred(moisture_scalar(yasso_w, env_base)) < one(FT)
            @test zero(FT) < @inferred(oxygen_scalar(o2_mm, env_base)) < one(FT)
            @test iszero(oxygen_scalar(o2_mm, env_sat))
        end
    end

    @testset "CompartmentalCascade: Float32/64 conservation, Floquet spin-up, OffsetArrays & a_bar/tau invariance" begin
        for FT in (Float32, Float64)
            rtol = FT === Float32 ? 2.0f-4 : 1.0e-12
            mod = MultiplicativeModifier(
                Q10TempScalar(FT(2.0), FT(283.15), FT(273.15), FT(2.0)),
                PiecewiseTentMoisture(FT(1.7), FT(0.2), FT(0.8), FT(0.8), true),
                PrescribedOxygenScalar(),
            )
            century = century_3pool_cascade(
                FT; sand = FT(0.5), clay = FT(0.2),
                base_rates_yr = FT[7.3, 0.2, 0.0045],
                input_fractions = FT[0.6, 0.4, 0.0],
                seconds_per_year = FT(31557600.0),
                modifier = mod,
            )
            env = SoilEnvironment(;
                t_soil = FT(288.15), theta_liq = FT(0.28), theta_sat = FT(0.45),
                theta_fc = FT(0.32), theta_wilt = FT(0.10), psi_mpa = FT(-0.05),
                o2_scalar = FT(0.95),
            )
            lit = FT(2.0e-8)
            dt = FT(1800.0) # 30-min sub-daily step: passive k*dt ~ 2.5e-10!
            c0 = FT[0.5, 4.0, 8.0]
            c1, rh = @inferred step_soil_carbon(century, c0, env, lit, dt)
            # Passive pool must strictly decay even in Float32 for 30-min step:
            @test c1[3] != c0[3]
            mass_err = abs((sum(c1) - sum(c0)) - (lit - rh) * dt)
            @test mass_err <= eps(FT) * FT(64) * sum(c0)

            c_eq = steady_state_carbon(century, env, lit)
            rh_eq = soil_respiration(century, c_eq, env)
            @test isapprox(rh_eq, lit; rtol)

            # Structural theorem: age_amplification is invariant under shared xi(env)
            amp1 = steady_age_amplification(century, env)
            env_cold_dry = SoilEnvironment(;
                t_soil = FT(270.15), theta_liq = FT(0.12), theta_sat = FT(0.45),
                theta_fc = FT(0.32), theta_wilt = FT(0.10), psi_mpa = FT(-1.2),
                o2_scalar = FT(0.5),
            )
            amp2 = steady_age_amplification(century, env_cold_dry)
            @test isapprox(amp1, amp2; rtol)
        end

        # Floquet periodic steady-state orbit closure + OffsetArray support
        mod64 = MultiplicativeModifier(
            Q10TempScalar(2.0, 283.15, 273.15, 2.0),
            ExponentialSaturationMoisture(1.0),
            NoOxygenScalar(),
        )
        rothc = rothc_4pool_cascade(
            Float64; clay_percent = 23.4, dpm_rpm_ratio = 1.44,
            base_rates_yr = [10.0, 0.3, 0.66, 0.02],
            seconds_per_year = 31557600.0, modifier = mod64,
        )
        n_days = 73
        dt_step = 5.0 * 86400.0
        envs_vec = [
            SoilEnvironment(;
                t_soil = 285.15 + 10.0 * sin(2pi * k / n_days),
                theta_liq = 0.25 + 0.10 * cos(2pi * k / n_days),
                theta_sat = 0.45, theta_fc = 0.32, theta_wilt = 0.10, psi_mpa = -0.05,
            ) for k in 1:n_days
        ]
        lits_vec = [1.5e-8 * (1.0 + 0.6 * sin(2pi * k / n_days)) for k in 1:n_days]

        envs_off = OffsetArray(envs_vec, -36:36)
        lits_off = OffsetArray(lits_vec, -36:36)
        c_per = periodic_steady_state_carbon(rothc, envs_off, lits_off, dt_step)

        c_run = copy(c_per)
        c_buf = similar(c_run)
        for k in eachindex(envs_off, lits_off)
            step_soil_carbon!(c_buf, rothc, c_run, envs_off[k], lits_off[k], dt_step)
            copyto!(c_run, c_buf)
        end
        @test isapprox(c_run, c_per; rtol = 1.0e-12)

        # Custom OffsetArray axes on cascade pools themselves
        A_off = OffsetArray([-1.0 0.0; 0.45 -1.0], 0:1, 0:1)
        k_off = OffsetArray([1.0e-7, 2.0e-9], 0:1)
        u_off = OffsetArray([0.85, 0.15], 0:1)
        cas_off = CompartmentalCascade(A_off, k_off, u_off, mod64, [:litter, :som])
        c0_off = OffsetArray([1.0, 10.0], 0:1)
        c1_off, rh_off = step_soil_carbon(cas_off, c0_off, envs_vec[1], 1.0e-8, 86400.0)
        @test axes(c1_off) == (0:1,)
        @test isapprox((sum(c1_off) - sum(c0_off)), (1.0e-8 - rh_off) * 86400.0; atol = 1.0e-14)
    end

    @testset "DAMMSoilModel: non-separable SOC x theta_liq & blow-up detection" begin
        damm = DAMMSoilModel(;
            v_ref = 0.0258, activation_energy = 60000.0, t_ref = 288.15,
            gas_constant = 8.314462618, p_soluble = 4.14e-4, d_liq = 3.17,
            km_substrate = 0.0995, d_oa = 1.67, o2_fraction = 0.209,
            km_o2 = 0.121, depth_efolding = 0.5,
        )
        mk_env(w) = SoilEnvironment(;
            t_soil = 293.15, theta_liq = w * 0.45, theta_sat = 0.45,
            theta_fc = 0.30, theta_wilt = 0.10, psi_mpa = -0.05,
        )
        # Non-separability: normalized moisture curve R(w)/R(0.5) depends on C_som!
        r_low_ratio = soil_respiration(damm, 5.0, mk_env(0.75)) / soil_respiration(damm, 5.0, mk_env(0.40))
        r_high_ratio = soil_respiration(damm, 100.0, mk_env(0.75)) / soil_respiration(damm, 100.0, mk_env(0.40))
        @test abs(r_low_ratio - r_high_ratio) > 0.05

        env_opt = mk_env(0.55)
        r_max = damm_max_respiration(damm, env_opt)
        src_ok = 0.4 * r_max
        @test has_finite_equilibrium(damm, env_opt, src_ok)
        c_star = steady_state_carbon(damm, env_opt, src_ok)
        @test isapprox(soil_respiration(damm, c_star, env_opt), src_ok; rtol = 1.0e-12)

        @test !has_finite_equilibrium(damm, env_opt, 1.05 * r_max)
        @test_throws DomainError steady_state_carbon(damm, env_opt, 1.05 * r_max)

        c_n, rh_n = step_soil_carbon(damm, c_star, env_opt, src_ok, 3600.0)
        @test isapprox(c_n, c_star; rtol = 1.0e-11)
        @test isapprox(rh_n, src_ok; rtol = 1.0e-11)

        # Continuity and AD smoothness at c_curr == 0.0:
        c_at_zero, rh_at_zero = step_soil_carbon(damm, 0.0, env_opt, src_ok, 30 * 86400.0)
        c_tiny, rh_tiny = step_soil_carbon(damm, 1.0e-300, env_opt, src_ok, 30 * 86400.0)
        @test isapprox(c_at_zero, c_tiny; rtol = 1.0e-14)
        @test isapprox(rh_at_zero, rh_tiny; rtol = 1.0e-14)
        @test rh_at_zero > 0.0
        @test ForwardDiff.derivative(c -> step_soil_carbon(damm, c, env_opt, src_ok, 3600.0)[2], 0.0) > 0.0
    end

    @testset "VerticalSoilColumn: exact mass conservation, isothermal D-invariance & Peclet safety" begin
        mod = MultiplicativeModifier(
            Q10TempScalar(2.0, 283.15, 273.15, 2.0),
            NoMoistureScalar(),
            NoOxygenScalar(),
        )
        dalec = dalec_2pool_cascade(
            Float64; base_rates_yr = [1.8, 0.04], humification_fraction = 0.45,
            input_fractions = [0.85, 0.15], seconds_per_year = 31557600.0, modifier = mod,
        )
        dz = [0.05, 0.10, 0.25, 0.60]
        col_diff = VerticalSoilColumn(;
            base = dalec, dz, diffusivity = 1.0e-11, advection = 5.0e-10, input_efolding = 0.15,
        )
        V = vertical_transport_matrix(col_diff)
        # Zero-flux boundaries => exact zero column sums
        @test maximum(abs, sum(V; dims = 1)) <= 1.0e-16
        # Upwind advection => every off-diagonal is >= 0
        for j in axes(V, 2), i in axes(V, 1)
            i == j || @test V[i, j] >= 0.0
        end

        iso_env = SoilEnvironment(;
            t_soil = 288.15, theta_liq = 0.30, theta_sat = 0.45,
            theta_fc = 0.32, theta_wilt = 0.10, psi_mpa = -0.05,
        )
        iso_envs = fill(iso_env, length(dz))
        c_col_eq = steady_state_column(col_diff, iso_envs, 2.0e-8)
        c_0d_eq = steady_state_carbon(dalec, iso_env, 2.0e-8)
        # Isothermal column total per pool must equal 0D cascade steady state independently of D and v!
        @test isapprox(vec(sum(c_col_eq; dims = 2)), c_0d_eq; rtol = 1.0e-12)

        c_curr = 0.7 .* c_col_eq
        c_next = similar(c_curr)
        dt = 86400.0
        _, rh_tot = step_soil_column!(c_next, col_diff, c_curr, iso_envs, 2.0e-8, dt)
        @test isapprox(sum(c_next) - sum(c_curr), (2.0e-8 - rh_tot) * dt; atol = 1.0e-13)
    end

    @testset "DisorderedKinetics.jl extension: continuous Ea spectrum + moisture/O2 & cascade bridge" begin
        sec_yr = 31557600.0
        dk = from_reference(; pool_turnover = 3.3, Tref = 283.15, dist = GaussianEa(60.0, 5.0), N = 40)
        dk_soil = DisorderedSoilModel(
            dk;
            moisture = PiecewiseTentMoisture(1.7, 0.2, 0.8, 0.8, false),
            oxygen = PrescribedOxygenScalar(),
            seconds_per_year = sec_yr,
        )
        # At optimal moisture (s = s_opt => f_W = 1) and O2 = 1, matches DisorderedKinetics exactly!
        env_opt = SoilEnvironment(;
            t_soil = 283.15, theta_liq = 0.55 * 0.45, theta_sat = 0.45,
            theta_fc = 0.32, theta_wilt = 0.10 * 0.45, psi_mpa = -0.03, o2_scalar = 1.0,
        )
        @test moisture_scalar(dk_soil.moisture, env_opt) ≈ 1.0
        @test steady_transit_time(dk_soil, env_opt; seconds_per_unit = sec_yr) ≈ transit_time(dk, 283.15) rtol = 1e-12
        @test steady_mean_age(dk_soil, env_opt; seconds_per_unit = sec_yr) ≈ mean_age(dk, 283.15) rtol = 1e-12
        @test steady_age_amplification(dk_soil, env_opt) ≈ age_amplification(dk, 283.15) rtol = 1e-12
        @test steady_radiocarbon_modern(dk_soil, env_opt, LAMBDA_C14 / sec_yr) ≈ fraction_modern(dk, 283.15) rtol = 1e-12

        # Unlike single-scalar TRENDY cascades, DK's age_amplification VARIES with T_soil
        # while remaining invariant to separable moisture/oxygen scaling at fixed T_soil!
        env_warm_dry = SoilEnvironment(;
            t_soil = 298.15, theta_liq = 0.12, theta_sat = 0.45,
            theta_fc = 0.32, theta_wilt = 0.045, psi_mpa = -0.8, o2_scalar = 0.6,
        )
        env_cold_dry = SoilEnvironment(;
            t_soil = 268.15, theta_liq = 0.12, theta_sat = 0.45,
            theta_fc = 0.32, theta_wilt = 0.045, psi_mpa = -0.8, o2_scalar = 0.6,
        )
        @test steady_age_amplification(dk_soil, env_cold_dry) > 2.0 * steady_age_amplification(dk_soil, env_warm_dry)
        @test steady_age_amplification(dk_soil, env_warm_dry) ≈ age_amplification(dk, 298.15) rtol = 1e-12

        # Transient conservation + Floquet periodic steady state on 40-node DK spectrum
        c0 = steady_state_carbon(dk_soil, env_opt, 1.0 / sec_yr)
        @test sum(c0) ≈ steady_stock(dk, 283.15; input = 1.0) rtol = 1e-12
        @test soil_respiration(dk_soil, c0, env_opt) ≈ 1.0 / sec_yr rtol = 1e-12
        ctsm_wrap = DisorderedSoilModel(CLM5Model(; vintage = :ctsm6); seconds_per_year = sec_yr)
        c0_ctsm = steady_state_carbon(ctsm_wrap, env_opt, 1.0 / sec_yr)
        @test soil_respiration(ctsm_wrap, c0_ctsm, env_opt) ≈ 1.0 / sec_yr rtol = 1e-12
        c1, rh1 = step_soil_carbon(dk_soil, c0, env_warm_dry, 1.0 / sec_yr, 86400.0)
        @test isapprox(sum(c1) - sum(c0), (1.0 / sec_yr - rh1) * 86400.0; atol = 1e-14)

        envs_cyc = [
            SoilEnvironment(;
                t_soil = 283.15 + 8.0 * sin(2pi * m / 12),
                theta_liq = 0.22 + 0.08 * cos(2pi * m / 12),
                theta_sat = 0.45, theta_fc = 0.32, theta_wilt = 0.045,
                psi_mpa = -0.05, o2_scalar = 0.95,
            ) for m in 1:12
        ]
        lits_cyc = fill(1.0 / sec_yr, 12)
        dt_mo = sec_yr / 12
        c_dk_per = periodic_steady_state_carbon(dk_soil, envs_cyc, lits_cyc, dt_mo)
        c_chk = copy(c_dk_per)
        for m in 1:12
            c_chk, _ = step_soil_carbon(dk_soil, c_chk, envs_cyc[m], lits_cyc[m], dt_mo)
        end
        @test isapprox(c_chk, c_dk_per; rtol = 1e-12)

        # Extreme high-Ea Gauss-Laguerre tail (GammaEa, N = 100): zero 1 - phi_diag cancellation!
        dk_gam_tail = from_reference(; pool_turnover = 3.3, Tref = 283.15, dist = GammaEa(mean = 60.0, std = 5.0), N = 100)
        dk_gam_soil = DisorderedSoilModel(dk_gam_tail; seconds_per_year = sec_yr)
        c_gam_per = periodic_steady_state_carbon(dk_gam_soil, envs_cyc, lits_cyc, dt_mo)
        @test all(isfinite, c_gam_per) && all(>=(0.0), c_gam_per)

        # Float32, BigFloat, and ForwardDiff.Dual{Tag,Float32} precision preservation on DisorderedSoilModel
        for P in (Float32, BigFloat)
            sec_p = P(31557600)
            m_dk_p = DisorderedSoilModel(
                dk;
                moisture = PiecewiseTentMoisture(P(17) / P(10), P(2) / P(10), P(8) / P(10), P(8) / P(10), false),
                seconds_per_year = sec_p,
            )
            m_clm_p = DisorderedSoilModel(CLM5Model(; vintage = :ctsm6, ξ = Q10Xi(1.5; Tref = 298.15)); seconds_per_year = sec_p)
            env_p = SoilEnvironment(;
                t_soil = P(28515) / P(100), theta_liq = P(24) / P(100), theta_sat = P(45) / P(100),
                theta_fc = P(32) / P(100), theta_wilt = P(10) / P(100), psi_mpa = -P(5) / P(100),
            )
            lit_p = P(1) / sec_p
            dt_p = P(86400)
            for mp in (m_dk_p, m_clm_p)
                ceq_p = steady_state_carbon(mp, env_p, lit_p)
                @test eltype(ceq_p) === P
                cnext_p, rhp = step_soil_carbon(mp, ceq_p, env_p, lit_p, dt_p)
                @test eltype(cnext_p) === P && typeof(rhp) === P
                @test isapprox(soil_respiration(mp, ceq_p, env_p), lit_p; rtol = P === Float32 ? 1.0f-4 : P(1e-25))
                @test typeof(steady_transit_time(mp, env_p; seconds_per_unit = sec_p)) === P
                @test typeof(steady_mean_age(mp, env_p; seconds_per_unit = sec_p)) === P
                @test typeof(steady_age_amplification(mp, env_p)) === P
                @test typeof(steady_radiocarbon_modern(mp, env_p, P(LAMBDA_C14) / sec_p)) === P
                cper_p = periodic_steady_state_carbon(mp, [env_p, env_p], [lit_p, lit_p], dt_p)
                @test eltype(cper_p) === P
            end
        end
        m_f32 = DisorderedSoilModel(dk; seconds_per_year = 31557600.0f0)
        c0_f32 = fill(0.1f0, 40)
        d_f32 = ForwardDiff.derivative(ts -> begin
            ep = SoilEnvironment(;
                t_soil = ts, theta_liq = 0.25f0, theta_sat = 0.45f0,
                theta_fc = 0.32f0, theta_wilt = 0.10f0, psi_mpa = -0.05f0,
            )
            step_soil_carbon(m_f32, c0_f32, ep, 1.0f-8, 86400.0f0)[2]
        end, 288.15f0)
        @test d_f32 isa Float32 && isfinite(d_f32) && d_f32 > 0.0f0

        # Round-trip bridge: SoilBiogeochemistry.CompartmentalCascade -> DisorderedKinetics.CascadeModel
        # preserves BOTH steady-state age/radiocarbon AND temperature sensitivity!
        cent_sbgc = century_3pool_cascade(
            Float64; sand = 0.5, clay = 0.2, base_rates_yr = [7.3, 0.2, 0.0045],
            input_fractions = [0.6, 0.4, 0.0], seconds_per_year = sec_yr,
            modifier = MultiplicativeModifier(Q10TempScalar(2.0, 283.15, 273.15, 2.0)),
        )
        dk_casc = to_disordered_kinetics_model(cent_sbgc, env_opt; seconds_per_year = sec_yr)
        @test mean_age(dk_casc, 283.15) ≈ steady_mean_age(cent_sbgc, env_opt; seconds_per_unit = sec_yr) rtol = 1e-12
        @test fraction_modern(dk_casc, 283.15) ≈
              steady_radiocarbon_modern(cent_sbgc, env_opt, LAMBDA_C14 / sec_yr) rtol = 1e-12
        @test q10_bulk(dk_casc, 283.15) ≈ 2.0 rtol = 1e-12
        @test apparent_q10(dk_casc, 283.15) ≈ 2.0 ^ (283.15 / 293.15) rtol = 1e-6
        @test_throws ArgumentError periodic_steady_state_carbon(dk_soil, envs_cyc, lits_cyc, 0.0)
        @test_throws ArgumentError steady_radiocarbon_modern(dk_soil, env_opt, -1.0e-11)
    end

    @testset "ForwardDiff 1st and 2nd derivatives vs BigFloat central differences" begin
        function scalar_pipeline(x)
            t_s, w_l, q10, c_in = x
            P = SoilBiogeochemistry.primal_float_type(eltype(x))
            env = SoilEnvironment(;
                t_soil = t_s, theta_liq = w_l, theta_sat = P(0.45),
                theta_fc = P(0.32), theta_wilt = P(0.08), psi_mpa = P(-0.06),
            )
            mod = MultiplicativeModifier(
                Q10TempScalar(q10, P(283.15), P(273.15), q10),
                ExponentialSaturationMoisture(P(1.2)),
                PoreSpaceMonodOxygen(P(1.67), P(0.209), P(4 / 3), P(0.121)),
            )
            cas = dalec_2pool_cascade(
                eltype(x); base_rates_yr = [P(18) / P(10), P(4) / P(100)],
                humification_fraction = P(45) / P(100), input_fractions = [P(4) / P(5), P(1) / P(5)],
                seconds_per_year = P(31557600), modifier = mod,
            )
            c_eq = steady_state_carbon(cas, env, c_in)
            c_step, rh = step_soil_carbon(cas, P(0.8) .* c_eq, env, c_in, P(86400.0))
            return sum(c_step) + P(1.0e7) * rh
        end

        x0 = [290.15, 0.26, 2.1, 1.8e-8]
        g_ad = ForwardDiff.gradient(scalar_pipeline, x0)
        H_ad = ForwardDiff.hessian(scalar_pipeline, x0)

        xb = BigFloat.(x0)
        h = BigFloat(10)^(-12)
        for i in eachindex(x0)
            xp = copy(xb); xp[i] += h
            xm = copy(xb); xm[i] -= h
            df = Float64((scalar_pipeline(xp) - scalar_pipeline(xm)) / (2 * h))
            d2f = Float64((scalar_pipeline(xp) - 2 * scalar_pipeline(xb) + scalar_pipeline(xm)) / (h^2))
            @test isapprox(g_ad[i], df; rtol = 1e-10, atol = 1e-12)
            @test isapprox(H_ad[i, i], d2f; rtol = 1e-8, atol = 1e-10)
        end
    end

    @testset "PNAS Eq. 14 FreezingRampGate, DiffusiveBellMoisture, advection & harmonic T" begin
        params = load_soil_reference_params()
        @test haskey(params, "disordered_kinetics")
        @test haskey(params["temperature"], "pnas_freezing_gate")
        @test haskey(params["moisture"], "climaland_diffusive_bell")
        @test haskey(params["moisture"], "moyano_cubic_wfps")

        @test_throws ArgumentError FreezingRampGate(278.15, 273.15, 0.05)
        @test_throws ArgumentError FreezingRampGate(273.15, 278.15, -0.01)
        @test_throws ArgumentError FreezingRampGate(273.15, 278.15, 1.05)
        @test_throws ArgumentError DiffusiveBellMoisture(-0.1, 1.67, 0.2095, 4 / 3, 0.00298)
        @test_throws MethodError pnas_freezing_gate(Int)

        for FT in (Float32, Float64, BigFloat)
            rtol = FT === Float32 ? 1.0f-5 : (FT === Float64 ? 1.0e-12 : BigFloat(10)^(-30))
            gate = pnas_freezing_gate(FT)
            fl = exp(FT(-33) / FT(10))
            @test @inferred(temperature_scalar(gate, FT(260))) ≈ fl rtol = rtol
            @test @inferred(temperature_scalar(gate, FT(27315) / FT(100))) ≈ fl rtol = rtol
            # Ramp crosses floor at 273.15 + 5 * exp(-3.3) ≈ 273.3344 K; at 275.65 K (2.5 C) exact 0.5:
            @test @inferred(temperature_scalar(gate, FT(27565) / FT(100))) ≈ inv(FT(2)) rtol = rtol
            @test @inferred(temperature_scalar(gate, FT(27815) / FT(100))) == one(FT)
            @test @inferred(temperature_scalar(gate, FT(295))) == one(FT)
            @test isnan(temperature_scalar(gate, zero(FT)))
            @test isnan(temperature_scalar(gate, -FT(5)))

            if FT !== BigFloat
                @test iszero(ForwardDiff.derivative(t -> temperature_scalar(gate, t), FT(270)))
                @test isapprox(ForwardDiff.derivative(t -> temperature_scalar(gate, t), FT(276)), inv(FT(5)); rtol = rtol)
                @test iszero(ForwardDiff.derivative(t -> temperature_scalar(gate, t), FT(285)))
            end

            gated_arr = GatedTempScalar(
                ArrheniusTempScalar(FT(55000), FT(28315) / FT(100), FT(8314462618) / FT(1000000000)),
                gate,
            )
            @test temperature_scalar(gated_arr, FT(28315) / FT(100)) ≈ one(FT) rtol = rtol
            @test temperature_scalar(gated_arr, FT(270)) ≈
                  fl * exp((FT(55000) / (FT(8314462618) / FT(1000000000))) * (inv(FT(28315) / FT(100)) - inv(FT(270)))) rtol = rtol

            # PNAS advection factor
            @test iszero(pnas_advection_factor(FT(270), one(FT)))
            @test iszero(pnas_advection_factor(FT(27315) / FT(100), one(FT)))
            @test pnas_advection_factor(FT(28315) / FT(100), one(FT)) ≈ one(FT) rtol = rtol
            @test pnas_advection_factor(FT(29315) / FT(100), one(FT)) ≈ FT(13) / FT(10) rtol = rtol
            @test iszero(pnas_advection_factor(FT(290), -FT(1)))

            # DiffusiveBellMoisture endpoints, smooth peak == 1, & AD
            bell = DiffusiveBellMoisture(; theta_half = FT(2) / FT(10))
            env_dry0 = SoilEnvironment(;
                t_soil = FT(290), theta_liq = zero(FT), theta_sat = FT(45) / FT(100),
                theta_fc = FT(30) / FT(100), theta_wilt = FT(9) / FT(100), psi_mpa = -FT(2),
            )
            env_sat1 = SoilEnvironment(;
                t_soil = FT(290), theta_liq = FT(45) / FT(100), theta_sat = FT(45) / FT(100),
                theta_fc = FT(30) / FT(100), theta_wilt = FT(9) / FT(100), psi_mpa = -FT(1) / FT(500),
            )
            @test iszero(moisture_scalar(bell, env_dry0))
            @test iszero(moisture_scalar(bell, env_sat1))
            grid_vals = [
                moisture_scalar(
                    bell,
                    SoilEnvironment(;
                        t_soil = FT(290), theta_liq = FT(k) * FT(45) / FT(100000),
                        theta_sat = FT(45) / FT(100), theta_fc = FT(30) / FT(100),
                        theta_wilt = FT(9) / FT(100), psi_mpa = -FT(5) / FT(100),
                    ),
                ) for k in 1:999
            ]
            @test isapprox(maximum(grid_vals), one(FT); atol = FT === Float32 ? 2.0f-4 : FT(2e-5))
        end

        # DiffusiveBellMoisture 1st & 2nd ForwardDiff derivatives vs BigFloat central differences
        bell_ad(x) = begin
            P = SoilBiogeochemistry.primal_float_type(eltype(x))
            m = DiffusiveBellMoisture(x[3], P(167) / P(100), P(2095) / P(10000), P(4) / P(3), P(298) / P(100000))
            e = SoilEnvironment(;
                t_soil = P(290), theta_liq = x[1], theta_sat = x[2],
                theta_fc = P(30) / P(100), theta_wilt = P(9) / P(100), psi_mpa = -P(5) / P(100),
            )
            moisture_scalar(m, e)
        end
        x_bell = [0.22, 0.46, 0.19]
        g_bell = ForwardDiff.gradient(bell_ad, x_bell)
        H_bell = ForwardDiff.hessian(bell_ad, x_bell)
        xb = BigFloat.(x_bell)
        hb = BigFloat(10)^(-12)
        for i in eachindex(x_bell)
            xp = copy(xb); xp[i] += hb
            xm = copy(xb); xm[i] -= hb
            @test isapprox(g_bell[i], Float64((bell_ad(xp) - bell_ad(xm)) / (2 * hb)); rtol = 1e-9)
            @test isapprox(H_bell[i, i], Float64((bell_ad(xp) - 2 * bell_ad(xb) + bell_ad(xm)) / (hb^2)); rtol = 1e-7)
        end

        # harmonic_soil_temperatures: exact attenuation/lag, OffsetArrays, and constant-T AD safety!
        zc_off = OffsetArray([0.0, 2.0], 0:1)
        t_const_off = OffsetArray(fill(285.15, 12), -5:6)
        ts_const = harmonic_soil_temperatures(t_const_off, zc_off; damping_depth = 2.0)
        @test axes(ts_const) == (0:1, -5:6)
        @test all(x -> isapprox(x, 285.15; atol = 1e-13), ts_const)
        # Constant T_air (zero seasonal amplitude a1 == b1 == 0) must have finite non-NaN gradient & Hessian!
        g_harm0 = ForwardDiff.gradient(v -> sum(harmonic_soil_temperatures(v, [0.1, 1.0]; damping_depth = 2.0)), fill(285.15, 12))
        H_harm0 = ForwardDiff.hessian(v -> sum(harmonic_soil_temperatures(v, [0.1, 1.0]; damping_depth = 2.0)), fill(285.15, 12))
        @test all(isfinite, g_harm0) && all(isfinite, H_harm0)

        t_wave = [283.15 + 10.0 * cos(2pi * ((m - 0.5) / 12)) for m in 1:12]
        ts_wave = harmonic_soil_temperatures(t_wave, [0.0, 2.0]; damping_depth = 2.0)
        amp_0 = (maximum(ts_wave[1, :]) - minimum(ts_wave[1, :])) / 2
        amp_2 = (maximum(ts_wave[2, :]) - minimum(ts_wave[2, :])) / 2
        @test isapprox(amp_2 / amp_0, exp(-1.0); rtol = 0.03)
    end

    @testset "PNAS N=28 DisorderedKinetics 0D + 1D vertical column, Koven exp(-z/z_tau) & exact_step" begin
        sec_yr = 31557600.0
        lam_s = LAMBDA_C14 / sec_yr

        # 1. PNAS 0D preset (N = 28, mu_Ea = 55, sigma_Ea = 5, T_ref = 283.15, Eq. 14 gate)
        dk_pnas = pnas_dk_model()
        @test ncompartments(dk_pnas) == 28
        m_pnas = pnas_disordered_soil_model(Float64; seconds_per_year = sec_yr)
        env_10c = SoilEnvironment(;
            t_soil = 283.15, theta_liq = 0.28, theta_sat = 0.45,
            theta_fc = 0.30, theta_wilt = 0.09, psi_mpa = -0.04,
        )
        # At 283.15 K (10 C > 5 C), Eq. 14 gate == 1.0 and N=28 Gauss-Hermite matches analytic MGF!
        @test isapprox(
            steady_age_amplification(m_pnas, env_10c),
            age_amplification_analytic(dk_pnas, 283.15);
            rtol = 1.0e-9,
        )
        @test isapprox(steady_age_amplification(m_pnas, env_10c), exp((5.0 / (R_GAS * 283.15))^2); rtol = 1.0e-9)

        # At 268.15 K (-5 C), Eq. 14 gate reduces rates by exp(-3.3), scaling tau by exp(+3.3) while preserving isothermal a_bar/tau!
        env_m5c = SoilEnvironment(;
            t_soil = 268.15, theta_liq = 0.15, theta_ice = 0.15, theta_sat = 0.45,
            theta_fc = 0.30, theta_wilt = 0.09, psi_mpa = -0.10,
        )
        m_pnas_nogate = DisorderedSoilModel(dk_pnas; seconds_per_year = sec_yr)
        @test isapprox(
            steady_transit_time(m_pnas, env_m5c; seconds_per_unit = sec_yr),
            exp(3.3) * steady_transit_time(m_pnas_nogate, env_m5c; seconds_per_unit = sec_yr);
            rtol = 1.0e-11,
        )
        @test isapprox(
            steady_age_amplification(m_pnas, env_m5c),
            steady_age_amplification(m_pnas_nogate, env_m5c);
            rtol = 1.0e-10,
        )

        # 2. Round-trip bridge with DisorderedKinetics.AdvectiveLayeredModel & LayeredModel
        dz_pnas = vcat(fill(0.10, 10), fill(0.25, 4))
        w_pnas = surface_and_root_input_weights(dz_pnas; root_fraction = 0.25, root_efolding = 0.25)
        @test isapprox(sum(w_pnas), 1.0; atol = 1.0e-15)
        @test w_pnas ≈ surface_flux_input_profile(dz_pnas; root_fraction = 0.25, root_efolding = 0.25) rtol = 1e-13

        # Reject wrapping LayeredModel in 0D DisorderedSoilModel with helpful ArgumentError
        dk_lay_pure = LayeredModel(dk_pnas; dz = dz_pnas, D = 3.1232e-4, input_profile = w_pnas)
        @test_throws ArgumentError DisorderedSoilModel(dk_lay_pure)

        dk_adv_col = AdvectiveLayeredModel(
            dk_pnas; dz = dz_pnas, D = 3.1232055166201125e-4, v = 0.12979520793176383e-3, input_profile = w_pnas,
        )
        sbgc_col = VerticalSoilColumn(
            dk_adv_col;
            temperature_gate = pnas_freezing_gate(Float64),
            seconds_per_year = sec_yr,
        )
        t_prof = [286.15 - 1.5 * (z / 2.0) for z in sbgc_col.zc]
        envs_prof = [
            SoilEnvironment(;
                t_soil = t_prof[l], theta_liq = 0.28, theta_sat = 0.45,
                theta_fc = 0.30, theta_wilt = 0.09, psi_mpa = -0.04,
            ) for l in eachindex(t_prof)
        ]
        diag_col = column_profile_diagnostics(
            sbgc_col, envs_prof, 0.30 / sec_yr;
            lambda_decay = lam_s, seconds_per_unit = sec_yr,
        )
        @test diag_col.layer_mean_age ≈ layer_mean_age(dk_adv_col, t_prof) rtol = 1e-11
        @test diag_col.bulk_f14c ≈ layer_fraction_modern(dk_adv_col, t_prof) rtol = 1e-11
        @test isapprox(sum(diag_col.layer_respiration), 0.30; rtol = 1e-12)
        @test isapprox(diag_col.top1m_stock + diag_col.sub1m_stock, diag_col.total_stock; rtol = 1e-13)

        # Round-trip back to DisorderedKinetics.AdvectiveLayeredModel & LayeredModel
        dk_back = to_disordered_kinetics_column(sbgc_col, envs_prof; seconds_per_year = sec_yr)
        @test dk_back isa AdvectiveLayeredModel
        @test layer_mean_age(dk_back, t_prof) ≈ diag_col.layer_mean_age rtol = 1e-11
        sbgc_diff_only = VerticalSoilColumn(dk_lay_pure; seconds_per_year = sec_yr)
        @test to_disordered_kinetics_column(sbgc_diff_only, envs_prof; seconds_per_year = sec_yr) isa LayeredModel

        # 3. Verify decoupled Tridiagonal fast path vs dense (-column_operator) \ rhs (incl. mix_mask & depth_efolding)
        mix_partial = [isodd(p) for p in 1:28]
        col_masked = VerticalSoilColumn(;
            base = m_pnas,
            dz = dz_pnas,
            diffusivity = 3.0e-4 / sec_yr,
            advection = 1.5e-4 / sec_yr,
            input_weights = w_pnas,
            mix_mask = mix_partial,
            depth_efolding = 0.65,
        )
        c_tri = steady_state_column(col_masked, envs_prof, 0.25 / sec_yr; advection_scale = 0.8)
        M_dense = column_operator(col_masked, envs_prof; advection_scale = 0.8)
        u_vec = pool_input_fractions(m_pnas)
        rhs_dense = [(0.25 / sec_yr) * w_pnas[l] * u_vec[p] for l in 1:14 for p in 1:28]
        c_dense = reshape((-M_dense) \ rhs_dense, 28, 14)
        @test isapprox(c_tri, c_dense; rtol = 1.0e-12)
        @test isapprox(soil_respiration(col_masked, c_tri, envs_prof), 0.25 / sec_yr; rtol = 1.0e-12)
        @test length(column_peclet_numbers(col_masked; advection_scale = 0.8)) == 13

        # 4. Emergent kinetic selection with depth (DK without exp(-z/z_tau)) vs CLM6/CENTURY with Koven exp(-z/z_tau)
        iso_envs_14 = fill(env_10c, 14)
        pnas_col = pnas_vertical_soil_column(Float64; seconds_per_year = sec_yr)
        d_iso = column_profile_diagnostics(
            pnas_col, iso_envs_14, 0.30 / sec_yr;
            lambda_decay = lam_s, seconds_per_unit = sec_yr,
        )
        # Isothermal column stock is invariant to transport (equals 0D stock):
        @test isapprox(d_iso.total_stock, sum(steady_state_carbon(m_pnas, env_10c, 0.30 / sec_yr)); rtol = 1e-12)
        # Kinetic selection during downward transport: in deep soil (layers 8..14), R(z)/C(z) decreases,
        # surviving E_a(z) increases, and respired Delta14C is enriched above bulk Delta14C while declining with depth!
        @test d_iso.specific_respiration[14] < 0.25 * d_iso.specific_respiration[1]
        @test issorted(d_iso.mean_ea_stock[8:14])
        @test issorted(d_iso.mean_ea_respired[8:14])
        @test all(d_iso.mean_ea_respired .< d_iso.mean_ea_stock)
        @test all(d_iso.respired_delta14c .> d_iso.bulk_delta14c)
        @test d_iso.respired_delta14c[13] < d_iso.respired_delta14c[2] - 80.0

        # Compare discrete CENTURY cascade column WITH vs WITHOUT Koven exp(-z / 0.5)
        cent_base = century_3pool_cascade(
            Float64; sand = 0.55, clay = 0.18, base_rates_yr = [7.3, 0.2, 0.0045],
            input_fractions = [0.6, 0.4, 0.0], seconds_per_year = sec_yr,
            modifier = MultiplicativeModifier(Q10TempScalar(1.5, 298.15, 273.15, 1.5)),
        )
        cent_no_z = VerticalSoilColumn(;
            base = cent_base, dz = dz_pnas, diffusivity = 3.1232e-4 / sec_yr,
            advection = 1.3e-4 / sec_yr, input_weights = w_pnas,
        )
        cent_koven_z = VerticalSoilColumn(;
            base = cent_base, dz = dz_pnas, diffusivity = 3.1232e-4 / sec_yr,
            advection = 1.3e-4 / sec_yr, input_weights = w_pnas, depth_efolding = 0.5,
        )
        @test all(isone, layer_depth_factors(cent_no_z))
        @test layer_depth_factors(cent_koven_z) ≈ exp.(-cent_koven_z.zc ./ 0.5)
        d_cent_noz = column_profile_diagnostics(
            cent_no_z, iso_envs_14, 0.30 / sec_yr; lambda_decay = lam_s, seconds_per_unit = sec_yr,
        )
        d_cent_kov = column_profile_diagnostics(
            cent_koven_z, iso_envs_14, 0.30 / sec_yr; lambda_decay = lam_s, seconds_per_unit = sec_yr,
        )
        # Shared Q10 cascade has depth-uniform effective activation energy E_a(z) even with Koven r_z(z),
        # while Koven r_z(z) inflates subsoil stock and depletes deep bulk Delta14C artificially:
        @test isapprox(d_cent_noz.mean_ea_stock[1], d_cent_noz.mean_ea_stock[14]; rtol = 1e-10)
        @test isapprox(d_cent_kov.mean_ea_stock[1], d_cent_kov.mean_ea_stock[14]; rtol = 1e-10)
        @test d_cent_kov.sub1m_stock > 2.5 * d_cent_noz.sub1m_stock
        @test d_cent_kov.bulk_delta14c[13] < d_cent_noz.bulk_delta14c[13] - 100.0

        # 5. Floquet periodic_steady_state_column (both diagonal-DK & cascade) + exact_step_soil_column
        dz_6 = [0.10, 0.20, 0.30, 0.40, 0.50, 0.50]
        pnas_col6 = pnas_vertical_soil_column(Float64; dz = dz_6, n_nodes = 16, seconds_per_year = sec_yr)
        cent_col6 = VerticalSoilColumn(;
            base = cent_base, dz = dz_6, diffusivity = 3.0e-4 / sec_yr,
            advection = 1.2e-4 / sec_yr, input_weights = surface_and_root_input_weights(dz_6),
            depth_efolding = 0.5,
        )
        t_air_12 = [285.15 + 9.0 * sin(2pi * (m - 0.5) / 12) for m in 1:12]
        ts_6x12 = harmonic_soil_temperatures(t_air_12, pnas_col6.zc; damping_depth = 2.0)
        envs_6x12 = [
            SoilEnvironment(;
                t_soil = ts_6x12[l, m],
                t_air = t_air_12[m],
                theta_liq = 0.24 - 0.08 * sin(2pi * (m - 0.5) / 12) * exp(-pnas_col6.zc[l] / 0.5),
                theta_sat = 0.45, theta_fc = 0.30, theta_wilt = 0.09, psi_mpa = -0.05,
            ) for l in 1:6, m in 1:12
        ]
        lits_12 = [(0.30 / sec_yr) * (1.0 + 0.25 * cos(2pi * m / 12)) for m in 1:12]
        dts_12 = fill(sec_yr / 12, 12)
        adv_s_12 = [pnas_advection_factor(t_air_12[m], 1.0 + 0.5 * cos(2pi * m / 12)) for m in 1:12]

        for col_test in (pnas_col6, cent_col6)
            c_per = periodic_steady_state_column(
                col_test, envs_6x12, lits_12, dts_12; advection_scales = adv_s_12,
            )
            c_walk = copy(c_per)
            for m in 1:12
                c_walk, _ = step_soil_column(
                    col_test, c_walk, @view(envs_6x12[:, m]), lits_12[m], dts_12[m];
                    advection_scale = adv_s_12[m],
                )
            end
            @test isapprox(c_walk, c_per; rtol = 1.0e-11)

            # exact_step_soil_column: stationary equilibrium invariance, mass balance across 1 hr and 2000 yr, OffsetArray
            envs_m1 = collect(@view envs_6x12[:, 1])
            c_eq6 = steady_state_column(col_test, envs_m1, lits_12[1]; advection_scale = adv_s_12[1])
            c_ex1, rh_ex1 = exact_step_soil_column(
                col_test, c_eq6, envs_m1, lits_12[1], 3600.0; advection_scale = adv_s_12[1],
            )
            @test isapprox(c_ex1, c_eq6; rtol = 1.0e-12)
            @test isapprox(rh_ex1, lits_12[1]; rtol = 1.0e-11)

            c_off6 = OffsetArray(0.6 .* c_eq6, 0:(size(c_eq6, 1) - 1), -2:3)
            dt_long = 2000.0 * sec_yr
            c_ex_long, rh_ex_long = exact_step_soil_column(
                col_test, c_off6, envs_m1, lits_12[1], dt_long; advection_scale = adv_s_12[1],
            )
            @test axes(c_ex_long) == axes(c_off6)
            @test isapprox(sum(c_ex_long) - sum(c_off6), (lits_12[1] - rh_ex_long) * dt_long; rtol = 1.0e-11)
        end

        # Float32, BigFloat & ForwardDiff.Dual precision preservation on pnas_vertical_soil_column
        for P in (Float32, BigFloat)
            sec_p = P(31557600)
            dz_p = P[P(2) / P(10), P(8) / P(10), one(P)]
            col_p = pnas_vertical_soil_column(
                P; dz = dz_p, n_nodes = 12,
                moisture = DiffusiveBellMoisture(; theta_half = P(2) / P(10)),
                seconds_per_year = sec_p,
            )
            envs_p = [
                SoilEnvironment(;
                    t_soil = P(285) - P(l), theta_liq = P(26) / P(100), theta_sat = P(45) / P(100),
                    theta_fc = P(30) / P(100), theta_wilt = P(9) / P(100), psi_mpa = -P(5) / P(100),
                ) for l in 1:3
            ]
            lit_p = P(3) / (P(10) * sec_p)
            ceq_p = steady_state_column(col_p, envs_p, lit_p)
            @test eltype(ceq_p) === P
            c1_p, rh1_p = exact_step_soil_column(col_p, ceq_p, envs_p, lit_p, P(86400))
            @test eltype(c1_p) === P && typeof(rh1_p) === P
            diag_p = column_profile_diagnostics(
                col_p, envs_p, lit_p; lambda_decay = P(LAMBDA_C14) / sec_p, seconds_per_unit = sec_p,
            )
            @test eltype(diag_p.soc_density) === P && typeof(diag_p.age_amplification) === P
        end

        # ForwardDiff through 1D DK column wrt depth_efolding and warming increment
        col_f64 = pnas_vertical_soil_column(Float64; dz = [0.2, 0.8, 1.0], n_nodes = 12, seconds_per_year = sec_yr)
        d_warm_col = ForwardDiff.derivative(dT -> begin
            ep = [
                SoilEnvironment(;
                    t_soil = 285.15 + dT, theta_liq = 0.26, theta_sat = 0.45,
                    theta_fc = 0.30, theta_wilt = 0.09, psi_mpa = -0.05,
                ) for _ in 1:3
            ]
            c0_d = fill(0.1, 12, 3)
            exact_step_soil_column(col_f64, c0_d, ep, 0.30 / sec_yr, 365.25 * 86400.0)[2]
        end, 0.0)
        @test isfinite(d_warm_col) && d_warm_col > 0.0

        # Edge cases: DiffusiveBellMoisture AD wrt theta_ice/theta_sat, 1-layer & multi-layer k==0 exact_step & zero-litter periodic_steady_state
        bell_m = DiffusiveBellMoisture()
        d_ice = ForwardDiff.derivative(ti -> moisture_scalar(
            bell_m,
            SoilEnvironment(; t_soil = 285.0, theta_liq = 0.22, theta_ice = ti, theta_sat = 0.45, theta_fc = 0.30, theta_wilt = 0.09, psi_mpa = -0.05),
        ), 0.05)
        @test isfinite(d_ice)
        zero_rate_mod = MultiplicativeModifier(ConstantTempScalar(0.0))
        inert_base = CompartmentalCascade(reshape([-1.0], 1, 1), [0.1 / sec_yr], [1.0], zero_rate_mod, [:inert])
        col_1lay_zero = VerticalSoilColumn(; base = inert_base, dz = [1.0], diffusivity = 0.0, input_weights = [1.0])
        c_1z, rh_1z = exact_step_soil_column(col_1lay_zero, reshape([2.5], 1, 1), [env_10c], 0.30 / sec_yr, 86400.0)
        @test isapprox(c_1z[1, 1], 2.5 + (0.30 / sec_yr) * 86400.0; rtol = 1e-13)
        @test isapprox(rh_1z, 0.0; atol = 1e-18)
        @test all(iszero, periodic_steady_state_column(col_1lay_zero, reshape([env_10c], 1, 1), [0.0], 86400.0))

        # Regression 1: Non-mutating step_soil_carbon forwards depth_factor, and non-diagonal zero-litter k=0 steady_state_column returns zeros
        c_df_cas, rh_df_cas = step_soil_carbon(cent_base, [1.0, 2.0, 3.0], env_10c, 0.20 / sec_yr, 86400.0; depth_factor = 0.4)
        c_df_mut = similar(c_df_cas)
        _, rh_df_mut = step_soil_carbon!(c_df_mut, cent_base, [1.0, 2.0, 3.0], env_10c, 0.20 / sec_yr, 86400.0; depth_factor = 0.4)
        @test c_df_cas == c_df_mut && rh_df_cas == rh_df_mut
        c_df_dk, rh_df_dk = step_soil_carbon(m_pnas, fill(0.1, 28), env_10c, 0.20 / sec_yr, 86400.0; depth_factor = 0.4)
        c_df_dkm = similar(c_df_dk)
        _, rh_df_dkm = step_soil_carbon!(c_df_dkm, m_pnas, fill(0.1, 28), env_10c, 0.20 / sec_yr, 86400.0; depth_factor = 0.4)
        @test c_df_dk == c_df_dkm && rh_df_dk == rh_df_dkm
        cent_inert = century_3pool_cascade(
            Float64; sand = 0.5, clay = 0.2, base_rates_yr = [7.3, 0.2, 0.0045],
            input_fractions = [0.6, 0.4, 0.0], seconds_per_year = sec_yr, modifier = zero_rate_mod,
        )
        col_inert_cas = VerticalSoilColumn(; base = cent_inert, dz = [0.5, 0.5], diffusivity = 0.0, advection = 0.0, input_weights = [0.5, 0.5])
        @test all(iszero, steady_state_column(col_inert_cas, fill(env_10c, 2), 0.0))

        # Regression 2: Rate-weighted seasonal E_a(z) does NOT dilute Q10 cascades toward zero when summer f_W == 0
        clm_dry_base = DisorderedSoilModel(
            CLM5Model(; vintage = :ctsm6, ξ = Q10Xi(1.5; Tref = 298.15));
            moisture = LogMatricPotentialMoisture(-2.5, -0.002),
            seconds_per_year = sec_yr,
        )
        col_clm_dry = VerticalSoilColumn(;
            base = clm_dry_base, dz = [0.1, 0.9, 1.0], diffusivity = 3.0e-4 / sec_yr,
            advection = 1.0e-4 / sec_yr, input_weights = [0.5, 0.4, 0.1], depth_efolding = 0.5,
        )
        envs_dry_cyc = [
            SoilEnvironment(;
                t_soil = 286.15, theta_liq = (l == 1 && m in 6:9) ? 0.05 : 0.28,
                theta_sat = 0.45, theta_fc = 0.30, theta_wilt = 0.09,
                psi_mpa = (l == 1 && m in 6:9) ? -3.0 : -0.05,
            ) for l in 1:3, m in 1:12
        ]
        diag_clm_dry = column_profile_diagnostics(
            col_clm_dry, envs_dry_cyc, 0.30 / sec_yr;
            lambda_decay = lam_s, seconds_per_unit = sec_yr,
        )
        expected_ea_q15 = (R_GAS * 286.15^2) * (log(1.5) / 10.0)
        @test isapprox(diag_clm_dry.mean_ea_stock[1], expected_ea_q15; rtol = 1e-4)
        @test isapprox(diag_clm_dry.mean_ea_stock[3], expected_ea_q15; rtol = 1e-4)
        @test abs(diag_clm_dry.mean_ea_stock[3] - diag_clm_dry.mean_ea_stock[1]) < 1.0e-3

        # Regression 3: to_disordered_kinetics_model & to_disordered_kinetics_column preserve Eq. 14 gate & moisture at sub-5 C
        m_pnas_bell = pnas_disordered_soil_model(Float64; moisture = DiffusiveBellMoisture(), seconds_per_year = sec_yr)
        t_sub5 = [270.15 - 0.5 * (z / 2.0) for z in pnas_col.zc]
        envs_sub5_unif = [
            SoilEnvironment(;
                t_soil = t_sub5[l], theta_liq = 0.12, theta_sat = 0.45,
                theta_fc = 0.30, theta_wilt = 0.09, psi_mpa = -0.30,
            ) for l in eachindex(t_sub5)
        ]
        dk_mod_sub5 = to_disordered_kinetics_model(m_pnas_bell, envs_sub5_unif[1]; seconds_per_year = sec_yr)
        @test isapprox(mean_age(dk_mod_sub5, t_sub5[1]), steady_mean_age(m_pnas_bell, envs_sub5_unif[1]; seconds_per_unit = sec_yr); rtol = 1e-12)
        @test isapprox(fraction_modern(dk_mod_sub5, t_sub5[1]), steady_radiocarbon_modern(m_pnas_bell, envs_sub5_unif[1], lam_s); rtol = 1e-12)

        col_pnas_bell = pnas_vertical_soil_column(Float64; moisture = DiffusiveBellMoisture(), seconds_per_year = sec_yr)
        diag_sub5 = column_profile_diagnostics(
            col_pnas_bell, envs_sub5_unif, 0.30 / sec_yr;
            lambda_decay = lam_s, seconds_per_unit = sec_yr,
        )
        dk_col_sub5 = to_disordered_kinetics_column(col_pnas_bell, envs_sub5_unif; seconds_per_year = sec_yr)
        @test isapprox(layer_mean_age(dk_col_sub5, t_sub5), diag_sub5.layer_mean_age; rtol = 1e-7)
        @test isapprox(layer_fraction_modern(dk_col_sub5, t_sub5), diag_sub5.bulk_f14c; rtol = 1e-10)

        envs_sub5_nonunif = [
            SoilEnvironment(;
                t_soil = t_sub5[l], theta_liq = 0.10 + 0.01 * l, theta_sat = 0.45,
                theta_fc = 0.30, theta_wilt = 0.09, psi_mpa = -0.30,
            ) for l in eachindex(t_sub5)
        ]
        @test_throws ArgumentError to_disordered_kinetics_column(col_pnas_bell, envs_sub5_nonunif; seconds_per_year = sec_yr)

        # Regression 4: ForwardDiff 1st & 2nd derivatives wrt ALL 8 PNAS kinetic/transport/root/depth parameters vs BigFloat
        function pnas_col_objective(theta)
            mu_e, sig_e, tau_r, d_cm2, v_mm, r_frac, r_ef, z_t = theta
            P_t = SoilBiogeochemistry.primal_float_type(eltype(theta))
            sec_t = P_t(31557600)
            dz_t = P_t[P_t(2) / P_t(10), P_t(8) / P_t(10), one(P_t)]
            col_t = pnas_vertical_soil_column(
                P_t;
                dz = dz_t, mu_ea = mu_e, sigma_ea = sig_e, tau_ref = tau_r,
                n_nodes = 12, d_cm2_yr = d_cm2, v_mm_yr = v_mm,
                root_fraction = r_frac, root_efolding = r_ef, depth_efolding = z_t,
                seconds_per_year = sec_t,
            )
            envs_t = [
                SoilEnvironment(;
                    t_soil = P_t(285) - P_t(l), theta_liq = P_t(28) / P_t(100),
                    theta_sat = P_t(45) / P_t(100), theta_fc = P_t(30) / P_t(100),
                    theta_wilt = P_t(9) / P_t(100), psi_mpa = -P_t(5) / P_t(100),
                ) for l in 1:3
            ]
            dg_t = column_profile_diagnostics(
                col_t, envs_t, P_t(3) / (P_t(10) * sec_t);
                lambda_decay = (P_t(12096809) / P_t(100000000000)) / sec_t,
                seconds_per_unit = sec_t,
            )
            return dg_t.sub1m_stock + P_t(1) / P_t(10) * dg_t.age_amplification + dg_t.mean_ea_stock[3]
        end
        th0 = [55.0, 5.0, 11.5, 3.1, 0.14, 0.25, 0.25, 0.6]
        g_pnas = ForwardDiff.gradient(pnas_col_objective, th0)
        H_pnas = ForwardDiff.hessian(pnas_col_objective, th0)
        setprecision(BigFloat, 256) do
            th_b = BigFloat[
                BigFloat(55), BigFloat(5), BigFloat(23) / BigFloat(2),
                BigFloat(31) / BigFloat(10), BigFloat(14) / BigFloat(100),
                BigFloat(1) / BigFloat(4), BigFloat(1) / BigFloat(4), BigFloat(6) / BigFloat(10),
            ]
            hb_p = BigFloat(10) ^ (-12)
            for i in eachindex(th0)
                tp = copy(th_b); tp[i] += hb_p
                tm = copy(th_b); tm[i] -= hb_p
                df_b = Float64((pnas_col_objective(tp) - pnas_col_objective(tm)) / (2 * hb_p))
                d2f_b = Float64((pnas_col_objective(tp) - 2 * pnas_col_objective(th_b) + pnas_col_objective(tm)) / (hb_p^2))
                @test isapprox(g_pnas[i], df_b; rtol = 1e-9, atol = 1e-11)
                @test isapprox(H_pnas[i, i], d2f_b; rtol = 1e-7, atol = 1e-9)
            end

            # Full 256-bit BigFloat Gauss-Hermite accuracy check (N = 60 => rel err < 1e-35)
            sec_b = BigFloat(31557600)
            m_b60 = pnas_disordered_soil_model(BigFloat; n_nodes = 60, seconds_per_year = sec_b)
            env_b10 = SoilEnvironment(;
                t_soil = BigFloat(28315) / BigFloat(100), theta_liq = BigFloat(3) / BigFloat(10),
                theta_sat = BigFloat(45) / BigFloat(100), theta_fc = BigFloat(3) / BigFloat(10),
                theta_wilt = BigFloat(1) / BigFloat(10), psi_mpa = -BigFloat(5) / BigFloat(100),
            )
            r_b = BigFloat(8314462618) / BigFloat(1000000000000)
            amp_exact_b = exp((BigFloat(5) / (r_b * (BigFloat(28315) / BigFloat(100))))^2)
            @test abs(steady_age_amplification(m_b60, env_b10) - amp_exact_b) / amp_exact_b < BigFloat(10)^(-35)
        end

        # Regression 5: Pure-advection (D == 0, Pe == Inf) downward (v > 0) and upward (v < 0) conservation & AD
        for v_dir in (1.0e-3 / sec_yr, -1.0e-3 / sec_yr)
            col_pe_inf = VerticalSoilColumn(;
                base = m_pnas, dz = [0.1, 0.2, 0.3, 0.4], diffusivity = 0.0,
                advection = v_dir, input_weights = [0.4, 0.3, 0.2, 0.1],
            )
            @test all(isinf, column_peclet_numbers(col_pe_inf))
            envs_4 = fill(env_10c, 4)
            c_pe_ss = steady_state_column(col_pe_inf, envs_4, 0.30 / sec_yr)
            @test isapprox(soil_respiration(col_pe_inf, c_pe_ss, envs_4), 0.30 / sec_yr; rtol = 1e-12)
            d_pe_ad = ForwardDiff.derivative(
                sv -> steady_state_column(col_pe_inf, [
                    SoilEnvironment(;
                        t_soil = 286.15 - l, theta_liq = 0.28, theta_sat = 0.45,
                        theta_fc = 0.30, theta_wilt = 0.09, psi_mpa = -0.04,
                    ) for l in 1:4
                ], 0.30 / sec_yr; advection_scale = sv)[4, 4],
                1.0,
            )
            @test isfinite(d_pe_ad)
        end
    end

    @testset "Exact phi_1 integration, RothC self-recycling, PNAS presets & robustness" begin
        sec_yr = 31557600.0
        dt_mo = sec_yr / 12.0
        lam_s = LAMBDA_C14 / sec_yr
        params = load_soil_reference_params()
        env_ref = SoilEnvironment(;
            t_soil = 283.15, t_air = 283.15, theta_liq = 0.28, theta_sat = 0.45,
            theta_fc = 0.32, theta_wilt = 0.10, psi_mpa = -0.05, o2_scalar = 1.0,
        )
        const_mod = MultiplicativeModifier(ConstantTempScalar(1.0))

        # 1. Exact phi_1 constant-input exponential integration matches steady_state_carbon & block expm
        ep = params["cascades"]["e3sm_ctc_8pool"]
        A_e3sm = Matrix{Float64}(-1.0 * I, 8, 8)
        A_e3sm[5, 1] = 1.0 - Float64(ep["rf_l1s1"])
        A_e3sm[6, 2] = 1.0 - Float64(ep["rf_l2s2"])
        A_e3sm[7, 3] = 1.0 - Float64(ep["rf_l3s3"])
        A_e3sm[2, 4] = Float64(ep["cwd_fcel"])
        A_e3sm[3, 4] = Float64(ep["cwd_flig"])
        A_e3sm[6, 5] = 1.0 - Float64(ep["rf_s1s2"])
        A_e3sm[7, 6] = 1.0 - Float64(ep["rf_s2s3"])
        A_e3sm[8, 7] = 1.0 - Float64(ep["rf_s3s4"])
        k_e3sm = Float64.(ep["base_rates_yr"]) ./ sec_yr
        u_e3sm = Float64.(ep["input_fractions"])
        e3sm = CompartmentalCascade(A_e3sm, k_e3sm, u_e3sm, const_mod, Symbol.(ep["pool_names"]))
        rothc_25 = rothc_4pool_cascade(
            Float64; clay_percent = 25.0, dpm_rpm_ratio = 1.44,
            base_rates_yr = [10.0, 0.3, 0.66, 0.02], seconds_per_year = sec_yr,
            modifier = const_mod,
        )
        clm6_wrap = DisorderedSoilModel(CLM5Model(; vintage = :ctsm6); seconds_per_year = sec_yr)
        pnas_wrap = pnas_disordered_soil_model(Float64; seconds_per_year = sec_yr)

        lit_1 = 1.0 / sec_yr
        for mdl in (e3sm, rothc_25, clm6_wrap, pnas_wrap)
            c_ss = steady_state_carbon(mdl, env_ref, lit_1)
            c_per = periodic_steady_state_carbon(mdl, fill(env_ref, 12), fill(lit_1, 12), dt_mo)
            @test isapprox(c_per, c_ss; rtol = 1.0e-12)
            c_step, rh_step = step_soil_carbon(mdl, c_ss, env_ref, lit_1, dt_mo)
            @test isapprox(c_step, c_ss; rtol = 1.0e-12)
            @test isapprox(rh_step, lit_1; rtol = 1.0e-12)
        end

        # Transient non-equilibrium step matches augmented (n+1)x(n+1) block matrix exponential
        for mdl in (e3sm, rothc_25, clm6_wrap)
            B_m = Matrix(compartmental_operator(mdl, env_ref))
            n_m = size(B_m, 1)
            u_m = collect(pool_input_fractions(mdl))
            aug = zeros(Float64, n_m + 1, n_m + 1)
            aug[1:n_m, 1:n_m] .= B_m .* dt_mo
            aug[1:n_m, n_m + 1] .= (u_m .* lit_1) .* dt_mo
            c0_m = [0.15 * i for i in 1:n_m]
            c_aug = (exp(aug) * vcat(c0_m, 1.0))[1:n_m]
            c_got, rh_got = step_soil_carbon(mdl, c0_m, env_ref, lit_1, dt_mo)
            @test isapprox(c_got, c_aug; rtol = 1.0e-12, atol = 1.0e-14)
            @test isapprox(sum(c_got) - sum(c0_m), (lit_1 - rh_got) * dt_mo; atol = 1.0e-13)
        end

        # 2. periodic_steady_state_column method = :split vs :exact
        single_k1 = CompartmentalCascade(reshape([-1.0], 1, 1), [1.0], [1.0], const_mod)
        single_k0 = CompartmentalCascade(
            reshape([-1.0], 1, 1), [1.0], [1.0], MultiplicativeModifier(ConstantTempScalar(0.0)),
        )
        col_diff2 = VerticalSoilColumn(;
            base = single_k0, dz = [1.0, 1.0], diffusivity = 1.0, input_weights = [1.0, 0.0],
        )
        c_sp, _ = step_soil_column(col_diff2, [1.0 0.0], fill(env_ref, 2), 0.0, 1.0)
        c_ex, _ = exact_step_soil_column(col_diff2, [1.0 0.0], fill(env_ref, 2), 0.0, 1.0)
        @test isapprox(vec(c_sp), [2.0 / 3.0, 1.0 / 3.0]; rtol = 1.0e-14)
        @test isapprox(vec(c_ex), [0.5 * (1.0 + exp(-2.0)), 0.5 * (1.0 - exp(-2.0))]; rtol = 1.0e-13)

        dz_3 = [0.2, 0.6, 1.2]
        col_dk3 = pnas_vertical_soil_column(Float64; dz = dz_3, n_nodes = 8, seconds_per_year = sec_yr)
        col_rc3 = VerticalSoilColumn(;
            base = rothc_25, dz = dz_3, diffusivity = 3.0e-4 / sec_yr,
            advection = 2.0e-4 / sec_yr, input_weights = surface_and_root_input_weights(dz_3),
        )
        @test_throws ArgumentError periodic_steady_state_column(
            col_dk3, fill(env_ref, 3, 2), fill(lit_1, 2), dt_mo; method = :bogus,
        )
        envs_3x4 = [
            SoilEnvironment(;
                t_soil = 283.15 + 6.0 * sin(2pi * m / 4) - 0.5 * l,
                theta_liq = 0.25, theta_sat = 0.45, theta_fc = 0.32, theta_wilt = 0.10, psi_mpa = -0.05,
            ) for l in 1:3, m in 1:4
        ]
        lits_4 = [lit_1 * (1.0 + 0.3 * cos(2pi * m / 4)) for m in 1:4]
        dt_q = sec_yr / 4.0
        for col_t in (col_dk3, col_rc3)
            c_ss_t = steady_state_column(col_t, fill(env_ref, 3), lit_1)
            c_ex_const = periodic_steady_state_column(
                col_t, fill(env_ref, 3, 4), fill(lit_1, 4), dt_q; method = :exact,
            )
            @test isapprox(c_ex_const, c_ss_t; rtol = 1.0e-11)
            c_ex_cyc = periodic_steady_state_column(
                col_t, envs_3x4, lits_4, dt_q; method = :exact,
            )
            c_walk = copy(c_ex_cyc)
            for m in 1:4
                c_walk, _ = exact_step_soil_column(col_t, c_walk, @view(envs_3x4[:, m]), lits_4[m], dt_q)
            end
            @test isapprox(c_walk, c_ex_cyc; rtol = 1.0e-11)
        end

        # 3. RothC microbial & humus self-recycling (JULES 25% clay steady stock == 9.4208056217 kgC m^-2)
        @test all(j -> rothc_25.transfer[j, j] == -1.0, 1:4)
        ret_25 = inv(1.0 + 1.67 * (1.85 + 1.60 * exp(-0.0786 * 25.0)))
        A_unnorm = Matrix{Float64}(-1.0 * I, 4, 4)
        A_unnorm[3, :] .+= 0.46 * ret_25
        A_unnorm[4, :] .+= 0.54 * ret_25
        B_unnorm = A_unnorm * Diagonal([10.0, 0.3, 0.66, 0.02])
        u_rc = [1.44, 1.0, 0.0, 0.0] ./ 2.44
        c_rc_exact = (-B_unnorm) \ u_rc
        c_rc_got = steady_state_carbon(rothc_25, env_ref, 1.0 / sec_yr)
        @test isapprox(c_rc_got, c_rc_exact; rtol = 1.0e-14)
        @test abs(sum(c_rc_got) - 9.4208056217) < 1.0e-10
        hum_resp_frac = soil_respiration(rothc_25, [0.0, 0.0, 0.0, 1.0], env_ref) / (0.02 / sec_yr)
        @test isapprox(hum_resp_frac, 1.0 - ret_25; rtol = 1.0e-14)

        # 4. PNAS parameter presets & bottom_boundary = :free_drainage
        @test haskey(params["disordered_kinetics"], "pnas_2026_illustration")
        @test haskey(params["disordered_kinetics"], "pnas_2026_cru_global_fit")
        @test haskey(params["disordered_kinetics"], "pnas_2026_blodgett_cru_fit")
        @test_throws ArgumentError pnas_dk_model(; preset = :unknown)
        @test_throws ArgumentError pnas_disordered_soil_model(Float64; preset = :unknown)
        @test_throws ArgumentError pnas_vertical_soil_column(Float64; preset = :unknown)

        dk_ill = pnas_dk_model(; preset = :illustration)
        dk_cru = pnas_dk_model(; preset = :cru_global_fit)
        dk_blo = pnas_dk_model(; preset = :blodgett_cru_fit)
        @test dk_ill.dist.σE == 5.0
        @test isapprox(dk_cru.dist.σE, 5.253650685926317; rtol = 1.0e-15)
        @test isapprox(dk_blo.dist.σE, 5.283381381643809; rtol = 1.0e-15)
        @test pnas_dk_model(; preset = :cru_global_fit, sigma_ea = 4.8).dist.σE == 4.8

        m_cru = pnas_disordered_soil_model(Float64; preset = :cru_global_fit, seconds_per_year = sec_yr)
        m_can = pnas_disordered_soil_model(Float64; preset = :canonical, seconds_per_year = sec_yr)
        @test isapprox(sum(steady_state_carbon(m_cru, env_ref, 0.5 / sec_yr)), 70.954; atol = 0.01)
        @test isapprox(sum(steady_state_carbon(m_can, env_ref, 0.5 / sec_yr)), 56.115; atol = 0.01)

        col_blo_closed = pnas_vertical_soil_column(
            Float64; preset = :blodgett_cru_fit, bottom_boundary = :closed, seconds_per_year = sec_yr,
        )
        col_blo_open = pnas_vertical_soil_column(
            Float64; preset = :blodgett_cru_fit, bottom_boundary = :free_drainage, seconds_per_year = sec_yr,
        )
        @test_throws ArgumentError VerticalSoilColumn(;
            base = single_k1, dz = [1.0], diffusivity = 0.0, input_weights = [1.0], bottom_boundary = :invalid,
        )
        @test_throws ArgumentError to_disordered_kinetics_column(col_blo_open, fill(env_ref, 14); seconds_per_year = sec_yr)
        d_closed = column_profile_diagnostics(col_blo_closed, fill(env_ref, 14), 0.30 / sec_yr; lambda_decay = lam_s, seconds_per_unit = sec_yr)
        d_open = column_profile_diagnostics(col_blo_open, fill(env_ref, 14), 0.30 / sec_yr; lambda_decay = lam_s, seconds_per_unit = sec_yr)
        @test iszero(d_closed.bottom_leaching)
        @test d_open.bottom_leaching > 0.0
        @test isapprox(sum(d_open.layer_respiration) + d_open.bottom_leaching, 0.30; rtol = 1.0e-12)
        @test d_open.soc_density[14] < 0.5 * d_closed.soc_density[14]

        # Open-bottom 1-layer and multi-layer step_soil_column! & exact_step_soil_column budgets
        col_1_open = VerticalSoilColumn(;
            base = single_k1, dz = [1.0], diffusivity = 0.0, advection = 0.5,
            input_weights = [1.0], bottom_boundary = :free_drainage,
        )
        c1_ss_open = steady_state_column(col_1_open, [env_ref], 3.0)
        @test isapprox(c1_ss_open[1, 1], 2.0; rtol = 1.0e-14) # 3 / (k=1 + v/dz=0.5) = 2
        c1_ex_o, rh1_ex_o = exact_step_soil_column(col_1_open, c1_ss_open, [env_ref], 3.0, 2.0)
        @test isapprox(c1_ex_o[1, 1], 2.0; rtol = 1.0e-13)
        @test isapprox(rh1_ex_o, 2.0; rtol = 1.0e-13) # Rh = k*C = 2, leaching = 0.5*C = 1
        c1_sp_o, rh1_sp_o = step_soil_column(col_1_open, [4.0;;], [env_ref], 1.5, 0.5)
        leach_1 = 0.5 * c1_sp_o[1, 1]
        @test isapprox(c1_sp_o[1, 1] - 4.0, (1.5 - rh1_sp_o - leach_1) * 0.5; atol = 1.0e-14)
        # Upward flow produces zero bottom leaching
        V_up = vertical_transport_matrix(col_1_open; advection_scale = -1.0)
        @test iszero(V_up[1, 1])

        # 5. Reversing advection donor-rate averaging (diagonal and coupled cascades)
        for base_rev in (
            single_k1,
            CompartmentalCascade([-1.0 0.0; 0.4 -1.0], [1.0, 0.5], [1.0, 0.0], const_mod),
        )
            col_rev = VerticalSoilColumn(;
                base = base_rev, dz = [1.0, 1.0], diffusivity = 0.0,
                advection = 1.0, input_weights = [1.0, 0.0],
            )
            E_rev = fill(env_ref, 2, 2)
            s_rev = [1.0, -1.0]
            prof_rev = column_profile_diagnostics(col_rev, E_rev, 1.0; advection_scales = s_rev)
            B_avg = 0.5 * (column_operator(col_rev, E_rev[:, 1]; advection_scale = 1.0) +
                           column_operator(col_rev, E_rev[:, 2]; advection_scale = -1.0))
            u_col = vcat(collect(pool_input_fractions(base_rev)), zeros(npools(base_rev)))
            expected_layer = vec(sum(reshape((-B_avg) \ u_col, npools(base_rev), 2); dims = 1))
            @test isapprox(prof_rev.layer_stock, expected_layer; rtol = 1.0e-13)
            if base_rev === single_k1
                @test isapprox(prof_rev.layer_stock, [0.75, 0.25]; rtol = 1.0e-14)
            end
        end

        # 6. Routed pool_activation_energies & DisorderedSoilWrapper include_gate
        env_split_t = SoilEnvironment(;
            t_soil = 295.15, t_air = 283.15, t_top_soil = 280.15,
            theta_liq = 0.28, theta_sat = 0.45, theta_fc = 0.32, theta_wilt = 0.10, psi_mpa = -0.05,
        )
        q2 = Q10TempScalar(2.0, 283.15, 273.15, 2.0)
        ea_air_expected = R_GAS * 283.15^2 * log(2.0) / 10.0
        ea_soil_expected = R_GAS * 295.15^2 * log(2.0) / 10.0
        cas_air = CompartmentalCascade(
            reshape([-1.0], 1, 1), [1.0e-7], [1.0],
            MultiplicativeModifier(q2, NoMoistureScalar(), NoOxygenScalar(), AirTempRouting()),
        )
        @test isapprox(pool_activation_energies(cas_air, env_split_t)[1], ea_air_expected; rtol = 1.0e-7)

        cas_mixed = CompartmentalCascade(
            [-1.0 0.0; 0.0 -1.0], [1.0e-7, 1.0e-8], [0.5, 0.5],
            SoilBiogeochemistry.AbstractRateModifier[
                MultiplicativeModifier(q2, NoMoistureScalar(), NoOxygenScalar(), AirTempRouting()),
                MultiplicativeModifier(q2, NoMoistureScalar(), NoOxygenScalar(), SoilTempRouting()),
            ],
        )
        ea_mix = pool_activation_energies(cas_mixed, env_split_t)
        @test isapprox(ea_mix[1], ea_air_expected; rtol = 1.0e-7)
        @test isapprox(ea_mix[2], ea_soil_expected; rtol = 1.0e-7)

        cas_gate = CompartmentalCascade(
            reshape([-1.0], 1, 1), [1.0e-7], [1.0],
            MultiplicativeModifier(q2, NoMoistureScalar(), NoOxygenScalar(), TopLayerFreezeGateRouting(273.15)),
        )
        env_gate_shut = SoilEnvironment(;
            t_soil = 295.15, t_air = 283.15, t_top_soil = 270.15,
            theta_liq = 0.28, theta_sat = 0.45, theta_fc = 0.32, theta_wilt = 0.10, psi_mpa = -0.05,
        )
        @test iszero(pool_activation_energies(cas_gate, env_gate_shut; include_gate = true)[1])
        @test isapprox(pool_activation_energies(cas_gate, env_gate_shut; include_gate = false)[1], ea_soil_expected; rtol = 1.0e-7)

        dk_air = DisorderedSoilModel(
            CLM5Model(; vintage = :ctsm6, ξ = Q10Xi(2.0; Tref = 283.15));
            routing = AirTempRouting(), seconds_per_year = sec_yr,
        )
        @test all(e -> isapprox(e, ea_air_expected; rtol = 1.0e-7), pool_activation_energies(dk_air, env_split_t))

        env_ramp = SoilEnvironment(;
            t_soil = 275.65, theta_liq = 0.28, theta_sat = 0.45,
            theta_fc = 0.32, theta_wilt = 0.10, psi_mpa = -0.05,
        )
        ea_int = pool_activation_energies(pnas_wrap, env_ramp) # default include_gate = false
        ea_eff = pool_activation_energies(pnas_wrap, env_ramp; include_gate = true)
        gate_shift = R_GAS * 275.65^2 * (0.2 / 0.5)
        @test isapprox(ea_int, pnas_wrap.node_ea; rtol = 1.0e-15)
        @test isapprox(ea_eff, pnas_wrap.node_ea .+ gate_shift; rtol = 1.0e-7)

        # 7. Buffer aliasing (exact identity & overlapping SubArray views)
        c_src2 = [1.0, 5.0]
        cas_2 = CompartmentalCascade(
            [-1.0 0.0; 0.45 -1.0], [1.0e-7, 1.0e-8], [0.8, 0.2],
            MultiplicativeModifier(q2),
        )
        c_ref2, rh_ref2 = step_soil_carbon(cas_2, c_src2, env_ref, 1.0e-5, 30.0 * 86400.0)
        c_ali2 = copy(c_src2)
        _, rh_ali2 = step_soil_carbon!(c_ali2, cas_2, c_ali2, env_ref, 1.0e-5, 30.0 * 86400.0)
        @test c_ali2 == c_ref2 && rh_ali2 == rh_ref2
        buf2 = [1.0, 5.0, 99.0]
        _, rh_ov2 = step_soil_carbon!(view(buf2, 2:3), cas_2, view(buf2, 1:2), env_ref, 1.0e-5, 30.0 * 86400.0)
        @test buf2[2:3] == c_ref2 && rh_ov2 == rh_ref2

        dk_diag3 = DisorderedSoilModel(ParallelPools([0.5, 0.1, 0.01], [0.5, 0.3, 0.2]); seconds_per_year = sec_yr)
        c_ref3, rh_ref3 = step_soil_carbon(dk_diag3, [1.0, 2.0, 3.0], env_ref, 1.0e-6, sec_yr)
        buf3 = [1.0, 2.0, 3.0, 99.0]
        _, rh_ov3 = step_soil_carbon!(view(buf3, 2:4), dk_diag3, view(buf3, 1:3), env_ref, 1.0e-6, sec_yr)
        @test buf3[2:4] == c_ref3 && rh_ov3 == rh_ref3

        c_clm0 = fill(0.5, npools(clm6_wrap))
        c_clm_ref, rh_clm_ref = step_soil_carbon(clm6_wrap, c_clm0, env_ref, 1.0e-6, dt_mo)
        c_clm_ali = copy(c_clm0)
        _, rh_clm_ali = step_soil_carbon!(c_clm_ali, clm6_wrap, c_clm_ali, env_ref, 1.0e-6, dt_mo)
        @test c_clm_ali == c_clm_ref && rh_clm_ali == rh_clm_ref

        col_ov = VerticalSoilColumn(;
            base = single_k1, dz = [1.0, 1.0], diffusivity = 0.0, input_weights = [0.5, 0.5],
        )
        a_ref = reshape([1.0, 3.0], 1, 2)
        c_col_ref, rh_col_ref = step_soil_column(col_ov, a_ref, fill(env_ref, 2), 0.0, 1.0)
        a_ov = reshape([1.0, 3.0, 5.0], 1, 3)
        _, rh_col_ov = step_soil_column!(view(a_ov, :, 2:3), col_ov, view(a_ov, :, 1:2), fill(env_ref, 2), 0.0, 1.0)
        @test a_ov[:, 2:3] == c_col_ref && rh_col_ov == rh_col_ref
        a_id = copy(a_ref)
        _, rh_col_id = step_soil_column!(a_id, col_ov, a_id, fill(env_ref, 2), 0.0, 1.0)
        @test a_id == c_col_ref && rh_col_id == rh_col_ref

        # 8. Float32 seasonal spin-up nonnegativity & ultra-slow pools
        mk_env_t(F) = SoilEnvironment(;
            t_soil = F(28315) / F(100), theta_liq = F(28) / F(100), theta_sat = F(45) / F(100),
            theta_fc = F(32) / F(100), theta_wilt = F(10) / F(100), psi_mpa = -F(5) / F(100),
        )
        col_f32 = pnas_vertical_soil_column(Float32; dz = Float32[1, 1], n_nodes = 28)
        col_f64 = pnas_vertical_soil_column(Float64; dz = Float64[1, 1], n_nodes = 28)
        for meth in (:split, :exact)
            orb32 = periodic_steady_state_column(
                col_f32, fill(mk_env_t(Float32), 2, 12),
                fill(0.2f0 / 31557600.0f0, 12), 31557600.0f0 / 12.0f0; method = meth,
            )
            orb64 = periodic_steady_state_column(
                col_f64, fill(mk_env_t(Float64), 2, 12),
                fill(0.2 / 31557600.0, 12), 31557600.0 / 12.0; method = meth,
            )
            @test eltype(orb32) === Float32
            @test all(isfinite, orb32) && all(>(0.0f0), orb32)
            @test isapprox(Float64.(orb32), orb64; rtol = 5.0e-4)
        end
        slow_f32 = CompartmentalCascade(
            reshape(Float32[-1], 1, 1), Float32[1.0f-9], Float32[1],
            MultiplicativeModifier(ConstantTempScalar(1.0f0)),
        )
        c_slow_f32 = periodic_steady_state_carbon(slow_f32, [mk_env_t(Float32)], Float32[1.0f0], 1.0f0)
        @test eltype(c_slow_f32) === Float32 && isapprox(c_slow_f32[1], 1.0f9; rtol = 1.0f-5)

        # 9. OffsetArray pool & layer axes (positive and negative offsets)
        for rng in (0:1, -3:-2, 4:5)
            ao = OffsetArray([-1.0 0.0; 0.25 -1.0], rng, rng)
            ko = OffsetArray([1.0, 2.0], rng)
            uo = OffsetArray([1.0, 0.0], rng)
            mo = CompartmentalCascade(ao, ko, uo, const_mod)
            css_o = steady_state_carbon(mo, env_ref, 1.0)
            @test axes(css_o) == (rng,)
            @test isapprox(parent(css_o), [1.0, 0.125]; rtol = 1.0e-14)
            @test isapprox(steady_transit_time(mo, env_ref), 1.125; rtol = 1.0e-14)
            @test isapprox(steady_mean_age(mo, env_ref), (1.0 + 0.125 * 1.5) / 1.125; rtol = 1.0e-14)
            @test isfinite(steady_age_amplification(mo, env_ref))
            @test isfinite(steady_radiocarbon_modern(mo, env_ref, 0.01))
            cper_o = periodic_steady_state_carbon(mo, [env_ref], [1.0], 1.0)
            @test axes(cper_o) == (rng,)
            @test isapprox(parent(cper_o), [1.0, 0.125]; rtol = 1.0e-13)
            col_o = VerticalSoilColumn(;
                base = mo, dz = OffsetArray([1.0], -1:-1), diffusivity = 0.0,
                input_weights = OffsetArray([1.0], 2:2),
            )
            @test isapprox(vec(steady_state_column(col_o, [env_ref], 1.0)), [1.0, 0.125]; rtol = 1.0e-14)
            dk_o = to_disordered_kinetics_model(mo, env_ref; seconds_per_year = 1.0)
            @test isapprox(mean_age(dk_o, 283.15), steady_mean_age(mo, env_ref); rtol = 1.0e-13)
        end

        # 10. to_disordered_kinetics_model & to_disordered_kinetics_column preserve per-pool modifiers & gates
        mods_het = [
            MultiplicativeModifier(Q10TempScalar(2.0, 283.15, 273.15, 2.0)),
            MultiplicativeModifier(Q10TempScalar(3.0, 283.15, 273.15, 3.0)),
        ]
        cas_het = CompartmentalCascade([-1.0 0.0; 0.0 -1.0], [1.0, 1.0], [0.5, 0.5], mods_het)
        dk_het = to_disordered_kinetics_model(cas_het, env_ref; seconds_per_year = 1.0)
        @test isapprox(diag(compartmental_matrix(dk_het, 293.15)), [-2.0, -3.0]; rtol = 1.0e-14)
        @test isapprox(diag(compartmental_matrix(dk_het, 273.15)), [-0.5, -1.0 / 3.0]; rtol = 1.0e-14)
        mods_gate = SoilBiogeochemistry.AbstractRateModifier[
            MultiplicativeModifier(q2, NoMoistureScalar(), NoOxygenScalar(), TopLayerFreezeGateRouting(273.15)),
            CappedModifier(MultiplicativeModifier(Q10TempScalar(3.0, 283.15, 273.15, 3.0)), 1.5),
        ]
        cas_het_g = CompartmentalCascade([-1.0 0.0; 0.4 -1.0], [1.0, 0.5], [0.8, 0.2], mods_gate)
        dk_het_g = to_disordered_kinetics_model(cas_het_g, env_ref; seconds_per_year = 1.0)
        @test iszero(compartmental_matrix(dk_het_g, 270.0)[1, 1])
        @test isapprox(compartmental_matrix(dk_het_g, 293.15)[2, 2], -0.75; rtol = 1.0e-14)
        col_het = VerticalSoilColumn(;
            base = cas_het, dz = [0.5, 0.5], diffusivity = 1.0e-3, input_weights = [0.7, 0.3],
        )
        dk_col_het = to_disordered_kinetics_column(col_het, [env_ref, env_ref]; seconds_per_year = 1.0)
        @test isapprox(
            layer_mean_age(dk_col_het, [293.15, 283.15]),
            column_profile_diagnostics(
                col_het,
                [
                    SoilEnvironment(; t_soil = 293.15, theta_liq = 0.28, theta_sat = 0.45, theta_fc = 0.32, theta_wilt = 0.10, psi_mpa = -0.05),
                    env_ref,
                ],
                1.0,
            ).layer_mean_age;
            rtol = 1.0e-12,
        )

        # 11. Generic DisorderedKinetics _xi_typed and _dk_operator_scaled: BigFloat & nested Dual Hessian
        custom_xi = _TestCustomExpXi(0.07, 283.15)
        custom_pp = ParallelPools([0.5, 0.1], [0.6, 0.4]; ξ = custom_xi)
        custom_cm = _TestCustomModel(0.5, 0.1, 0.4, 0.07, 283.15)
        setprecision(BigFloat, 256) do
            m_pp_bf = DisorderedSoilModel(custom_pp; seconds_per_year = BigFloat(1))
            m_cm_bf = DisorderedSoilModel(custom_cm; seconds_per_year = BigFloat(1))
            env_bf(t) = SoilEnvironment(;
                t_soil = t, theta_liq = BigFloat(1) / BigFloat(4), theta_sat = BigFloat(45) / BigFloat(100),
                theta_fc = BigFloat(3) / BigFloat(10), theta_wilt = BigFloat(1) / BigFloat(10),
                psi_mpa = -BigFloat(5) / BigFloat(100),
            )
            t0_b = BigFloat(290)
            eps_b = BigFloat(10) ^ (-25)
            for mb in (m_pp_bf, m_cm_bf)
                r0 = soil_respiration(mb, BigFloat[1, 2], env_bf(t0_b))
                r1 = soil_respiration(mb, BigFloat[1, 2], env_bf(t0_b + eps_b))
                @test r1 != r0
                # Exact 2nd derivative of r(T) = r0 * exp(slope * (T - t0)) is slope^2 * r0
                d2_b = ForwardDiff.derivative(
                    t -> ForwardDiff.derivative(u -> soil_respiration(mb, BigFloat[1, 2], env_bf(u)), t),
                    t0_b,
                )
                @test isapprox(d2_b, BigFloat(0.07)^2 * r0; rtol = BigFloat(10)^(-50))
            end
        end
        for mdl_f32 in (
            DisorderedSoilModel(custom_pp; seconds_per_year = 1.0f0),
            DisorderedSoilModel(custom_cm; seconds_per_year = 1.0f0),
        )
            f_rh32(x) = soil_respiration(
                mdl_f32, Float32[1, 2],
                SoilEnvironment(;
                    t_soil = x[1], theta_liq = 0.25f0, theta_sat = 0.45f0,
                    theta_fc = 0.30f0, theta_wilt = 0.10f0, psi_mpa = -0.05f0,
                ),
            )
            r0_32 = f_rh32(Float32[290.0f0])
            H_32 = ForwardDiff.hessian(f_rh32, Float32[290.0f0])
            @test eltype(H_32) === Float32
            @test isapprox(H_32[1, 1], Float32(0.07^2) * r0_32; rtol = 1.0f-5)
        end

        # 12. is_finite_scalar on Dual partials, abstract container precision, strict nonnegativity,
        #     SoilEnvironment validation, DAMM dry ceiling and zero-input derivative, primal-zero AD,
        #     DomainError, empty layers, LloydTaylor strict_cutoff, and exact BigFloat rationals
        @test !SoilBiogeochemistry.is_finite_scalar(ForwardDiff.Dual(1.0, NaN))
        @test !SoilBiogeochemistry.is_finite_scalar(ForwardDiff.Dual(1.0, Inf))
        @test !SoilBiogeochemistry.is_finite_scalar(
            ForwardDiff.Dual(ForwardDiff.Dual(1.0, 0.0), ForwardDiff.Dual(0.0, NaN)),
        )
        @test SoilBiogeochemistry.is_finite_scalar(ForwardDiff.Dual(1.0, 2.0))
        @test_throws ArgumentError ConstantTempScalar(ForwardDiff.Dual(1.0, NaN))
        @test_throws ArgumentError SoilEnvironment(;
            t_soil = ForwardDiff.Dual(290.0, NaN), theta_liq = 0.2, theta_sat = 0.45,
            theta_fc = 0.3, theta_wilt = 0.1, psi_mpa = -0.05,
        )
        @test_throws MethodError CompartmentalCascade(
            [-1.0 0.0; 0.0 -1.0], [1.0e-7, 1.0e-8], [0.5, 0.5],
            SoilBiogeochemistry.AbstractRateModifier[
                MultiplicativeModifier(ConstantTempScalar(1.0f0)),
                MultiplicativeModifier(ConstantTempScalar(1.0)),
            ],
        )
        @test_throws ArgumentError CompartmentalCascade(
            Float32[-1 0; -0.0003 -1], ones(Float32, 2), Float32[1, 0],
            MultiplicativeModifier(ConstantTempScalar(1.0f0)),
        )
        @test_throws ArgumentError SoilEnvironment(;
            t_soil = -5.0, theta_liq = 0.2, theta_sat = 0.45,
            theta_fc = 0.3, theta_wilt = 0.1, psi_mpa = -0.05,
        )
        @test_throws ArgumentError SoilEnvironment(;
            t_soil = 290.0, theta_liq = -0.01, theta_sat = 0.45,
            theta_fc = 0.3, theta_wilt = 0.1, psi_mpa = -0.05,
        )
        @test_throws ArgumentError SoilEnvironment(;
            t_soil = 290.0, theta_liq = 0.2, theta_sat = 0.45,
            theta_fc = 0.05, theta_wilt = 0.1, psi_mpa = -0.05,
        )
        @test_throws ArgumentError SoilEnvironment(;
            t_soil = 290.0, theta_liq = 0.2, theta_sat = 0.45,
            theta_fc = 0.50, theta_wilt = 0.1, psi_mpa = -0.05,
        )
        env_fc0 = SoilEnvironment(;
            t_soil = 290.0, theta_liq = 0.0, theta_sat = 0.45,
            theta_fc = 0.0, theta_wilt = 0.0, psi_mpa = -1.0,
        )
        @test moisture_scalar(DualMonodMoisture(0.5, 0.05, 0.2, 0.8, 0.6, 0.4), env_fc0) == 0.2

        damm_u = DAMMSoilModel(1.0, 19800.0, 283.15, 8.314462618, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        env_dry = SoilEnvironment(;
            t_soil = 283.15, theta_liq = 0.0, theta_sat = 0.45,
            theta_fc = 0.32, theta_wilt = 0.10, psi_mpa = -2.0,
        )
        @test iszero(damm_max_respiration(damm_u, env_dry))
        @test iszero(steady_state_carbon(damm_u, env_dry, 0.0))
        d_damm_0 = ForwardDiff.derivative(j -> steady_state_carbon(damm_u, env_ref, j), 0.0)
        expected_slope = 1.0 / (0.28^3 * damm_max_respiration(damm_u, env_ref))
        @test isapprox(d_damm_0, expected_slope; rtol = 1.0e-14)

        col_s1 = VerticalSoilColumn(; base = single_k1, dz = [1.0], diffusivity = 0.0, input_weights = [1.0])
        @test isapprox(ForwardDiff.derivative(j -> steady_state_column(col_s1, [env_ref], j)[1], 0.0), 1.0; rtol = 1.0e-14)
        @test isapprox(
            ForwardDiff.derivative(j -> periodic_steady_state_column(col_s1, fill(env_ref, 1, 1), [j], 1.0)[1], 0.0),
            1.0; rtol = 1.0e-14,
        )
        d_pool2 = ForwardDiff.derivative(x -> begin
            mx = CompartmentalCascade(
                [-one(x) zero(x); x -one(x)], [one(x), one(x)], [one(x), zero(x)], const_mod,
            )
            steady_state_column(
                VerticalSoilColumn(; base = mx, dz = [1.0], diffusivity = 0.0, input_weights = [1.0]),
                [env_ref], 1.0,
            )[2]
        end, 0.0)
        @test isapprox(d_pool2, 1.0; rtol = 1.0e-14)

        # DomainError on singular operators
        mod_zero_gate = MultiplicativeModifier(FreezingRampGate(273.15, 278.15, 0.0))
        cas_frozen = CompartmentalCascade(reshape([-1.0], 1, 1), [1.0], [1.0], mod_zero_gate)
        env_cold = SoilEnvironment(;
            t_soil = 268.15, theta_liq = 0.1, theta_sat = 0.45,
            theta_fc = 0.32, theta_wilt = 0.10, psi_mpa = -0.1,
        )
        @test_throws DomainError steady_state_carbon(cas_frozen, env_cold, 1.0)
        @test_throws DomainError periodic_steady_state_carbon(cas_frozen, [env_cold], [1.0], 1.0)
        cas_cycle = CompartmentalCascade([-1.0 1.0; 1.0 -1.0], [1.0, 1.0], [1.0, 0.0], const_mod)
        @test_throws DomainError steady_state_carbon(cas_cycle, env_ref, 1.0)
        dk_frozen = DisorderedSoilModel(
            ParallelPools([1.0], [1.0]); temperature_gate = FreezingRampGate(273.15, 278.15, 0.0),
            seconds_per_year = 1.0,
        )
        @test_throws DomainError steady_state_carbon(dk_frozen, env_cold, 1.0)
        @test_throws DomainError periodic_steady_state_carbon(dk_frozen, [env_cold], [1.0], 1.0)

        # Empty disconnected layer Δ14C / age validity masks
        col_disc = VerticalSoilColumn(;
            base = single_k1, dz = [1.0, 1.0], diffusivity = 0.0,
            advection = 0.0, input_weights = [1.0, 0.0],
        )
        d_disc = column_profile_diagnostics(col_disc, fill(env_ref, 2), 1.0)
        @test d_disc.has_stock == [true, false]
        @test d_disc.has_respiration == [true, false]
        @test isfinite(d_disc.bulk_delta14c[1]) && isnan(d_disc.bulk_delta14c[2])
        @test isnan(d_disc.bulk_f14c[2]) && isnan(d_disc.respired_delta14c[2])
        @test isnan(d_disc.layer_mean_age[2]) && isnan(d_disc.mean_ea_stock[2])

        # LloydTaylorTempScalar strict_cutoff (LPJmL)
        lt_clamp = LloydTaylorTempScalar(308.56, 283.15, 217.13, 233.15, 0.0)
        lt_strict = LloydTaylorTempScalar(308.56, 283.15, 217.13, 233.15, 0.0, true)
        lt_strict_kw = LloydTaylorTempScalar(; e0 = 308.56, t_ref = 283.15, t_0 = 217.13, t_min = 233.15, strict_cutoff = true)
        @test lt_strict == lt_strict_kw
        @test temperature_scalar(lt_strict, 233.15) == temperature_scalar(lt_clamp, 233.15) > 0.0
        @test temperature_scalar(lt_clamp, 232.15) == temperature_scalar(lt_clamp, 233.15) > 0.0
        @test iszero(temperature_scalar(lt_strict, 232.15))
        @test isnan(temperature_scalar(lt_strict, 0.0))
        @test params["temperature"]["lpjml_lloyd_taylor"]["strict_cutoff"] == true

        # BigFloat exact decimal rational precision in presets
        setprecision(BigFloat, 256) do
            cp_b = BigFloat(20)
            rc_b = rothc_4pool_cascade(
                BigFloat; clay_percent = cp_b, dpm_rpm_ratio = BigFloat(144) / BigFloat(100),
                base_rates_yr = BigFloat[10, BigFloat(3) / BigFloat(10), BigFloat(66) / BigFloat(100), BigFloat(2) / BigFloat(100)],
                seconds_per_year = BigFloat(31557600),
                modifier = MultiplicativeModifier(ConstantTempScalar(one(BigFloat))),
            )
            x_exact = parse(BigFloat, "1.67") * (
                parse(BigFloat, "1.85") + parse(BigFloat, "1.60") * exp(parse(BigFloat, "-0.0786") * cp_b)
            )
            fbio_exact = parse(BigFloat, "0.46") / (one(BigFloat) + x_exact)
            @test abs(rc_b.transfer[3, 1] - fbio_exact) < BigFloat(10) ^ (-70)

            m_cru_b = pnas_disordered_soil_model(BigFloat; preset = :cru_global_fit, seconds_per_year = BigFloat(31557600))
            sig_exact = parse(BigFloat, "5.253650685926317")
            r_b = parse(BigFloat, "0.008314462618")
            t_b = parse(BigFloat, "283.15")
            env_b = SoilEnvironment(;
                t_soil = t_b, theta_liq = BigFloat(1) / BigFloat(4), theta_sat = BigFloat(45) / BigFloat(100),
                theta_fc = BigFloat(3) / BigFloat(10), theta_wilt = BigFloat(1) / BigFloat(10),
                psi_mpa = -BigFloat(5) / BigFloat(100),
            )
            m_cru_b60 = pnas_disordered_soil_model(
                BigFloat; preset = :cru_global_fit, n_nodes = 60, seconds_per_year = BigFloat(31557600),
            )
            @test abs(steady_age_amplification(m_cru_b60, env_b) - exp((sig_exact / (r_b * t_b))^2)) /
                  exp((sig_exact / (r_b * t_b))^2) < BigFloat(10) ^ (-35)
            @test m_cru_b.gas_constant == r_b
        end

        # 13. Independent review regressions: defect squaring, adapter dispatch, Dual{Float32}
        #     promotion, zero-velocity AD, DAMM large-step positivity, ParallelPools gate Ea,
        #     expm_affine guards, _expm_integral_action compat, layer-uniformity probes, finiteness
        @testset "Defect squaring, zero-velocity AD & extension edge cases" begin
            # _expm_integral_action compatibility helper
            B_cmp = [-0.8 0.1; 0.4 -0.2]
            w_cmp = [0.3, -0.1]
            _, _, Psi_cmp = SoilBiogeochemistry.expm_affine_operators(B_cmp, 2.5)
            @test isapprox(
                SoilBiogeochemistry._expm_integral_action(B_cmp, w_cmp, 2.5),
                Psi_cmp * w_cmp;
                rtol = 1.0e-14,
            )

            # Stiff scaling-and-squaring slow-mode preservation (Float32 & Float64)
            B_stiff32 = Float32[-1.0 0.0; 0.5 -1.0e-7]
            P32, D32, Psi32 = SoilBiogeochemistry.expm_affine_operators(B_stiff32, 1.0f9)
            @test isapprox(P32[2, 2], 0.0f0; atol = 1.0f-6)
            @test isapprox(D32[2, 2], -1.0f0; rtol = 1.0f-5)
            @test isapprox(Psi32[2, 2], 1.0f7; rtol = 1.0f-4)
            cn32, rhm32 = SoilBiogeochemistry.expm_affine_step(
                B_stiff32, Float32[0.5, 1.0e-7], Float32[1.0, 2.0], Float32[0.3, 0.0], 1.0f9,
            )
            @test isapprox(cn32[1], 0.3f0; rtol = 1.0f-5)
            @test isapprox(cn32[2], 1.5f6; rtol = 1.0f-4)
            @test isapprox((sum(cn32) - 3.0f0) + rhm32, 0.3f0 * 1.0f9; rtol = 1.0f-4)
            # Fast-mode decay with c0 >> v_j preserves small equilibrium tail
            cn_tail, _ = SoilBiogeochemistry.expm_affine_step(
                fill(-10.0f0, 1, 1), Float32[10.0], Float32[100.0], Float32[1.0e-9], 10.0f0,
            )
            @test isapprox(cn_tail[1], 1.0f-10; rtol = 1.0f-5)

            B_stiff64 = [-1.0 0.0; 0.5 -1.0e-17]
            P64, D64, Psi64 = SoilBiogeochemistry.expm_affine_operators(B_stiff64, 1.0e18)
            @test isapprox(P64[2, 2], exp(-10.0); rtol = 1.0e-11)
            @test isapprox(D64[2, 2], expm1(-10.0); rtol = 1.0e-12)
            @test isapprox(Psi64[2, 2], -expm1(-10.0) / 1.0e-17; rtol = 1.0e-12)

            # Public expm_affine_* input validation, OffsetMatrix, and heterogeneous Dual
            @test_throws DimensionMismatch SoilBiogeochemistry.expm_affine_operators(ones(3, 2), 1.0)
            @test_throws DimensionMismatch SoilBiogeochemistry.expm_affine_step(
                B_cmp, [0.4], [1.0, 1.0], [0.1, 0.1], 1.0,
            )
            @test_throws DomainError SoilBiogeochemistry.expm_affine_operators([-1.0 0.0; 0.0 -1.0], Inf)
            @test_throws DomainError SoilBiogeochemistry.expm_affine_operators(fill(-2.0f38, 1, 1), 1.0f0)
            @test_throws MethodError SoilBiogeochemistry.expm_affine_operators(B_cmp, 1)
            B_off = OffsetArray(B_cmp, 0:1, 0:1)
            P_off, D_off, Psi_off = SoilBiogeochemistry.expm_affine_operators(B_off, 2.5)
            @test isapprox(Psi_off, Psi_cmp; rtol = 1.0e-14)
            @test axes(P_off) == (Base.OneTo(2), Base.OneTo(2))
            @test axes(D_off) == (Base.OneTo(2), Base.OneTo(2))
            dpsi = ForwardDiff.derivative(
                t -> SoilBiogeochemistry.expm_affine_operators([-0.5;;], t)[3][1, 1],
                2.0,
            )
            @test isapprox(dpsi, exp(-1.0); rtol = 1.0e-14)
            # Large-x complement derivative does not cancel to zero
            dom_dx = ForwardDiff.derivative(x -> SoilBiogeochemistry._phi1_and_complement(x, 1.0)[2], 1.0e12)
            @test isapprox(dom_dx, 1.0e-24; rtol = 1.0e-12)

            # SoilBGCCompartmentalAdapter with Float64 and Int temperatures on Float32/BigFloat models
            env32 = SoilEnvironment(;
                t_soil = 288.15f0, theta_liq = 0.25f0, theta_sat = 0.45f0,
                theta_fc = 0.30f0, theta_wilt = 0.10f0, psi_mpa = -0.05f0,
            )
            adp32 = to_disordered_kinetics_model(
                pnas_disordered_soil_model(Float32; n_nodes = 4), env32; name = "pnas32",
            )
            B_adp_f64 = DisorderedKinetics.compartmental_matrix(adp32, 293.15)
            @test B_adp_f64 isa Diagonal{Float64}
            @test all(isfinite, B_adp_f64.diag)
            @test DisorderedKinetics.compartmental_matrix(adp32, 293) isa Diagonal{Float64}
            @test isfinite(DisorderedKinetics.mean_age(adp32, 293.15))
            pp_c32 = CompartmentalCascade(
                Float32[-1 0; 0 -1], Float32[1.0e-7, 2.0e-8], Float32[0.5, 0.5],
                [
                    MultiplicativeModifier(Q10TempScalar(; q10 = 2.0f0, t_ref = 283.15f0)),
                    MultiplicativeModifier(Q10TempScalar(; q10 = 1.5f0, t_ref = 283.15f0)),
                ],
            )
            adp_pp32 = to_disordered_kinetics_model(pp_c32, env32)
            @test DisorderedKinetics.compartmental_matrix(adp_pp32, 293.15) isa Diagonal{Float64}
            env_bf = SoilEnvironment(;
                t_soil = BigFloat(288), theta_liq = BigFloat(1) / BigFloat(4),
                theta_sat = BigFloat(45) / BigFloat(100), theta_fc = BigFloat(3) / BigFloat(10),
                theta_wilt = BigFloat(1) / BigFloat(10), psi_mpa = -BigFloat(5) / BigFloat(100),
            )
            adp_bf = to_disordered_kinetics_model(
                pnas_disordered_soil_model(BigFloat; n_nodes = 4, seconds_per_year = BigFloat(31557600)),
                env_bf,
            )
            @test DisorderedKinetics.compartmental_matrix(adp_bf, 293.15) isa Diagonal{Float64}

            # Dual{Float32} working-precision promotion in periodic_steady_state_column
            c32_col = pnas_vertical_soil_column(Float32; dz = Float32[1.0, 1.0], n_nodes = 28)
            c64_col = pnas_vertical_soil_column(Float64; dz = [1.0, 1.0], n_nodes = 28)
            dt_mo32 = Float32(31557600.0 / 12.0)
            dt_mo64 = 31557600.0 / 12.0
            lit_mo32 = fill(Float32(0.5 / 31557600.0), 12)
            lit_mo64 = fill(0.5 / 31557600.0, 12)
            make_cyc32(t0) = [
                SoilEnvironment(;
                    t_soil = t0 + Float32(5.0) * sin(Float32(2π * (k - 1) / 12)),
                    theta_liq = 0.25f0, theta_sat = 0.45f0, theta_fc = 0.30f0,
                    theta_wilt = 0.10f0, psi_mpa = -0.05f0,
                ) for _ in 1:2, k in 1:12
            ]
            make_cyc64(t0) = [
                SoilEnvironment(;
                    t_soil = t0 + 5.0 * sin(2π * (k - 1) / 12),
                    theta_liq = 0.25, theta_sat = 0.45, theta_fc = 0.30,
                    theta_wilt = 0.10, psi_mpa = -0.05,
                ) for _ in 1:2, k in 1:12
            ]
            d32_cold_split = periodic_steady_state_column(
                c32_col, make_cyc32(ForwardDiff.Dual(263.15f0, 1.0f0)), lit_mo32, dt_mo32;
                method = :split,
            )
            @test all(x -> ForwardDiff.value(x) > 0.0f0, d32_cold_split)
            d32_cold_exact = periodic_steady_state_column(
                c32_col, make_cyc32(ForwardDiff.Dual(263.15f0, 1.0f0)), lit_mo32, dt_mo32;
                method = :exact,
            )
            @test all(x -> ForwardDiff.value(x) > 0.0f0, d32_cold_exact)
            d32_warm = periodic_steady_state_column(
                c32_col, make_cyc32(ForwardDiff.Dual(283.15f0, 1.0f0)), lit_mo32, dt_mo32;
                method = :split,
            )
            d64_warm = periodic_steady_state_column(
                c64_col, make_cyc64(ForwardDiff.Dual(283.15, 1.0)), lit_mo64, dt_mo64;
                method = :split,
            )
            @test isapprox(Float64(ForwardDiff.value(d32_warm[28, 1])), ForwardDiff.value(d64_warm[28, 1]); rtol = 1.0e-4)
            @test isapprox(Float64(ForwardDiff.partials(d32_warm[28, 1], 1)), ForwardDiff.partials(d64_warm[28, 1], 1); rtol = 1.0e-3)

            # _check_layer_uniform_nonthermal!: identical TopLayerFreezeGateRouting accepted,
            # frozen layer 1 with differing moisture rejected
            rt_top = TopLayerFreezeGateRouting(273.15)
            e_top = SoilEnvironment(;
                t_soil = 285.0, t_top_soil = 270.0, theta_liq = 0.25, theta_sat = 0.45,
                theta_fc = 0.30, theta_wilt = 0.10, psi_mpa = -0.05,
            )
            col_top_uni = VerticalSoilColumn(;
                base = pnas_disordered_soil_model(Float64; n_nodes = 4, routing = rt_top),
                dz = [0.5, 0.5], diffusivity = 1.0e-11, advection = 0.0, input_weights = [0.7, 0.3],
            )
            @test to_disordered_kinetics_column(col_top_uni, [e_top, e_top]) isa DisorderedKinetics.AbstractLayeredModel
            col_frz_moist = VerticalSoilColumn(;
                base = pnas_disordered_soil_model(
                    Float64;
                    n_nodes = 4,
                    freezing_gate = FreezingRampGate(273.15, 278.15, 0.0),
                    moisture = QuadraticWFPSMoisture(-1.1, 2.4, -0.29, 0.0, 1.0),
                ),
                dz = [0.5, 0.5], diffusivity = 1.0e-11, advection = 0.0, input_weights = [0.7, 0.3],
            )
            e_frz_dry = SoilEnvironment(;
                t_soil = 260.0, theta_liq = 0.05, theta_sat = 0.45,
                theta_fc = 0.30, theta_wilt = 0.10, psi_mpa = -0.5,
            )
            e_thaw_wet = SoilEnvironment(;
                t_soil = 290.0, theta_liq = 0.40, theta_sat = 0.45,
                theta_fc = 0.30, theta_wilt = 0.10, psi_mpa = -0.01,
            )
            @test_throws ArgumentError to_disordered_kinetics_column(col_frz_moist, [e_frz_dry, e_thaw_wet])
            col_pp_frz = VerticalSoilColumn(;
                base = CompartmentalCascade(
                    [-1.0 0.0; 0.0 -1.0], [1.0e-7, 2.0e-8], [0.5, 0.5],
                    [
                        MultiplicativeModifier(PiecewiseSDGVMTempScalar(273.15), QuadraticWFPSMoisture(-1.1, 2.4, -0.29, 0.0, 1.0)),
                        MultiplicativeModifier(PiecewiseSDGVMTempScalar(273.15), QuadraticWFPSMoisture(-1.1, 2.4, -0.29, 0.0, 1.0)),
                    ],
                ),
                dz = [0.5, 0.5], diffusivity = 1.0e-11, advection = 0.0, input_weights = [0.7, 0.3],
            )
            @test_throws ArgumentError to_disordered_kinetics_column(col_pp_frz, [e_frz_dry, e_thaw_wet])

            # pool_activation_energies Dual gate parameter & ParallelPools with label energies
            e_gate = SoilEnvironment(;
                t_soil = 275.65, theta_liq = 0.25, theta_sat = 0.45,
                theta_fc = 0.30, theta_wilt = 0.10, psi_mpa = -0.05,
            )
            dea_dfv = ForwardDiff.derivative(
                fv -> pool_activation_energies(
                    DisorderedSoilModel(
                        pnas_dk_model(; n_nodes = 4);
                        temperature_gate = FreezingRampGate(273.15, 278.15, fv),
                    ),
                    e_gate;
                    include_gate = true,
                )[1],
                0.036,
            )
            @test dea_dfv == 0.0
            f_ea_tlow(tl) = pool_activation_energies(
                DisorderedSoilModel(
                    pnas_dk_model(; n_nodes = 4);
                    temperature_gate = FreezingRampGate(tl, 278.15, 0.036),
                ),
                e_gate;
                include_gate = true,
            )[1]
            dea_dtl = ForwardDiff.derivative(f_ea_tlow, 273.15)
            dea_dtl_exact = 8.314462618e-3 * 275.65^2 / (275.65 - 273.15)^2
            @test isapprox(dea_dtl, dea_dtl_exact; rtol = 1.0e-8) && dea_dtl > 0.0
            dk_par = DisorderedKinetics.as_parallel(pnas_dk_model(; preset = :cru_global_fit), 283.15)
            w_par = DisorderedSoilModel(dk_par; temperature_gate = pnas_freezing_gate(Float64))
            ea_par_lbl = pool_activation_energies(w_par, e_gate; include_gate = false)
            ea_par_eff = pool_activation_energies(w_par, e_gate; include_gate = true)
            @test isapprox(ea_par_lbl[1], dk_par.energies[1]; rtol = 1.0e-14)
            # True gate-only tangent (as_parallel attaches ConstantXi)
            fg_p = temperature_scalar(pnas_freezing_gate(Float64), 275.65 + 1.0e-5)
            fg_m = temperature_scalar(pnas_freezing_gate(Float64), 275.65 - 1.0e-5)
            ea_gate_ref = 8.314462618e-3 * 275.65^2 * (log(fg_p) - log(fg_m)) / 2.0e-5
            @test all(x -> isapprox(x, ea_gate_ref; rtol = 1.0e-8), ea_par_eff)

            # Central continuous_fields & extension finiteness guards + clay_percent <= 100
            dnan = ForwardDiff.Dual(1.0, NaN)
            @test_throws ArgumentError TanhQ10TempScalar(2.0, 0.5, dnan, 10.0, 288.0, 272.0, 0.1)
            @test_throws ArgumentError CappedExponentialTempScalar(NaN, 300.0, 1.0)
            @test_throws ArgumentError GaussianTempScalar(NaN, 0.001, 273.15)
            @test_throws ArgumentError LogMatricPotentialMoisture(ForwardDiff.Dual(-2.5, NaN), -0.002)
            @test_throws ArgumentError CappedModifier(MultiplicativeModifier(ConstantTempScalar(1.0)), Inf)
            @test_throws ArgumentError CappedModifier(MultiplicativeModifier(ConstantTempScalar(1.0)), dnan)
            @test_throws ArgumentError DisorderedSoilModel(pnas_dk_model(; n_nodes = 4); seconds_per_year = Inf)
            @test_throws ArgumentError pnas_disordered_soil_model(Float64; mu_ea = NaN, n_nodes = 4)
            @test_throws ArgumentError rothc_4pool_cascade(
                Float64; clay_percent = 120.0, dpm_rpm_ratio = 1.44,
                base_rates_yr = [10.0, 0.3, 0.66, 0.02], seconds_per_year = 31557600.0,
                modifier = MultiplicativeModifier(ConstantTempScalar(1.0)),
            )

            # ForwardDiff derivative at zero advection / zero advection_scale (no 2x double-counting)
            base_u = CompartmentalCascade(
                fill(-1.0, 1, 1), [1.0], [1.0], MultiplicativeModifier(ConstantTempScalar(1.0)),
            )
            col_adv0 = VerticalSoilColumn(;
                base = base_u, dz = [0.2, 0.5], diffusivity = 0.0, advection = 1.0,
                input_weights = [0.6, 0.4],
            )
            dV_unif = ForwardDiff.derivative(
                sv -> (vertical_transport_matrix(col_adv0; advection_scale = sv) * [0.2, 0.5])[2],
                0.0,
            )
            @test isapprox(dV_unif, 1.0; atol = 1.0e-14)
            dV_nonunif = ForwardDiff.derivative(
                sv -> (vertical_transport_matrix(col_adv0; advection_scale = sv) * [0.2, 1.5])[2],
                0.0,
            )
            @test isapprox(dV_nonunif, 1.0; atol = 1.0e-14)
            dV_vel0 = ForwardDiff.derivative(
                v -> (vertical_transport_matrix(
                    VerticalSoilColumn(;
                        base = base_u, dz = [0.2, 0.5], diffusivity = 0.0, advection = v,
                        input_weights = [0.6, 0.4],
                    ),
                ) * [0.2, 0.5])[2],
                0.0,
            )
            @test isapprox(dV_vel0, 1.0; atol = 1.0e-14)
            e_u = SoilEnvironment(;
                t_soil = 290.0, theta_liq = 0.25, theta_sat = 0.45,
                theta_fc = 0.30, theta_wilt = 0.10, psi_mpa = -0.05,
            )
            f_step_adv(sv) = step_soil_column(col_adv0, [0.2 0.5], [e_u, e_u], 0.0, 0.1; advection_scale = sv)[1][1, 2]
            @test isapprox(ForwardDiff.derivative(f_step_adv, 0.0), ForwardDiff.derivative(f_step_adv, 1.0e-10); rtol = 1.0e-7)
            f_ex_adv(sv) = exact_step_soil_column(col_adv0, [0.2 0.5], [e_u, e_u], 0.0, 0.1; advection_scale = sv)[1][1, 2]
            @test isapprox(ForwardDiff.derivative(f_ex_adv, 0.0), ForwardDiff.derivative(f_ex_adv, 1.0e-10); rtol = 1.0e-7)
            f_ss_adv(sv) = steady_state_column(col_adv0, [e_u, e_u], 1.0; advection_scale = sv)[1, 2]
            @test isapprox(ForwardDiff.derivative(f_ss_adv, 0.0), ForwardDiff.derivative(f_ss_adv, 1.0e-10); rtol = 1.0e-7)
            f_per_adv(sv) = periodic_steady_state_column(col_adv0, [e_u; e_u;;], [1.0], 0.5; advection_scales = [sv], method = :exact)[1, 2]
            @test isapprox(ForwardDiff.derivative(f_per_adv, 0.0), ForwardDiff.derivative(f_per_adv, 1.0e-10); rtol = 1.0e-7)
            f_diag_adv(s2) = column_profile_diagnostics(
                col_adv0, [e_u e_u; e_u e_u], 1.0; advection_scales = [1.0, s2],
            ).layer_stock[2]
            @test isapprox(ForwardDiff.derivative(f_diag_adv, 0.0), ForwardDiff.derivative(f_diag_adv, 1.0e-10); rtol = 1.0e-7)

            # DAMMSoilModel unconditional nonnegativity at large k_eff * dt
            damm64 = DAMMSoilModel(;
                v_ref = 1.0, activation_energy = 0.0, t_ref = 290.0, gas_constant = 8.314462618,
                p_soluble = 1.0, d_liq = 1.0, km_substrate = 1.0, d_oa = 1.0,
                o2_fraction = 0.21, km_o2 = 0.1, depth_efolding = 1.0,
            )
            for c0_test in (0.1, 0.3, 1.0, 1.6254, 5.0)
                c_big64, rh_big64 = step_soil_carbon(damm64, c0_test, e_u, 0.0, 37000.0)
                @test c_big64 >= 0.0
                @test isapprox(c_big64 - c0_test, -rh_big64 * 37000.0; atol = 1.0e-14)
                c_big64_2, _ = step_soil_carbon(damm64, c_big64, e_u, 0.0, 37000.0)
                @test c_big64_2 >= 0.0
            end
            damm32 = DAMMSoilModel(;
                v_ref = 1.0f0, activation_energy = 0.0f0, t_ref = 290.0f0, gas_constant = 8.314462f0,
                p_soluble = 1.0f0, d_liq = 1.0f0, km_substrate = 1.0f0, d_oa = 1.0f0,
                o2_fraction = 0.21f0, km_o2 = 0.1f0, depth_efolding = 1.0f0,
            )
            for c0_test32 in (0.1f0, 0.3f0, 1.0f0, 1.6254f0, 5.0f0)
                c_big32, _ = step_soil_carbon(damm32, c0_test32, env32, 0.0f0, 37000.0f0)
                @test c_big32 >= 0.0f0
            end
            r_eq = soil_respiration(damm64, 0.5, e_u)
            c_eq, rh_eq = step_soil_carbon(damm64, 0.5, e_u, r_eq, 1000.0)
            @test c_eq == 0.5
            @test isapprox(rh_eq, r_eq; rtol = 1.0e-14)
        end
    end

    @testset "Stoichiometric soil C:N mineralization, immobilization, OffsetArrays, AD & 1D permafrost" begin
        ref_p = load_soil_reference_params()
        @test haskey(ref_p, "nitrogen")
        @test haskey(ref_p["nitrogen"], "closed_boreal_som")
        @test haskey(ref_p["nitrogen"], "open_permafrost_thaw")

        # Validation and precision contracts
        @test_throws MethodError SoilNitrogenParameters(12, 45, 1, 1, 1, 0, 0, 0, 1, 1)
        @test_throws MethodError SoilNitrogenParameters(12.0, 45.0f0, 1e-3, 1e-9, 1e-3, 0.0, 0.0, 0.0, 0.3, 86400.0)
        @test_throws ArgumentError SoilNitrogenParameters(; cn_som_target = 0.0, plant_uptake_vmax_s = 1.0e-9)
        @test_throws ArgumentError SoilNitrogenParameters(; cn_som_target = 12.0, plant_uptake_vmax_s = -1.0e-9)
        @test_throws ArgumentError SoilNitrogenState(Float64[], Float64[])
        @test_throws ArgumentError SoilNitrogenState([-0.1], [0.01])
        @test_throws DimensionMismatch SoilNitrogenState([0.1, 0.2], [0.01])

        # OffsetArrays & SubArray axis preservation on root_uptake_weights and SoilNitrogenState
        dz_raw = [0.10, 0.15, 0.25, 0.50, 1.00]
        dz_off = OffsetArray(dz_raw, -2:2)
        w_off = @inferred root_uptake_weights(dz_off, 0.25)
        @test axes(w_off) == axes(dz_off)
        @test isapprox(sum(w_off), 1.0; atol = 1.0e-15)
        w_view = @inferred root_uptake_weights(@view(dz_raw[1:4]), 0.25)
        @test length(w_view) == 4 && isapprox(sum(w_view), 1.0; atol = 1.0e-15)

        n_off = SoilNitrogenState(OffsetArray([0.5, 0.3], 0:1), OffsetArray([0.002, 0.001], 0:1))
        @test axes(n_off.n_org) == (0:1,)
        @test isapprox(total_soil_nitrogen(n_off), 0.803; atol = 1.0e-15)

        sec_yr = 31557600.0
        dt_day = 86400.0

        # Multi-precision (Float32, Float64, BigFloat) 0D & 1D exact C and N conservation
        for FT in (Float32, Float64, BigFloat)
            atol_m = FT === Float32 ? FT(1.0f-6) : (FT === Float64 ? 1.0e-14 : BigFloat("1e-65"))
            s_yr = FT(31557600)
            np = SoilNitrogenParameters(;
                cn_som_target = FT(12),
                cn_litter_default = FT(48),
                immob_km_kg_m2 = FT(4) / FT(10000),
                plant_uptake_vmax_s = FT(95) / (FT(1000) * s_yr),
                plant_uptake_km_kg_m2 = FT(12) / FT(10000),
                leach_rate_s = FT(15) / (FT(100) * s_yr),
                denit_rate_s = FT(3) / (FT(100) * s_yr),
                bnf_n_dep_flux_s = FT(4) / (FT(10000) * s_yr),
                root_uptake_efolding_m = FT(3) / FT(10),
                humification_tau_s = FT(2592000),
            )
            env0 = SoilEnvironment(;
                t_soil = FT(28515) / FT(100),
                t_air = FT(28615) / FT(100),
                theta_liq = FT(28) / FT(100),
                theta_ice = zero(FT),
                theta_sat = FT(45) / FT(100),
                theta_fc = FT(32) / FT(100),
                theta_wilt = FT(9) / FT(100),
                psi_mpa = -FT(4) / FT(100),
                precip_rate = one(FT),
                o2_scalar = FT(95) / FT(100),
            )
            dk0 = pnas_disordered_soil_model(FT; n_nodes = 12)
            lit_c = FT(45) / (FT(100) * s_yr)
            c_ss = steady_state_carbon(dk0, env0, lit_c)
            n_st0 = init_soil_nitrogen_state(dk0, c_ss, np; initial_n_min_total = FT(5) / FT(100))
            dt_t = FT(86400) * FT(30)

            c_nx, n_nx, rh_m, cl_m, nf = step_soil_cn(
                dk0, c_ss, n_st0, env0, np, lit_c, dt_t;
                c_root_kgc_m2 = FT(35) / FT(100),
            )
            @test iszero(cl_m)
            @test abs((sum(c_nx) - sum(c_ss)) - (lit_c - rh_m) * dt_t) <= atol_m * max(one(FT), sum(c_ss))
            dn_rhs = (nf.litter_n_flux_s + nf.external_n_input_s - nf.plant_uptake_s -
                nf.mineral_leaching_s - nf.organic_leaching_s - nf.denitrification_s) * dt_t
            @test abs((total_soil_nitrogen(n_nx) - total_soil_nitrogen(n_st0)) - dn_rhs) <= atol_m
            @test abs(nf.net_mineralization_s - (nf.gross_mineralization_s - nf.immobilization_s)) <= atol_m
            # At carbon steady state (rh_m == lit_c) with N_min >> K_m, net mineralization matches litter N input
            n_rep = init_soil_nitrogen_state(dk0, c_ss, np; initial_n_min_total = one(FT))
            _, _, _, _, nf_eq = step_soil_cn(dk0, c_ss, n_rep, env0, np, lit_c, FT(60); c_root_kgc_m2 = zero(FT))
            @test isapprox(nf_eq.net_mineralization_s, nf_eq.litter_n_flux_s; rtol = FT === Float32 ? 2.0f-3 : 2.0e-3)

            # 1D column with :free_drainage bottom boundary conserves both C (with DOC leaching) and N (with DON + mineral leaching)
            dz_1d = FT[FT(1)/FT(10), FT(2)/FT(10), FT(3)/FT(10), FT(6)/FT(10), FT(8)/FT(10)]
            col_fd = pnas_vertical_soil_column(
                FT; dz = dz_1d, n_nodes = 10, v_mm_yr = FT(2), bottom_boundary = :free_drainage,
            )
            le_1d = fill(env0, length(dz_1d))
            c_mat0 = steady_state_column(col_fd, le_1d, lit_c)
            n_1d0 = init_soil_nitrogen_state(col_fd, c_mat0, np; initial_n_min_total = FT(4) / FT(1000))
            c_mat1, n_1d1, rh_1d, cl_1d, nf_1d = step_soil_cn(
                col_fd, c_mat0, n_1d0, le_1d, np, lit_c, dt_t;
                c_root_kgc_m2 = FT(3) / FT(10),
                plant_n_demand_s = FT(8) / (FT(1000) * s_yr),
            )
            @test cl_1d > zero(FT)
            @test nf_1d.organic_leaching_s > zero(FT)
            @test abs((sum(c_mat1) - sum(c_mat0)) - (lit_c - rh_1d - cl_1d) * dt_t) <= atol_m * max(one(FT), sum(c_mat0))
            dn_1d_rhs = (nf_1d.litter_n_flux_s + nf_1d.external_n_input_s - nf_1d.plant_uptake_s -
                nf_1d.mineral_leaching_s - nf_1d.organic_leaching_s - nf_1d.denitrification_s) * dt_t
            @test abs((total_soil_nitrogen(n_1d1) - total_soil_nitrogen(n_1d0)) - dn_1d_rhs) <= atol_m
        end

        # Boreal permafrost +4 K warming comparison: un-gated 1D DisorderedKinetics releases
        # substantially more deep (>0.5 m) mineral N than Koven-gated CLM6, while shallow roots
        # under open thaw drainage capture a much smaller share of total mineralized N.
        dz_b = vcat(fill(0.10, 5), fill(0.30, 5))
        col_dk_bor = pnas_vertical_soil_column(Float64; dz = dz_b, n_nodes = 20)
        clm_base = century_3pool_cascade(
            Float64;
            sand = 0.45, clay = 0.18, base_rates_yr = [7.3, 0.2, 0.0045],
            input_fractions = [0.60, 0.40, 0.0],
            seconds_per_year = sec_yr,
            modifier = MultiplicativeModifier(
                GatedTempScalar(Q10TempScalar(1.5, 293.15, 273.15, 1.5), pnas_freezing_gate(Float64)),
                NoMoistureScalar(), NoOxygenScalar(),
            ),
        )
        col_clm_kov = VerticalSoilColumn(;
            base = clm_base, dz = dz_b, diffusivity = 1.0e-4 / sec_yr,
            input_weights = surface_and_root_input_weights(dz_b), depth_efolding = 0.50,
        )
        le_cold = [
            SoilEnvironment(;
                t_soil = 275.65 - 3.5 * (col_dk_bor.zc[l] / 2.0),
                t_air = 276.15,
                theta_liq = col_dk_bor.zc[l] < 0.7 ? 0.26 : 0.08,
                theta_ice = col_dk_bor.zc[l] < 0.7 ? 0.04 : 0.24,
                theta_sat = 0.46, theta_fc = 0.32, theta_wilt = 0.08, psi_mpa = -0.05,
            ) for l in eachindex(dz_b)
        ]
        le_warm = [
            SoilEnvironment(;
                t_soil = e.t_soil + 4.0, t_air = e.t_air + 4.0,
                theta_liq = 0.28, theta_ice = 0.02,
                theta_sat = e.theta_sat, theta_fc = e.theta_fc, theta_wilt = e.theta_wilt, psi_mpa = -0.04,
            ) for e in le_cold
        ]
        lit_bor = 0.24 / sec_yr
        c0_dk = steady_state_column(col_dk_bor, le_cold, lit_bor)
        c0_clm = steady_state_column(col_clm_kov, le_cold, lit_bor)

        np_closed = SoilNitrogenParameters(;
            cn_som_target = 12.0, cn_litter_default = 48.0,
            plant_uptake_vmax_s = 0.16 / sec_yr, leach_rate_s = 0.04 / sec_yr,
            denit_rate_s = 0.01 / sec_yr, bnf_n_dep_flux_s = 0.00035 / sec_yr,
            root_uptake_efolding_m = 0.35,
        )
        np_open = SoilNitrogenParameters(;
            cn_som_target = 12.0, cn_litter_default = 48.0,
            plant_uptake_vmax_s = 0.05 / sec_yr, leach_rate_s = 0.95 / sec_yr,
            denit_rate_s = 0.08 / sec_yr, bnf_n_dep_flux_s = 0.00035 / sec_yr,
            root_uptake_efolding_m = 0.20,
        )

        _, _, rh_dk_w, _, nf_dk_closed = step_soil_cn(
            col_dk_bor, c0_dk, init_soil_nitrogen_state(col_dk_bor, c0_dk, np_closed; initial_n_min_total = 0.0),
            le_warm, np_closed, lit_bor, 90 * dt_day; c_root_kgc_m2 = 0.28,
        )
        _, _, _, _, nf_dk_open = step_soil_cn(
            col_dk_bor, c0_dk, init_soil_nitrogen_state(col_dk_bor, c0_dk, np_open; initial_n_min_total = 0.0),
            le_warm, np_open, lit_bor, 90 * dt_day; c_root_kgc_m2 = 0.28, runoff_scale = 2.0,
        )
        _, _, rh_clm_w, _, nf_clm_closed = step_soil_cn(
            col_clm_kov, c0_clm, init_soil_nitrogen_state(col_clm_kov, c0_clm, np_closed; initial_n_min_total = 0.0),
            le_warm, np_closed, lit_bor, 90 * dt_day; c_root_kgc_m2 = 0.28,
        )
        @test rh_dk_w > lit_bor
        @test nf_dk_closed.net_mineralization_s > lit_bor / 48.0
        @test nf_dk_closed.deep_net_mineralization_s > 2.0 * nf_clm_closed.deep_net_mineralization_s
        @test nf_dk_closed.plant_uptake_s > 1.35 * nf_dk_open.plant_uptake_s
        @test nf_dk_open.mineral_leaching_s > 5.0 * nf_dk_closed.mineral_leaching_s

        # 1D vertical mesh-refinement invariance under uniform volumetric stocks & uniform roots
        col_1l = VerticalSoilColumn(; base = clm_base, dz = [1.0], diffusivity = 0.0, input_weights = [1.0])
        col_4l = VerticalSoilColumn(; base = clm_base, dz = fill(0.25, 4), diffusivity = 0.0, input_weights = fill(0.25, 4))
        np_unif = SoilNitrogenParameters(; cn_som_target = 12.0, plant_uptake_vmax_s = 0.12 / sec_yr, root_uptake_efolding_m = 1.0e8)
        c_1l = reshape([0.8, 4.0, 12.0], 3, 1)
        c_4l = repeat(0.25 .* [0.8, 4.0, 12.0], 1, 4)
        _, _, _, _, nf_m1 = step_soil_cn(col_1l, c_1l, init_soil_nitrogen_state(col_1l, c_1l, np_unif), le_warm[1], np_unif, lit_bor, 30 * dt_day; c_root_kgc_m2 = 0.30)
        _, _, _, _, nf_m4 = step_soil_cn(col_4l, c_4l, init_soil_nitrogen_state(col_4l, c_4l, np_unif), fill(le_warm[1], 4), np_unif, lit_bor, 30 * dt_day; c_root_kgc_m2 = 0.30)
        @test isapprox(nf_m1.plant_uptake_s, nf_m4.plant_uptake_s; rtol = 1.0e-7)
        @test isapprox(nf_m1.net_mineralization_s, nf_m4.net_mineralization_s; rtol = 1.0e-12)

        # Zero-state & ForwardDiff gradient/Hessian smoothness (zero NaN tangents)
        c_zero = zeros(Float64, size(c0_dk))
        n_zero = SoilNitrogenState(zeros(Float64, length(dz_b)), zeros(Float64, length(dz_b)))
        cz1, nz1, rhz, _, nfz = step_soil_cn(col_dk_bor, c_zero, n_zero, le_cold, np_closed, 0.0, dt_day)
        @test all(iszero, cz1) && iszero(rhz) && iszero(nfz.plant_uptake_s) && all(isfinite, nz1.n_min)

        ad_fn = function (x)
            T = eltype(x)
            dt_x = x[1]
            c_rt = x[2]
            np_t = SoilNitrogenParameters(;
                cn_som_target = T(12.0), cn_litter_default = T(48.0),
                immob_km_kg_m2 = T(0.0004), plant_uptake_vmax_s = T(0.10 / sec_yr),
                plant_uptake_km_kg_m2 = T(0.0012), leach_rate_s = T(0.15 / sec_yr),
                denit_rate_s = T(0.02 / sec_yr), bnf_n_dep_flux_s = T(0.00035 / sec_yr),
                root_uptake_efolding_m = T(0.28), humification_tau_s = T(2592000.0),
            )
            le_t = [
                SoilEnvironment(;
                    t_soil = T(e.t_soil) + dt_x, t_air = T(e.t_air) + dt_x,
                    theta_liq = T(0.25), theta_ice = T(0.05),
                    theta_sat = T(0.46), theta_fc = T(0.32), theta_wilt = T(0.08), psi_mpa = T(-0.04),
                ) for e in le_cold
            ]
            n0_t = init_soil_nitrogen_state(col_dk_bor, T.(c0_dk), np_t; initial_n_min_total = T(0.002))
            _, _, _, _, nf_t = step_soil_cn(
                col_dk_bor, T.(c0_dk), n0_t, le_t, np_t, T(lit_bor), T(10 * dt_day);
                c_root_kgc_m2 = c_rt,
            )
            return nf_t.plant_uptake_s * T(sec_yr)
        end
        g_ad = ForwardDiff.gradient(ad_fn, [2.0, 0.30])
        H_ad = ForwardDiff.hessian(ad_fn, [2.0, 0.30])
        @test all(isfinite, g_ad) && g_ad[1] > 0.0 && g_ad[2] > 0.0
        @test all(isfinite, H_ad)

        # pnas_dk_model rejects Dual / non-Float64 parameters instead of silently stripping tangents
        @test_throws ArgumentError pnas_dk_model(; mu_ea = ForwardDiff.Dual(55.0, 1.0))
        @test_throws ArgumentError pnas_dk_model(; sigma_ea = ForwardDiff.Dual(5.0, 1.0))
        @test_throws ArgumentError pnas_dk_model(; tau_ref = ForwardDiff.Dual(11.0, 1.0))
        @test_throws ArgumentError pnas_dk_model(; t_ref = ForwardDiff.Dual(283.15, 1.0))
        @test_throws ArgumentError pnas_dk_model(; mu_ea = 55.0f0)

        # CTSM6 decomp_depth_efolding = 10.0 m vs CLM4.5 Koven z_tau = 0.5 m reference params & column check
        @test ref_p["vertical"]["ctsm6_default"]["decomp_depth_efolding_m"] == 10.0
        @test ref_p["vertical"]["clm45_koven"]["decomp_depth_efolding_m"] == 0.5
        col_ctsm6 = VerticalSoilColumn(;
            base = clm_base, dz = dz_b, diffusivity = 1.0e-4 / sec_yr,
            input_weights = surface_and_root_input_weights(dz_b), depth_efolding = 10.0,
        )
        c0_ctsm6 = steady_state_column(col_ctsm6, le_cold, lit_bor)
        @test sum(c0_ctsm6) < 0.50 * sum(c0_clm)
        z_mid_b = col_ctsm6.zc
        deep_mask = z_mid_b .> 0.50
        @test sum(c0_ctsm6[:, deep_mask]) < 0.25 * sum(c0_clm[:, deep_mask])
        @test sum(c0_ctsm6[:, deep_mask]) / sum(c0_ctsm6) < 0.55 * (sum(c0_clm[:, deep_mask]) / sum(c0_clm))
        sn_flx_ctor = SoilNitrogenFluxes(1e-9, 1e-10, 2e-9, 1e-9, 1e-9, 8e-10, 1e-10, 0.0, 5e-11, 2e-10)
        @test sn_flx_ctor.net_mineralization_s == 1e-9

        # Exported helper coverage: pore-space scalars, temperature routing, diagonal detection, layer_respirations, N sums
        @test isfile(default_soil_params_path())
        env_pore = SoilEnvironment(;
            t_soil = 290.15, t_air = 295.15, theta_liq = 0.20, theta_ice = 0.10,
            theta_sat = 0.50, theta_fc = 0.32, theta_wilt = 0.08, psi_mpa = -0.05, t_top_soil = 270.15,
        )
        @test isapprox(air_filled_porosity(env_pore), 0.20; atol = 1.0e-15)
        @test isapprox(water_filled_pore_space(env_pore; include_ice = false), 0.40; atol = 1.0e-15)
        @test isapprox(water_filled_pore_space(env_pore; include_ice = true), 0.60; atol = 1.0e-15)
        @test routed_temperature(SoilTempRouting(), env_pore) == 290.15
        @test routed_temperature(AirTempRouting(), env_pore) == 295.15
        @test routed_temperature(TopLayerFreezeGateRouting(273.15), env_pore) == 290.15
        @test is_diagonal_pool_model(col_dk_bor.base)
        @test !is_diagonal_pool_model(clm_base)
        @test nlayers(col_ctsm6) == length(dz_b)
        lr_ctsm6 = layer_respirations(col_ctsm6, c0_ctsm6, le_cold)
        @test length(lr_ctsm6) == nlayers(col_ctsm6)
        @test isapprox(sum(lr_ctsm6), lit_bor; rtol = 1.0e-12)
        n_state_bor = init_soil_nitrogen_state(col_dk_bor, c0_dk, np_closed; initial_n_min_total = 0.003)
        @test isapprox(total_mineral_nitrogen(n_state_bor), 0.003; rtol = 1.0e-14)
        @test isapprox(
            total_organic_nitrogen(n_state_bor) + total_mineral_nitrogen(n_state_bor),
            total_soil_nitrogen(n_state_bor);
            rtol = 1.0e-14,
        )
    end
end
