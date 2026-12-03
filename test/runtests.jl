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
end
