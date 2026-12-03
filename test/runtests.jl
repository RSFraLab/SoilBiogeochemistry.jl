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
end
