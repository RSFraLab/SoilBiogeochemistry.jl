"""
    DAMMSoilModel(; v_ref, activation_energy, t_ref, gas_constant, p_soluble, d_liq,
        km_substrate, d_oa, o2_fraction, km_o2, depth_efolding)
    DAMMSoilModel(v_ref, activation_energy, t_ref, gas_constant, p_soluble, d_liq,
        km_substrate, d_oa, o2_fraction, km_o2, depth_efolding)

Parameterize the single-pool Dual Arrhenius and Michaelis–Menten (`DAMM`) soil organic
carbon decomposition model (Davidson et al. 2012; `ClimaLand.jl` `SoilCO2Model`):
``R_{\\mathrm{sm}} = V_{\\mathrm{ref}} f_{\\mathrm{Arr}}(T) \\frac{S_{\\mathrm{sx}}}{k_{M,\\mathrm{sx}} + S_{\\mathrm{sx}}} \\frac{O_2}{k_{M,\\mathrm{O_2}} + O_2} e^{-z / z_e}``,
where soluble substrate ``S_{\\mathrm{sx}} = p_{\\mathrm{sx}} C_{\\mathrm{som}} D_{\\mathrm{liq}} \\theta_l^3``
couples `C_som` [kgC m⁻³] and `θ_l` non-separably.
"""
struct DAMMSoilModel{FT<:Real} <: AbstractSoilBGCModel
    v_ref::FT
    activation_energy::FT
    t_ref::FT
    gas_constant::FT
    p_soluble::FT
    d_liq::FT
    km_substrate::FT
    d_oa::FT
    o2_fraction::FT
    km_o2::FT
    depth_efolding::FT
    function DAMMSoilModel{FT}(fields::Vararg{Any,11}) where {FT<:Real}
        m = new{FT}(continuous_fields(FT, DAMMSoilModel{FT}, fields)...)
        is_finite_scalar(m.v_ref) && is_finite_scalar(m.activation_energy) &&
            is_finite_scalar(m.t_ref) && is_finite_scalar(m.gas_constant) &&
            is_finite_scalar(m.p_soluble) && is_finite_scalar(m.d_liq) &&
            is_finite_scalar(m.km_substrate) && is_finite_scalar(m.d_oa) &&
            is_finite_scalar(m.o2_fraction) && is_finite_scalar(m.km_o2) &&
            is_finite_scalar(m.depth_efolding) &&
            primal_value(m.v_ref) > 0 && primal_value(m.t_ref) > 0 &&
            primal_value(m.gas_constant) > 0 && primal_value(m.p_soluble) > 0 &&
            primal_value(m.d_liq) > 0 && primal_value(m.km_substrate) > 0 &&
            primal_value(m.d_oa) > 0 && primal_value(m.o2_fraction) >= 0 &&
            primal_value(m.km_o2) > 0 && primal_value(m.depth_efolding) > 0 ||
            throw(ArgumentError("DAMMSoilModel parameters must be finite and positive (o2_fraction ≥ 0)"))
        return m
    end
end
DAMMSoilModel(fields::Vararg{Real,11}) =
    DAMMSoilModel{scalar_type(DAMMSoilModel, fields...)}(fields...)
DAMMSoilModel(;
    v_ref::Real, activation_energy::Real, t_ref::Real, gas_constant::Real,
    p_soluble::Real, d_liq::Real, km_substrate::Real, d_oa::Real,
    o2_fraction::Real, km_o2::Real, depth_efolding::Real,
) = DAMMSoilModel(
    v_ref, activation_energy, t_ref, gas_constant, p_soluble, d_liq,
    km_substrate, d_oa, o2_fraction, km_o2, depth_efolding,
)

@inline model_scalar_type(::DAMMSoilModel{FT}) where {FT} = FT

"""
    damm_max_respiration(model::DAMMSoilModel, env::SoilEnvironment; depth=zero(env.t_soil))

Compute the asymptotic `C_som -> ∞` saturation respiration ceiling ``R_{\\max}(z)``
[kgC m⁻³ s⁻¹] of `model` at `env` and `depth` [m], returning `0` when `env.theta_liq == 0`
(inaccessible soluble substrate). Whenever mean litter input meets or exceeds
``R_{\\max}(z)``, no finite steady-state `SOC` exists.
"""
@inline function damm_max_respiration(
    m::DAMMSoilModel,
    env::SoilEnvironment;
    depth::Real = zero(env.t_soil),
)
    require_same_precision(damm_max_respiration, m, env, depth)
    primal_value(env.t_soil) > 0 ||
        throw(DomainError(env.t_soil, "damm_max_respiration requires t_soil > 0 [K]"))
    f_arr = exp((m.activation_energy / m.gas_constant) * (inv(m.t_ref) - inv(env.t_soil)))
    air = air_filled_porosity(env)
    four_thirds = oftype(m.v_ref, 4) / oftype(m.v_ref, 3)
    o2_avail = primal_value(air) > 0 ? m.d_oa * m.o2_fraction * (air ^ four_thirds) : zero(air)
    mm_o2 = o2_avail / (m.km_o2 + o2_avail)
    r_pot = m.v_ref * f_arr * mm_o2 * exp(-depth / m.depth_efolding)
    return primal_value(env.theta_liq) > 0 ? r_pot : zero(r_pot)
end

"""
    soil_respiration(model::DAMMSoilModel, c_som::Real, env::SoilEnvironment; depth=zero(c_som))

Evaluate volumetric heterotrophic respiration [kgC m⁻³ s⁻¹] of `DAMMSoilModel` at soil
organic carbon concentration `c_som` [kgC m⁻³] and `depth` [m].
"""
@inline function soil_respiration(
    m::DAMMSoilModel,
    c_som::Real,
    env::SoilEnvironment;
    depth::Real = zero(c_som),
)
    require_same_precision(soil_respiration, m, c_som, env, depth)
    r_max = damm_max_respiration(m, env; depth)
    theta_pos = primal_max(env.theta_liq, zero(env.theta_liq))
    c_pos = primal_max(c_som, zero(c_som))
    s_sx = m.p_soluble * c_pos * m.d_liq * (theta_pos ^ 3)
    mm_sx = s_sx / (m.km_substrate + s_sx)
    return r_max * mm_sx
end

"""
    has_finite_equilibrium(model::DAMMSoilModel, env::SoilEnvironment, litter_source::Real;
        depth=zero(litter_source)) -> Bool

Return `true` if `DAMMSoilModel` admits a finite nonnegative equilibrium concentration
for volumetric `litter_source` [kgC m⁻³ s⁻¹] (`0 ≤ litter_source < damm_max_respiration`
with `theta_liq > 0` when `litter_source > 0`).
"""
@inline function has_finite_equilibrium(
    m::DAMMSoilModel,
    env::SoilEnvironment,
    litter_source::Real;
    depth::Real = zero(litter_source),
)
    require_same_precision(has_finite_equilibrium, m, env, litter_source, depth)
    s_val = primal_value(litter_source)
    s_val < 0 && return false
    iszero(s_val) && return true
    r_max = damm_max_respiration(m, env; depth)
    return primal_value(env.theta_liq) > 0 && s_val < primal_value(r_max)
end

"""
    steady_state_carbon(model::DAMMSoilModel, env::SoilEnvironment, litter_source::Real;
        depth=zero(litter_source))

Compute analytical steady-state concentration ``C_{\\mathrm{som}}^*`` [kgC m⁻³] for
volumetric `litter_source` [kgC m⁻³ s⁻¹]. Throws `DomainError` when
`litter_source ≥ damm_max_respiration(model, env; depth)` (saturating blow-up regime).
"""
function steady_state_carbon(
    m::DAMMSoilModel,
    env::SoilEnvironment,
    litter_source::Real;
    depth::Real = zero(litter_source),
)
    require_same_precision(steady_state_carbon, m, env, litter_source, depth)
    has_finite_equilibrium(m, env, litter_source; depth) ||
        throw(DomainError(litter_source, "DAMMSoilModel has no finite equilibrium when litter_source ≥ R_max or theta_liq ≤ 0"))
    r_max = damm_max_respiration(m, env; depth)
    denom = m.p_soluble * m.d_liq * (env.theta_liq ^ 3) * (r_max - litter_source)
    if primal_value(denom) > 0
        return (m.km_substrate * litter_source) / denom
    end
    is_exact_zero_scalar(litter_source) && return zero(r_max + litter_source)
    throw(DomainError(litter_source, "DAMMSoilModel equilibrium sensitivity is undefined when R_max == 0 or theta_liq == 0"))
end

"""
    step_soil_carbon(model::DAMMSoilModel, c_curr::Real, env::SoilEnvironment,
        litter_source::Real, dt::Real; depth=zero(c_curr)) -> (c_next, rh_flux)

Advance volumetric `c_curr` [kgC m⁻³] by `dt` [s] using a positivity-preserving
exponential-Euler integrator on the analytical specific turnover rate
``k_{\\mathrm{eff}}(C) = R_{\\max} \\alpha_{\\mathrm{sx}} / (k_{M,\\mathrm{sx}} + \\alpha_{\\mathrm{sx}} C)``.
Stationary equilibria (`litter_source == R_sm(c_curr)`) remain exact fixed points for any
`dt > 0`, the step is smooth across `c_curr == 0`, `c_next ≥ 0` holds unconditionally for
nonnegative inputs, and mass balance `c_next - c_curr == (litter_source - rh_flux) * dt`
holds to machine precision.
"""
function step_soil_carbon(
    m::DAMMSoilModel,
    c_curr::Real,
    env::SoilEnvironment,
    litter_source::Real,
    dt::Real;
    depth::Real = zero(c_curr),
)
    require_same_precision(step_soil_carbon, m, c_curr, env, litter_source, dt, depth)
    primal_value(dt) > 0 || throw(ArgumentError("dt must be positive"))
    primal_value(c_curr) >= 0 || throw(ArgumentError("c_curr must be nonnegative"))
    r_max = damm_max_respiration(m, env; depth)
    theta_pos = primal_max(env.theta_liq, zero(env.theta_liq))
    c_pos = primal_max(c_curr, zero(c_curr))
    alpha_sx = m.p_soluble * m.d_liq * (theta_pos ^ 3)
    k_eff = (r_max * alpha_sx) / (m.km_substrate + alpha_sx * c_pos)
    r0 = k_eff * c_pos
    phi1, om_phi1 = _phi1_and_complement(k_eff, dt)
    decayed = c_pos * decay_fraction(k_eff, dt)
    c_next = if primal_value(litter_source) >= primal_value(r0)
        c_pos + (litter_source - r0) * dt * phi1
    else
        (c_pos - decayed) + litter_source * dt * phi1
    end
    rh_flux = decayed / dt + litter_source * om_phi1
    return c_next, rh_flux
end
