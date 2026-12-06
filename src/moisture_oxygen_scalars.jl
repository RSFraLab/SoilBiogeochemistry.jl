"""
    AbstractMoistureScalar

Supertype for dimensionless soil decomposition moisture modifiers evaluated via
[`moisture_scalar`](@ref).
"""
abstract type AbstractMoistureScalar <: AbstractSoilScalar end

"""
    NoMoistureScalar()

Disable direct soil-moisture scaling (`f_W == 1`, matching `CARDAMOM` `DALEC.029`).
"""
struct NoMoistureScalar <: AbstractMoistureScalar end

"""
    LogMatricPotentialMoisture(; psi_min, psi_max)
    LogMatricPotentialMoisture(psi_min, psi_max)

Parameterize `CLM6.0` / `E3SM`'s monotonic log-matric-potential moisture response
``\\mathrm{clamp}\\big(\\ln(\\psi_{\\min}/\\psi)/\\ln(\\psi_{\\min}/\\psi_{\\max}), 0, 1\\big)``
for negative matric potentials `psi_min < psi_max < 0` [MPa].
"""
struct LogMatricPotentialMoisture{FT<:Real} <: AbstractMoistureScalar
    psi_min::FT
    psi_max::FT
    function LogMatricPotentialMoisture{FT}(fields::Vararg{Any,2}) where {FT<:Real}
        m = new{FT}(continuous_fields(FT, LogMatricPotentialMoisture{FT}, fields)...)
        primal_value(m.psi_min) < primal_value(m.psi_max) < 0 ||
            throw(ArgumentError("LogMatricPotentialMoisture requires psi_min < psi_max < 0 [MPa]"))
        return m
    end
end
LogMatricPotentialMoisture(fields::Vararg{Real,2}) =
    LogMatricPotentialMoisture{scalar_type(LogMatricPotentialMoisture, fields...)}(fields...)
LogMatricPotentialMoisture(; psi_min::Real, psi_max::Real) =
    LogMatricPotentialMoisture(psi_min, psi_max)

"""
    QuadraticWFPSMoisture(; a2, a1, a0, f_min, f_max)
    QuadraticWFPSMoisture(a2, a1, a0, f_min, f_max)

Parameterize quadratic water-filled pore-space scaling
``\\mathrm{clamp}(a_2 w^2 + a_1 w + a_0, f_{\\min}, f_{\\max})`` (`ORCHIDEE` / `ORCHIDEEv3`
`stomate_soil_carbon_discretization.f90:2595`, where vertex ``-a_1/(2a_2) = 1.091 > 1``
makes `f_W` strictly increasing on `[0, 1]`).
"""
struct QuadraticWFPSMoisture{FT<:Real} <: AbstractMoistureScalar
    a2::FT
    a1::FT
    a0::FT
    f_min::FT
    f_max::FT
    function QuadraticWFPSMoisture{FT}(fields::Vararg{Any,5}) where {FT<:Real}
        m = new{FT}(continuous_fields(FT, QuadraticWFPSMoisture{FT}, fields)...)
        0 <= primal_value(m.f_min) <= primal_value(m.f_max) ||
            throw(ArgumentError("QuadraticWFPSMoisture requires 0 ≤ f_min ≤ f_max"))
        return m
    end
end
QuadraticWFPSMoisture(fields::Vararg{Real,5}) =
    QuadraticWFPSMoisture{scalar_type(QuadraticWFPSMoisture, fields...)}(fields...)
QuadraticWFPSMoisture(; a2::Real, a1::Real, a0::Real, f_min::Real, f_max::Real) =
    QuadraticWFPSMoisture(a2, a1, a0, f_min, f_max)

"""
    CubicAvailableWFPSMoisture(; c0, c1, c2, c3, f_min, f_max)
    CubicAvailableWFPSMoisture(c0, c1, c2, c3, f_min, f_max)

Parameterize `LPJmL`'s unimodal cubic response
``\\mathrm{clamp}(c_0 + c_1 m + c_2 m^2 + c_3 m^3, f_{\\min}, f_{\\max})``
on unfrozen pore saturation ``m = \\theta_{\\mathrm{liq}} / (\\theta_{\\mathrm{sat}} - \\theta_{\\mathrm{ice}})``
(`LPJmL-5.10.0` `littersom.c:95-116`).
"""
struct CubicAvailableWFPSMoisture{FT<:Real} <: AbstractMoistureScalar
    c0::FT
    c1::FT
    c2::FT
    c3::FT
    f_min::FT
    f_max::FT
    function CubicAvailableWFPSMoisture{FT}(fields::Vararg{Any,6}) where {FT<:Real}
        m = new{FT}(continuous_fields(FT, CubicAvailableWFPSMoisture{FT}, fields)...)
        0 <= primal_value(m.f_min) <= primal_value(m.f_max) ||
            throw(ArgumentError("CubicAvailableWFPSMoisture requires 0 ≤ f_min ≤ f_max"))
        return m
    end
end
CubicAvailableWFPSMoisture(fields::Vararg{Real,6}) =
    CubicAvailableWFPSMoisture{scalar_type(CubicAvailableWFPSMoisture, fields...)}(fields...)
CubicAvailableWFPSMoisture(; c0::Real, c1::Real, c2::Real, c3::Real, f_min::Real, f_max::Real) =
    CubicAvailableWFPSMoisture(c0, c1, c2, c3, f_min, f_max)

"""
    PiecewiseTentMoisture(; wilt_min_mult, f_dry, slope_dry, slope_wet, include_ice=true)
    PiecewiseTentMoisture(wilt_min_mult, f_dry, slope_dry, slope_wet, include_ice)

Parameterize `JULES` RothC's unimodal piecewise-linear tent moisture response
(`microbe_jls.F90:155-188`) peaking at ``s_{\\mathrm{opt}} = 0.5(1 + s_{\\mathrm{wilt}})``.
"""
struct PiecewiseTentMoisture{FT<:Real} <: AbstractMoistureScalar
    wilt_min_mult::FT
    f_dry::FT
    slope_dry::FT
    slope_wet::FT
    include_ice::Bool
    function PiecewiseTentMoisture{FT}(
        wilt_min_mult, f_dry, slope_dry, slope_wet, include_ice::Bool,
    ) where {FT<:Real}
        cfields = continuous_fields(
            FT, PiecewiseTentMoisture{FT}, (wilt_min_mult, f_dry, slope_dry, slope_wet),
        )
        m = new{FT}(cfields..., include_ice)
        primal_value(m.wilt_min_mult) > 0 && primal_value(m.f_dry) >= 0 ||
            throw(ArgumentError("PiecewiseTentMoisture requires wilt_min_mult > 0 and f_dry ≥ 0"))
        return m
    end
end
function PiecewiseTentMoisture(
    wilt_min_mult::Real, f_dry::Real, slope_dry::Real, slope_wet::Real, include_ice::Bool = true,
)
    FT = scalar_type(PiecewiseTentMoisture, wilt_min_mult, f_dry, slope_dry, slope_wet)
    return PiecewiseTentMoisture{FT}(wilt_min_mult, f_dry, slope_dry, slope_wet, include_ice)
end
PiecewiseTentMoisture(; wilt_min_mult::Real, f_dry::Real, slope_dry::Real, slope_wet::Real, include_ice::Bool = true) =
    PiecewiseTentMoisture(wilt_min_mult, f_dry, slope_dry, slope_wet, include_ice)

"""
    ExponentialSaturationMoisture(shape)
    ExponentialSaturationMoisture(; shape)

Parameterize Foley (1995) / `LPJ-EOSIM`'s monotonic saturation curve
``(1 - \\exp(-a w)) / (1 - \\exp(-a))`` for positive `shape` (`a = 1` in `LPJ-EOSIM`).
"""
struct ExponentialSaturationMoisture{FT<:Real} <: AbstractMoistureScalar
    shape::FT
    function ExponentialSaturationMoisture{FT}(fields::Vararg{Any,1}) where {FT<:Real}
        m = new{FT}(continuous_fields(FT, ExponentialSaturationMoisture{FT}, fields)...)
        primal_value(m.shape) > 0 ||
            throw(ArgumentError("ExponentialSaturationMoisture shape must be positive"))
        return m
    end
end
ExponentialSaturationMoisture(s::Real) =
    ExponentialSaturationMoisture{scalar_type(ExponentialSaturationMoisture, s)}(s)
ExponentialSaturationMoisture(; shape::Real) = ExponentialSaturationMoisture(shape)

"""
    DualMonodMoisture(; km_water_fc, km_air, w_min, w_amp, a_min, a_amp)
    DualMonodMoisture(km_water_fc, km_air, w_min, w_amp, a_min, a_amp)

Parameterize `VISIT` / `VISIT-UT`'s Liebig minimum ``\\min(f_w(\\theta_{\\mathrm{liq}}), f_a(\\theta_{\\mathrm{air}}))``
of liquid-water and air-porosity Michaelis–Menten curves (`src/soilpro.c:160-185`).
"""
struct DualMonodMoisture{FT<:Real} <: AbstractMoistureScalar
    km_water_fc::FT
    km_air::FT
    w_min::FT
    w_amp::FT
    a_min::FT
    a_amp::FT
    function DualMonodMoisture{FT}(fields::Vararg{Any,6}) where {FT<:Real}
        m = new{FT}(continuous_fields(FT, DualMonodMoisture{FT}, fields)...)
        primal_value(m.km_water_fc) > 0 && primal_value(m.km_air) > 0 ||
            throw(ArgumentError("DualMonodMoisture requires positive half-saturation constants"))
        return m
    end
end
DualMonodMoisture(fields::Vararg{Real,6}) =
    DualMonodMoisture{scalar_type(DualMonodMoisture, fields...)}(fields...)
DualMonodMoisture(; km_water_fc::Real, km_air::Real, w_min::Real, w_amp::Real, a_min::Real, a_amp::Real) =
    DualMonodMoisture(km_water_fc, km_air, w_min, w_amp, a_min, a_amp)

"""
    PrecipitationMoisture(gamma)
    PrecipitationMoisture(; gamma)

Parameterize Yasso's precipitation-driven moisture modifier ``1 - \\exp(-\\gamma P)``
(`JSBACH` `mo_carbon_process.f90:1072`) with `gamma` [yr m⁻¹] acting on `env.precip_rate`.
"""
struct PrecipitationMoisture{FT<:Real} <: AbstractMoistureScalar
    gamma::FT
    function PrecipitationMoisture{FT}(fields::Vararg{Any,1}) where {FT<:Real}
        m = new{FT}(continuous_fields(FT, PrecipitationMoisture{FT}, fields)...)
        primal_value(m.gamma) > 0 ||
            throw(ArgumentError("PrecipitationMoisture gamma must be positive"))
        return m
    end
end
PrecipitationMoisture(g::Real) =
    PrecipitationMoisture{scalar_type(PrecipitationMoisture, g)}(g)
PrecipitationMoisture(; gamma::Real) = PrecipitationMoisture(gamma)

"""
    FreezeStepLinearMoisture(; t_freeze, frozen_w, opt_w, f_min, f_max)
    FreezeStepLinearMoisture(t_freeze, frozen_w, opt_w, f_min, f_max)

Parameterize `iMAPLE`'s discontinuous freeze-gated moisture ramp (`soilbgc.f:204-215`),
which replaces water-filled pore space `w` by `frozen_w` whenever `env.t_soil ≤ t_freeze`.
"""
struct FreezeStepLinearMoisture{FT<:Real} <: AbstractMoistureScalar
    t_freeze::FT
    frozen_w::FT
    opt_w::FT
    f_min::FT
    f_max::FT
    function FreezeStepLinearMoisture{FT}(fields::Vararg{Any,5}) where {FT<:Real}
        m = new{FT}(continuous_fields(FT, FreezeStepLinearMoisture{FT}, fields)...)
        primal_value(m.opt_w) > 0 && 0 <= primal_value(m.f_min) <= primal_value(m.f_max) ||
            throw(ArgumentError("FreezeStepLinearMoisture requires opt_w > 0 and 0 ≤ f_min ≤ f_max"))
        return m
    end
end
FreezeStepLinearMoisture(fields::Vararg{Real,5}) =
    FreezeStepLinearMoisture{scalar_type(FreezeStepLinearMoisture, fields...)}(fields...)
FreezeStepLinearMoisture(; t_freeze::Real, frozen_w::Real, opt_w::Real, f_min::Real, f_max::Real) =
    FreezeStepLinearMoisture(t_freeze, frozen_w, opt_w, f_min, f_max)

"""
    CenturyWFPSMoisture(; w_opt_pct=60.0, gauss_denom=800.0, quad_a2=0.000371, quad_a1=-0.0748, quad_a0=4.13)
    CenturyWFPSMoisture(w_opt_pct, gauss_denom, quad_a2, quad_a1, quad_a0)

Parameterize Friend et al. (1997) / Parton et al. (1993) CENTURY unimodal water-filled
pore-space response (`LPJ-GUESS` `somdynam.cpp:398-403`, `IBIS` `stats.f:560-564`):
Gaussian ``\\exp(-(w_{\\%} - w_{\\mathrm{opt}}) ^ 2 / d_g)`` below `w_opt_pct` (%) joined to
quadratic ``a_2 w_{\\%}^2 + a_1 w_{\\%} + a_0`` above `w_opt_pct` (`~0.36` at saturation).
"""
struct CenturyWFPSMoisture{FT<:Real} <: AbstractMoistureScalar
    w_opt_pct::FT
    gauss_denom::FT
    quad_a2::FT
    quad_a1::FT
    quad_a0::FT
    function CenturyWFPSMoisture{FT}(fields::Vararg{Any,5}) where {FT<:Real}
        m = new{FT}(continuous_fields(FT, CenturyWFPSMoisture{FT}, fields)...)
        0 < primal_value(m.w_opt_pct) <= 100 && primal_value(m.gauss_denom) > 0 ||
            throw(ArgumentError("CenturyWFPSMoisture requires w_opt_pct in (0, 100] and gauss_denom > 0"))
        return m
    end
end
CenturyWFPSMoisture(fields::Vararg{Real,5}) =
    CenturyWFPSMoisture{scalar_type(CenturyWFPSMoisture, fields...)}(fields...)
CenturyWFPSMoisture(;
    w_opt_pct::Real = _SOIL_DEFAULTS.century_wfps.w_opt_pct_f64,
    gauss_denom::Real = _SOIL_DEFAULTS.century_wfps.gauss_denom_f64,
    quad_a2::Real = _SOIL_DEFAULTS.century_wfps.quad_a2_f64,
    quad_a1::Real = _SOIL_DEFAULTS.century_wfps.quad_a1_f64,
    quad_a0::Real = _SOIL_DEFAULTS.century_wfps.quad_a0_f64,
) = CenturyWFPSMoisture(w_opt_pct, gauss_denom, quad_a2, quad_a1, quad_a0)

"""
    DiffusiveBellMoisture(; theta_half=0.20, d_oa=1.67, o2_air_fraction=0.2095,
        porosity_exponent=4/3, km_o2=0.00298)
    DiffusiveBellMoisture(theta_half, d_oa, o2_air_fraction, porosity_exponent, km_o2)

Parameterize the smooth unimodal pore-diffusion moisture response derived from Davidson et
al. (2012) and `ClimaLand.jl` (`co2_parameterizations.jl`): liquid-film substrate diffusion
``\\theta_{\\mathrm{liq}}^3 / (\\theta_{1/2}^3 + \\theta_{\\mathrm{liq}}^3)`` multiplied by
Millington–Quirk air-filled pore oxygen limitation
``D_{oa} f_{\\mathrm{O_2}} \\theta_{\\mathrm{air}}^p / (k_{M,\\mathrm{O_2}} + D_{oa} f_{\\mathrm{O_2}} \\theta_{\\mathrm{air}}^p)``,
normalized by its unfrozen peak on ``(0, \\theta_{\\mathrm{sat}})`` so ``f_W \\in [0, 1]``
vanishes at both desiccation (`θ_liq == 0`) and saturation (`θ_air == 0`) without kinks.
"""
struct DiffusiveBellMoisture{FT<:Real} <: AbstractMoistureScalar
    theta_half::FT
    d_oa::FT
    o2_air_fraction::FT
    porosity_exponent::FT
    km_o2::FT
    function DiffusiveBellMoisture{FT}(fields::Vararg{Any,5}) where {FT<:Real}
        m = new{FT}(continuous_fields(FT, DiffusiveBellMoisture{FT}, fields)...)
        primal_value(m.theta_half) > 0 && primal_value(m.d_oa) > 0 &&
            primal_value(m.o2_air_fraction) > 0 &&
            primal_value(m.porosity_exponent) > 0 && primal_value(m.km_o2) > 0 ||
            throw(ArgumentError("DiffusiveBellMoisture requires strictly positive parameters"))
        return m
    end
end
DiffusiveBellMoisture(fields::Vararg{Real,5}) =
    DiffusiveBellMoisture{scalar_type(DiffusiveBellMoisture, fields...)}(fields...)
function DiffusiveBellMoisture(;
    theta_half::Real = _SOIL_DEFAULTS.diffusive_bell.theta_half_f64,
    d_oa::Real = oftype(theta_half, _srat(typeof(theta_half), _SOIL_DEFAULTS.diffusive_bell.d_oa)),
    o2_air_fraction::Real = oftype(theta_half, _srat(typeof(theta_half), _SOIL_DEFAULTS.diffusive_bell.o2_air_fraction)),
    porosity_exponent::Real = oftype(theta_half, _srat(typeof(theta_half), _SOIL_DEFAULTS.diffusive_bell.porosity_exponent)),
    km_o2::Real = oftype(theta_half, _srat(typeof(theta_half), _SOIL_DEFAULTS.diffusive_bell.km_o2)),
)
    return DiffusiveBellMoisture(theta_half, d_oa, o2_air_fraction, porosity_exponent, km_o2)
end

"""
    moisture_scalar(law::AbstractMoistureScalar, env::SoilEnvironment)

Evaluate the dimensionless soil-moisture decomposition modifier `law` for `env`.
"""
@inline moisture_scalar(::NoMoistureScalar, env::SoilEnvironment) = one(env.theta_liq)

@inline function moisture_scalar(m::LogMatricPotentialMoisture, env::SoilEnvironment)
    require_same_precision(moisture_scalar, m, env)
    psi = primal_min(env.psi_mpa, m.psi_max)
    primal_value(psi) <= primal_value(m.psi_min) && return zero(psi)
    ratio = log(m.psi_min / psi) / log(m.psi_min / m.psi_max)
    return primal_clamp(ratio, zero(ratio), one(ratio))
end

@inline function moisture_scalar(m::QuadraticWFPSMoisture, env::SoilEnvironment)
    require_same_precision(moisture_scalar, m, env)
    w = water_filled_pore_space(env; include_ice = false)
    poly = m.a2 * w * w + m.a1 * w + m.a0
    return primal_clamp(poly, m.f_min, m.f_max)
end

@inline function moisture_scalar(m::CubicAvailableWFPSMoisture, env::SoilEnvironment)
    require_same_precision(moisture_scalar, m, env)
    eps_p = oftype(env.theta_sat, 1) / oftype(env.theta_sat, 1000000)
    avail_sat = primal_max(env.theta_sat - env.theta_ice, eps_p)
    w = primal_clamp(env.theta_liq / avail_sat, zero(avail_sat), one(avail_sat))
    poly = m.c0 + w * (m.c1 + w * (m.c2 + w * m.c3))
    return primal_clamp(poly, m.f_min, m.f_max)
end

@inline function moisture_scalar(m::PiecewiseTentMoisture, env::SoilEnvironment)
    require_same_precision(moisture_scalar, m, env)
    s = water_filled_pore_space(env; include_ice = m.include_ice)
    s_wilt = env.theta_wilt / env.theta_sat
    half = inv(one(s) + one(s))
    s_opt = half * (one(s) + s_wilt)
    s_min = m.wilt_min_mult * s_wilt
    if primal_value(s) > primal_value(s_opt)
        return primal_max(zero(s), (m.f_dry + m.slope_dry) - m.slope_wet * (s - s_opt))
    elseif primal_value(s) > primal_value(s_min)
        return m.f_dry + m.slope_dry * (s - s_min) / (s_opt - s_min)
    else
        return oftype(s, m.f_dry)
    end
end

@inline function moisture_scalar(m::ExponentialSaturationMoisture, env::SoilEnvironment)
    require_same_precision(moisture_scalar, m, env)
    w = water_filled_pore_space(env; include_ice = false)
    return (-expm1(-m.shape * w)) / (-expm1(-m.shape))
end

@inline function moisture_scalar(m::DualMonodMoisture, env::SoilEnvironment)
    require_same_precision(moisture_scalar, m, env)
    sw = primal_max(env.theta_liq, zero(env.theta_liq))
    air = air_filled_porosity(env)
    denom_w = m.km_water_fc * env.theta_fc + sw
    fw = primal_value(denom_w) > 0 ? (m.w_min + m.w_amp * sw / denom_w) : oftype(denom_w, m.w_min)
    fa = m.a_min + m.a_amp * air / (m.km_air + air)
    return primal_min(fw, fa)
end

@inline function moisture_scalar(m::PrecipitationMoisture, env::SoilEnvironment)
    require_same_precision(moisture_scalar, m, env)
    p_pos = primal_max(env.precip_rate, zero(env.precip_rate))
    return -expm1(-m.gamma * p_pos)
end

@inline function moisture_scalar(m::FreezeStepLinearMoisture, env::SoilEnvironment)
    require_same_precision(moisture_scalar, m, env)
    w = water_filled_pore_space(env; include_ice = false)
    w_eff = primal_value(env.t_soil) > primal_value(m.t_freeze) ? w : oftype(w, m.frozen_w)
    lin = m.f_min + (m.f_max - m.f_min) * (w_eff / m.opt_w)
    return primal_clamp(lin, m.f_min, m.f_max)
end

@inline function moisture_scalar(m::CenturyWFPSMoisture, env::SoilEnvironment)
    require_same_precision(moisture_scalar, m, env)
    w_pct = oftype(m.w_opt_pct, 100) * water_filled_pore_space(env; include_ice = false)
    if primal_value(w_pct) < primal_value(m.w_opt_pct)
        dw = w_pct - m.w_opt_pct
        return exp(-(dw * dw) / m.gauss_denom)
    else
        poly = m.quad_a0 + w_pct * (m.quad_a1 + w_pct * m.quad_a2)
        return primal_clamp(poly, zero(poly), one(poly))
    end
end

function _diffusive_bell_peak(
    kl::T, ko::T, c::T, p::T, nu::T,
) where {T<:Real}
    P = primal_float_type(T)
    kl_p = primal_value(kl)
    ko_p = primal_value(ko)
    c_p = primal_value(c)
    p_p = primal_value(p)
    nu_p = primal_value(nu)
    lo = zero(P)
    hi = nu_p
    half_p = inv(P(2))
    for _ in 1:48
        mid = half_p * (lo + hi)
        u_m = nu_p - mid
        h_m = P(3) * kl_p * u_m * (ko_p + c_p * (u_m ^ p_p)) -
              p_p * ko_p * mid * (kl_p + mid ^ 3)
        if h_m > zero(P)
            lo = mid
        else
            hi = mid
        end
    end
    th = T(half_p * (lo + hi))
    eps_margin = T(eps(P)) * nu
    for _ in 1:5
        u = nu - th
        up = u ^ p
        th3 = th * th * th
        h = oftype(th, 3) * kl * u * (ko + c * up) - p * ko * th * (kl + th3)
        dh = -oftype(th, 3) * kl * (ko + (p + one(p)) * c * up) -
             p * ko * (kl + oftype(th, 4) * th3)
        th = primal_clamp(th - h / dh, eps_margin, nu - eps_margin)
    end
    u_opt = nu - th
    th3_opt = th * th * th
    sup_opt = c * (u_opt ^ p)
    return (th3_opt / (kl + th3_opt)) * (sup_opt / (ko + sup_opt))
end

@inline function moisture_scalar(m::DiffusiveBellMoisture, env::SoilEnvironment)
    require_same_precision(moisture_scalar, m, env)
    th_l = primal_max(env.theta_liq, zero(env.theta_liq))
    th_a = air_filled_porosity(env)
    T = promote_type(typeof(m.theta_half), typeof(th_l), typeof(th_a), typeof(env.theta_sat))
    (primal_value(th_l) <= 0 || primal_value(th_a) <= 0) && return zero(T)
    kl = T(m.theta_half * m.theta_half * m.theta_half)
    ko = T(m.km_o2)
    c = T(m.d_oa * m.o2_air_fraction)
    p = T(m.porosity_exponent)
    nu = T(env.theta_sat)
    th3 = T(th_l) * T(th_l) * T(th_l)
    sup = c * (T(th_a) ^ p)
    raw = (th3 / (kl + th3)) * (sup / (ko + sup))
    peak = _diffusive_bell_peak(kl, ko, c, p, nu)
    return primal_clamp(raw / peak, zero(T), one(T))
end

"""
    AbstractOxygenScalar

Supertype for dimensionless pore-space oxygen decomposition modifiers evaluated via
[`oxygen_scalar`](@ref).
"""
abstract type AbstractOxygenScalar <: AbstractSoilScalar end

"""
    NoOxygenScalar()

Disable oxygen limitation (`f_O2 == 1`).
"""
struct NoOxygenScalar <: AbstractOxygenScalar end

"""
    PrescribedOxygenScalar()

Read `env.o2_scalar` clamped to `[0, 1]` directly (`CLM6.0` / `E3SM` `o_scalar` interface).
"""
struct PrescribedOxygenScalar <: AbstractOxygenScalar end

"""
    PoreSpaceMonodOxygen(; d_oa, o2_air_fraction, porosity_exponent, km_o2)
    PoreSpaceMonodOxygen(d_oa, o2_air_fraction, porosity_exponent, km_o2)

Parameterize Millington–Quirk / `DAMM` pore-gas oxygen Michaelis–Menten limitation
``D_{oa} O_{2,\\mathrm{air}} \\theta_a^p / (k_{M,\\mathrm{O_2}} + D_{oa} O_{2,\\mathrm{air}} \\theta_a^p)``
from air-filled porosity ``\\theta_a`` (`ClimaLand.jl` `co2_parameterizations.jl`).
"""
struct PoreSpaceMonodOxygen{FT<:Real} <: AbstractOxygenScalar
    d_oa::FT
    o2_air_fraction::FT
    porosity_exponent::FT
    km_o2::FT
    function PoreSpaceMonodOxygen{FT}(fields::Vararg{Any,4}) where {FT<:Real}
        o = new{FT}(continuous_fields(FT, PoreSpaceMonodOxygen{FT}, fields)...)
        primal_value(o.d_oa) > 0 && primal_value(o.o2_air_fraction) >= 0 &&
            primal_value(o.porosity_exponent) > 0 && primal_value(o.km_o2) > 0 ||
            throw(ArgumentError("PoreSpaceMonodOxygen requires positive d_oa, porosity_exponent, km_o2 and nonnegative o2_air_fraction"))
        return o
    end
end
PoreSpaceMonodOxygen(fields::Vararg{Real,4}) =
    PoreSpaceMonodOxygen{scalar_type(PoreSpaceMonodOxygen, fields...)}(fields...)
PoreSpaceMonodOxygen(; d_oa::Real, o2_air_fraction::Real, porosity_exponent::Real, km_o2::Real) =
    PoreSpaceMonodOxygen(d_oa, o2_air_fraction, porosity_exponent, km_o2)

"""
    oxygen_scalar(law::AbstractOxygenScalar, env::SoilEnvironment)

Evaluate the dimensionless oxygen decomposition modifier `law` for `env`.
"""
@inline oxygen_scalar(::NoOxygenScalar, env::SoilEnvironment) = one(env.theta_liq)
@inline oxygen_scalar(::PrescribedOxygenScalar, env::SoilEnvironment) =
    primal_clamp(env.o2_scalar, zero(env.o2_scalar), one(env.o2_scalar))

@inline function oxygen_scalar(o::PoreSpaceMonodOxygen, env::SoilEnvironment)
    require_same_precision(oxygen_scalar, o, env)
    air = air_filled_porosity(env)
    air_p = primal_value(air)
    if air_p <= 0
        if iszero(air_p) && primal_value(o.porosity_exponent) == 1
            supply_lin = o.d_oa * o.o2_air_fraction * air
            return supply_lin / (o.km_o2 + supply_lin)
        end
        return zero(air + o.d_oa)
    end
    supply = o.d_oa * o.o2_air_fraction * (air ^ o.porosity_exponent)
    return supply / (o.km_o2 + supply)
end

"""
    AbstractRateModifier

Supertype for combined environmental rate modifiers ``\\xi(\\mathrm{env})`` evaluated via
[`environmental_modifier`](@ref).
"""
abstract type AbstractRateModifier <: AbstractSoilScalar end

"""
    MultiplicativeModifier(; temperature, moisture=NoMoistureScalar(),
        oxygen=NoOxygenScalar(), routing=SoilTempRouting())
    MultiplicativeModifier(temperature, moisture, oxygen, routing)

Compose separable rate scalars as ``\\xi = f_T(\\mathrm{routing}(\\mathrm{env})) \\cdot f_W(\\mathrm{env}) \\cdot f_{\\mathrm{O_2}}(\\mathrm{env})``.
"""
struct MultiplicativeModifier{
    TT<:AbstractTemperatureScalar,
    MW<:AbstractMoistureScalar,
    OX<:AbstractOxygenScalar,
    RT<:AbstractTemperatureRouting,
} <: AbstractRateModifier
    temperature::TT
    moisture::MW
    oxygen::OX
    routing::RT
    function MultiplicativeModifier(
        temperature::TT, moisture::MW, oxygen::OX, routing::RT,
    ) where {
        TT<:AbstractTemperatureScalar,
        MW<:AbstractMoistureScalar,
        OX<:AbstractOxygenScalar,
        RT<:AbstractTemperatureRouting,
    }
        require_same_precision(MultiplicativeModifier, temperature, moisture, oxygen, routing)
        return new{TT,MW,OX,RT}(temperature, moisture, oxygen, routing)
    end
end
MultiplicativeModifier(
    temperature::AbstractTemperatureScalar,
    moisture::AbstractMoistureScalar = NoMoistureScalar(),
    oxygen::AbstractOxygenScalar = NoOxygenScalar(),
) = MultiplicativeModifier(temperature, moisture, oxygen, SoilTempRouting())

MultiplicativeModifier(;
    temperature::AbstractTemperatureScalar,
    moisture::AbstractMoistureScalar = NoMoistureScalar(),
    oxygen::AbstractOxygenScalar = NoOxygenScalar(),
    routing::AbstractTemperatureRouting = SoilTempRouting(),
) = MultiplicativeModifier(temperature, moisture, oxygen, routing)

"""
    CappedModifier(base, cap)
    CappedModifier(; base, cap)

Clamp an [`AbstractRateModifier`](@ref) `base` to `[0, cap]`, reproducing `LPJmL`'s
combined ``\\min(1, f_T \\cdot f_W)`` SOM cap (`littersom.c:115-116`).
"""
struct CappedModifier{M<:AbstractRateModifier,FT<:Real} <: AbstractRateModifier
    base::M
    cap::FT
    function CappedModifier(base::M, cap::Real) where {M<:AbstractRateModifier}
        FT = scalar_type(CappedModifier, cap)
        require_same_precision(CappedModifier, base, FT(cap))
        is_finite_scalar(cap) || throw(ArgumentError("CappedModifier cap must be finite"))
        primal_value(cap) > 0 || throw(ArgumentError("CappedModifier cap must be positive"))
        return new{M,FT}(base, FT(cap))
    end
end
CappedModifier(; base::AbstractRateModifier, cap::Real) = CappedModifier(base, cap)

"""
    environmental_modifier(modifier::AbstractRateModifier, env::SoilEnvironment)

Evaluate combined dimensionless decomposition rate scaling ``\\xi(\\mathrm{env})``.
"""
@inline function environmental_modifier(m::MultiplicativeModifier, env::SoilEnvironment)
    require_same_precision(environmental_modifier, m, env)
    return temperature_scalar(m.temperature, env, m.routing) *
           moisture_scalar(m.moisture, env) *
           oxygen_scalar(m.oxygen, env)
end

@inline function environmental_modifier(m::CappedModifier, env::SoilEnvironment)
    require_same_precision(environmental_modifier, m, env)
    val = environmental_modifier(m.base, env)
    return primal_clamp(val, zero(val), m.cap)
end

@inline _modifier_routing(m::MultiplicativeModifier) = m.routing
@inline _modifier_routing(m::CappedModifier) = _modifier_routing(m.base)
@inline _modifier_routing(::AbstractRateModifier) = SoilTempRouting()
