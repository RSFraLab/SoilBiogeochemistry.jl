"""
    AbstractTemperatureScalar

Supertype for dimensionless soil decomposition temperature modifiers evaluated via
[`temperature_scalar`](@ref).
"""
abstract type AbstractTemperatureScalar <: AbstractSoilScalar end

"""
    ConstantTempScalar(value)
    ConstantTempScalar(; value)

Return a temperature-independent decomposition scalar `value` (use `1.0` for the
temperature-null structural baseline).
"""
struct ConstantTempScalar{FT<:Real} <: AbstractTemperatureScalar
    value::FT
    function ConstantTempScalar{FT}(fields::Vararg{Any,1}) where {FT<:Real}
        s = new{FT}(continuous_fields(FT, ConstantTempScalar{FT}, fields)...)
        is_finite_scalar(s.value) && primal_value(s.value) >= 0 ||
            throw(ArgumentError("ConstantTempScalar value must be finite and nonnegative"))
        return s
    end
end
ConstantTempScalar(v::Real) = ConstantTempScalar{scalar_type(ConstantTempScalar, v)}(v)
ConstantTempScalar(; value::Real) = ConstantTempScalar(value)

"""
    Q10TempScalar(; q10, t_ref, t_freeze=t_ref, q10_frozen=q10)
    Q10TempScalar(q10, t_ref, t_freeze, q10_frozen)

Parameterize a piecewise ``Q_{10}`` temperature scalar (`CLM6.0`, `E3SM`, `JULES`
`l_q10=.true.`, `EDv3`):
``Q_{10}^{(T - T_{\\mathrm{ref}})/10}`` for ``T \\ge T_{\\mathrm{freeze}}``, joined
continuously to ``Q_{10,\\mathrm{froz}}^{(T - T_{\\mathrm{freeze}})/10}`` below
`t_freeze` [K].
"""
struct Q10TempScalar{FT<:Real} <: AbstractTemperatureScalar
    q10::FT
    t_ref::FT
    t_freeze::FT
    q10_frozen::FT
    function Q10TempScalar{FT}(fields::Vararg{Any,4}) where {FT<:Real}
        s = new{FT}(continuous_fields(FT, Q10TempScalar{FT}, fields)...)
        primal_value(s.q10) > 0 && primal_value(s.q10_frozen) > 0 &&
            primal_value(s.t_ref) > 0 && primal_value(s.t_freeze) > 0 ||
            throw(ArgumentError("Q10TempScalar requires positive q10, q10_frozen, t_ref, and t_freeze"))
        return s
    end
end
Q10TempScalar(fields::Vararg{Real,4}) =
    Q10TempScalar{scalar_type(Q10TempScalar, fields...)}(fields...)
Q10TempScalar(; q10::Real, t_ref::Real, t_freeze::Real = t_ref, q10_frozen::Real = q10) =
    Q10TempScalar(q10, t_ref, t_freeze, q10_frozen)

"""
    ArrheniusTempScalar(; activation_energy, t_ref, gas_constant)
    ArrheniusTempScalar(activation_energy, t_ref, gas_constant)

Parameterize a standard Arrhenius temperature scalar
``\\exp[(E_a / R)(T_{\\mathrm{ref}}^{-1} - T^{-1})]`` normalized to `1` at `t_ref` [K],
with `activation_energy` [J mol⁻¹] and `gas_constant` [J mol⁻¹ K⁻¹].
"""
struct ArrheniusTempScalar{FT<:Real} <: AbstractTemperatureScalar
    activation_energy::FT
    t_ref::FT
    gas_constant::FT
    function ArrheniusTempScalar{FT}(fields::Vararg{Any,3}) where {FT<:Real}
        s = new{FT}(continuous_fields(FT, ArrheniusTempScalar{FT}, fields)...)
        is_finite_scalar(s.activation_energy) && primal_value(s.t_ref) > 0 &&
            primal_value(s.gas_constant) > 0 ||
            throw(ArgumentError("ArrheniusTempScalar requires finite activation_energy and positive t_ref, gas_constant"))
        return s
    end
end
ArrheniusTempScalar(fields::Vararg{Real,3}) =
    ArrheniusTempScalar{scalar_type(ArrheniusTempScalar, fields...)}(fields...)
ArrheniusTempScalar(; activation_energy::Real, t_ref::Real, gas_constant::Real) =
    ArrheniusTempScalar(activation_energy, t_ref, gas_constant)

"""
    PeakedArrheniusTempScalar(; activation_energy, deactivation_energy, entropy, t_ref, gas_constant)
    PeakedArrheniusTempScalar(activation_energy, deactivation_energy, entropy, t_ref, gas_constant)

Parameterize an Arrhenius temperature scalar with high-temperature enzyme deactivation
(`ICON-Land` / `QUINCY` SSM `mo_q_sb_rate_modifier.f90:179`), normalized to `1` at `t_ref` [K].
"""
struct PeakedArrheniusTempScalar{FT<:Real} <: AbstractTemperatureScalar
    activation_energy::FT
    deactivation_energy::FT
    entropy::FT
    t_ref::FT
    gas_constant::FT
    function PeakedArrheniusTempScalar{FT}(fields::Vararg{Any,5}) where {FT<:Real}
        s = new{FT}(continuous_fields(FT, PeakedArrheniusTempScalar{FT}, fields)...)
        is_finite_scalar(s.activation_energy) && is_finite_scalar(s.deactivation_energy) &&
            is_finite_scalar(s.entropy) && primal_value(s.t_ref) > 0 &&
            primal_value(s.gas_constant) > 0 ||
            throw(ArgumentError("PeakedArrheniusTempScalar requires finite energies/entropy and positive t_ref, gas_constant"))
        return s
    end
end
PeakedArrheniusTempScalar(fields::Vararg{Real,5}) =
    PeakedArrheniusTempScalar{scalar_type(PeakedArrheniusTempScalar, fields...)}(fields...)
PeakedArrheniusTempScalar(; activation_energy::Real, deactivation_energy::Real, entropy::Real, t_ref::Real, gas_constant::Real) =
    PeakedArrheniusTempScalar(activation_energy, deactivation_energy, entropy, t_ref, gas_constant)

"""
    LloydTaylorTempScalar(; e0, t_ref, t_0, t_min, floor_value=zero(e0))
    LloydTaylorTempScalar(e0, t_ref, t_0, t_min, floor_value)

Parameterize the Lloyd & Taylor (1994) soil respiration scalar (`CABLE-POP`, `LPJ-EOSIM`,
`LPJmL`, `LPX-Bern`, `VISIT`):
``f_{\\mathrm{floor}} + (1 - f_{\\mathrm{floor}}) \\exp\\big[E_0 \\big((T_{\\mathrm{ref}} - T_0)^{-1} - (\\max(T, T_{\\min}) - T_0)^{-1}\\big)\\big]``.
Temperatures `t_ref`, `t_0`, and `t_min` are in K with `t_ref > t_0` and `t_min > t_0`.
"""
struct LloydTaylorTempScalar{FT<:Real} <: AbstractTemperatureScalar
    e0::FT
    t_ref::FT
    t_0::FT
    t_min::FT
    floor_value::FT
    function LloydTaylorTempScalar{FT}(fields::Vararg{Any,5}) where {FT<:Real}
        s = new{FT}(continuous_fields(FT, LloydTaylorTempScalar{FT}, fields)...)
        primal_value(s.t_ref) > primal_value(s.t_0) &&
            primal_value(s.t_min) > primal_value(s.t_0) &&
            0 <= primal_value(s.floor_value) <= 1 ||
            throw(ArgumentError("LloydTaylorTempScalar requires t_ref > t_0, t_min > t_0, and floor_value in [0, 1]"))
        return s
    end
end
LloydTaylorTempScalar(fields::Vararg{Real,5}) =
    LloydTaylorTempScalar{scalar_type(LloydTaylorTempScalar, fields...)}(fields...)
LloydTaylorTempScalar(; e0::Real, t_ref::Real, t_0::Real, t_min::Real, floor_value::Real = zero(e0)) =
    LloydTaylorTempScalar(e0, t_ref, t_0, t_min, floor_value)

"""
    TanhQ10TempScalar(; q10_base, q10_amp, t_inflect, t_width, t_ref, t_freeze_gate, freeze_factor)
    TanhQ10TempScalar(q10_base, q10_amp, t_inflect, t_width, t_ref, t_freeze_gate, freeze_factor)

Parameterize `CLASSIC`'s temperature-dependent ``Q_{10}(T) = q_{\\mathrm{base}} + q_{\\mathrm{amp}} \\tanh((T_{\\mathrm{inflect}} - T)/T_{\\mathrm{width}})``
formulation (`heterotrophicRespirationMod.f90:223-250`) with multiplicative step factor
`freeze_factor` applied when `T ≤ t_freeze_gate` [K].
"""
struct TanhQ10TempScalar{FT<:Real} <: AbstractTemperatureScalar
    q10_base::FT
    q10_amp::FT
    t_inflect::FT
    t_width::FT
    t_ref::FT
    t_freeze_gate::FT
    freeze_factor::FT
    function TanhQ10TempScalar{FT}(fields::Vararg{Any,7}) where {FT<:Real}
        s = new{FT}(continuous_fields(FT, TanhQ10TempScalar{FT}, fields)...)
        primal_value(s.q10_base - abs(s.q10_amp)) > 0 &&
            primal_value(s.t_width) > 0 && primal_value(s.freeze_factor) >= 0 ||
            throw(ArgumentError("TanhQ10TempScalar requires positive effective Q10, t_width > 0, and freeze_factor ≥ 0"))
        return s
    end
end
TanhQ10TempScalar(fields::Vararg{Real,7}) =
    TanhQ10TempScalar{scalar_type(TanhQ10TempScalar, fields...)}(fields...)
TanhQ10TempScalar(; q10_base::Real, q10_amp::Real, t_inflect::Real, t_width::Real,
    t_ref::Real, t_freeze_gate::Real, freeze_factor::Real) =
    TanhQ10TempScalar(q10_base, q10_amp, t_inflect, t_width, t_ref, t_freeze_gate, freeze_factor)

"""
    CappedExponentialTempScalar(; log_q10, t_cap, cap_value)
    CappedExponentialTempScalar(log_q10, t_cap, cap_value)

Parameterize `ORCHIDEE` / `ORCHIDEEv3`'s capped exponential temperature response
``\\min(c_{\\max}, \\exp[\\lambda (T - T_{\\mathrm{cap}})/10])`` (`stomate_soil_carbon_discretization.f90:2552`),
which zeroes ``\\partial f_T / \\partial T`` above `t_cap` [K].
"""
struct CappedExponentialTempScalar{FT<:Real} <: AbstractTemperatureScalar
    log_q10::FT
    t_cap::FT
    cap_value::FT
    function CappedExponentialTempScalar{FT}(fields::Vararg{Any,3}) where {FT<:Real}
        s = new{FT}(continuous_fields(FT, CappedExponentialTempScalar{FT}, fields)...)
        primal_value(s.t_cap) > 0 && primal_value(s.cap_value) > 0 ||
            throw(ArgumentError("CappedExponentialTempScalar requires positive t_cap and cap_value"))
        return s
    end
end
CappedExponentialTempScalar(fields::Vararg{Real,3}) =
    CappedExponentialTempScalar{scalar_type(CappedExponentialTempScalar, fields...)}(fields...)
CappedExponentialTempScalar(; log_q10::Real, t_cap::Real, cap_value::Real) =
    CappedExponentialTempScalar(log_q10, t_cap, cap_value)

"""
    ClippedLinearTempScalar(; t_low, t_high, f_low, f_high)
    ClippedLinearTempScalar(t_low, t_high, f_low, f_high)

Parameterize CASA's clipped linear soil temperature ramp (`iMAPLE` `soilbgc.f:181`, `ENT`)
interpolating linearly from `f_low` at `t_low` [K] to `f_high` at `t_high` [K] and
clamping flat outside `[t_low, t_high]`.
"""
struct ClippedLinearTempScalar{FT<:Real} <: AbstractTemperatureScalar
    t_low::FT
    t_high::FT
    f_low::FT
    f_high::FT
    function ClippedLinearTempScalar{FT}(fields::Vararg{Any,4}) where {FT<:Real}
        s = new{FT}(continuous_fields(FT, ClippedLinearTempScalar{FT}, fields)...)
        primal_value(s.t_high) > primal_value(s.t_low) &&
            primal_value(s.f_low) >= 0 && primal_value(s.f_high) >= primal_value(s.f_low) ||
            throw(ArgumentError("ClippedLinearTempScalar requires t_high > t_low and 0 ≤ f_low ≤ f_high"))
        return s
    end
end
ClippedLinearTempScalar(fields::Vararg{Real,4}) =
    ClippedLinearTempScalar{scalar_type(ClippedLinearTempScalar, fields...)}(fields...)
ClippedLinearTempScalar(; t_low::Real, t_high::Real, f_low::Real, f_high::Real) =
    ClippedLinearTempScalar(t_low, t_high, f_low, f_high)

"""
    GaussianTempScalar(; a1, a2, t_zero)
    GaussianTempScalar(a1, a2, t_zero)

Parameterize Yasso's Gaussian air-temperature response ``\\exp[a_1 (T - T_0) - a_2 (T - T_0)^2]``
(`JSBACH` / `ICON-Land` `mo_carbon_process.f90:1070`).
"""
struct GaussianTempScalar{FT<:Real} <: AbstractTemperatureScalar
    a1::FT
    a2::FT
    t_zero::FT
    function GaussianTempScalar{FT}(fields::Vararg{Any,3}) where {FT<:Real}
        s = new{FT}(continuous_fields(FT, GaussianTempScalar{FT}, fields)...)
        primal_value(s.a2) >= 0 && primal_value(s.t_zero) > 0 ||
            throw(ArgumentError("GaussianTempScalar requires a2 ≥ 0 and t_zero > 0"))
        return s
    end
end
GaussianTempScalar(fields::Vararg{Real,3}) =
    GaussianTempScalar{scalar_type(GaussianTempScalar, fields...)}(fields...)
GaussianTempScalar(; a1::Real, a2::Real, t_zero::Real) =
    GaussianTempScalar(a1, a2, t_zero)

"""
    CominsMcMurtrieTempScalar(; c0, c1, exp_pos, t_max_scale, exp_neg, t_freeze, t_min_decomp, q10_frozen)
    CominsMcMurtrieTempScalar(c0, c1, exp_pos, t_max_scale, exp_neg, t_freeze, t_min_decomp, q10_frozen)

Parameterize `LPJ-GUESS` (`somdynam.cpp:365-389`, Comins & McMurtrie 1993; Parton et al. 1993)
peaked soil-temperature decomposition scalar:
``\\max(0, c_0 + c_1 T_c^{p_1} - (T_c / T_{\\mathrm{scale}})^{p_2})`` for ``T_c = T - T_{\\mathrm{freeze}} > 0``,
joined to frozen-soil ``c_0 Q_{10,\\mathrm{froz}}^{T_c / 10}`` on ``[T_{\\min}, T_{\\mathrm{freeze}}]``
and `0` below `t_min_decomp` [K].
"""
struct CominsMcMurtrieTempScalar{FT<:Real} <: AbstractTemperatureScalar
    c0::FT
    c1::FT
    exp_pos::FT
    t_max_scale::FT
    exp_neg::FT
    t_freeze::FT
    t_min_decomp::FT
    q10_frozen::FT
    function CominsMcMurtrieTempScalar{FT}(fields::Vararg{Any,8}) where {FT<:Real}
        s = new{FT}(continuous_fields(FT, CominsMcMurtrieTempScalar{FT}, fields)...)
        primal_value(s.c0) >= 0 && primal_value(s.c1) >= 0 &&
            primal_value(s.exp_pos) > 0 && primal_value(s.t_max_scale) > 0 &&
            primal_value(s.exp_neg) > 0 && primal_value(s.t_freeze) > 0 &&
            primal_value(s.t_min_decomp) <= primal_value(s.t_freeze) &&
            primal_value(s.q10_frozen) > 0 ||
            throw(ArgumentError("CominsMcMurtrieTempScalar parameters out of physical domain"))
        return s
    end
end
CominsMcMurtrieTempScalar(fields::Vararg{Real,8}) =
    CominsMcMurtrieTempScalar{scalar_type(CominsMcMurtrieTempScalar, fields...)}(fields...)
CominsMcMurtrieTempScalar(;
    c0::Real, c1::Real, exp_pos::Real, t_max_scale::Real, exp_neg::Real,
    t_freeze::Real, t_min_decomp::Real, q10_frozen::Real,
) = CominsMcMurtrieTempScalar(c0, c1, exp_pos, t_max_scale, exp_neg, t_freeze, t_min_decomp, q10_frozen)

"""
    PiecewiseSDGVMTempScalar(; t_freeze=273.15)
    PiecewiseSDGVMTempScalar(t_freeze)

Parameterize `SDGVM`'s piecewise-linear monthly air-temperature decomposition modifier `eot`
with hard sub-zero shutoff (`soil.f:295-318, 1082-1105`): `0` below `t_freeze` [K] and at or
above `t_freeze + 47`, and piecewise linear across `(0, 0.03) -> (10, 0.16) -> (20, 0.50) ->
(30, 0.88) -> (40, 0.96) -> (47, 0.86)` in Celsius above `t_freeze`.
"""
struct PiecewiseSDGVMTempScalar{FT<:Real} <: AbstractTemperatureScalar
    t_freeze::FT
    function PiecewiseSDGVMTempScalar{FT}(fields::Vararg{Any,1}) where {FT<:Real}
        s = new{FT}(continuous_fields(FT, PiecewiseSDGVMTempScalar{FT}, fields)...)
        primal_value(s.t_freeze) > 0 ||
            throw(ArgumentError("PiecewiseSDGVMTempScalar requires t_freeze > 0 [K]"))
        return s
    end
end
PiecewiseSDGVMTempScalar(t_freeze::Real) =
    PiecewiseSDGVMTempScalar{scalar_type(PiecewiseSDGVMTempScalar, t_freeze)}(t_freeze)
PiecewiseSDGVMTempScalar(; t_freeze::Real = 273.15) = PiecewiseSDGVMTempScalar(t_freeze)

"""
    temperature_scalar(law::AbstractTemperatureScalar, temperature::Real)
    temperature_scalar(law::AbstractTemperatureScalar, env::SoilEnvironment, routing=SoilTempRouting())

Evaluate the dimensionless decomposition temperature modifier `law` at `temperature` [K]
or for `env` routed through `routing`.

# Examples
```jldoctest
julia> law = Q10TempScalar(2.0, 283.15, 273.15, 2.0);

julia> temperature_scalar(law, 293.15)
2.0
```
"""
@inline function temperature_scalar(s::ConstantTempScalar, temperature::Real)
    require_same_precision(temperature_scalar, s, temperature)
    T = typeof(s.value + zero(temperature))
    return primal_value(temperature) > 0 ? T(s.value) : T(NaN)
end

@inline function temperature_scalar(s::Q10TempScalar, temperature::Real)
    require_same_precision(temperature_scalar, s, temperature)
    ten = oftype(s.q10, 10)
    above = s.q10 ^ ((temperature - s.t_ref) / ten)
    at_frz = s.q10 ^ ((s.t_freeze - s.t_ref) / ten)
    below = at_frz * (s.q10_frozen ^ ((temperature - s.t_freeze) / ten))
    val = primal_value(temperature) >= primal_value(s.t_freeze) ? above : below
    return primal_value(temperature) > 0 ? val : oftype(val, NaN)
end

@inline function temperature_scalar(s::ArrheniusTempScalar, temperature::Real)
    require_same_precision(temperature_scalar, s, temperature)
    val = exp((s.activation_energy / s.gas_constant) * (inv(s.t_ref) - inv(temperature)))
    return primal_value(temperature) > 0 ? val : oftype(val, NaN)
end

@inline function temperature_scalar(s::PeakedArrheniusTempScalar, temperature::Real)
    require_same_precision(temperature_scalar, s, temperature)
    inh_ref = (s.entropy - s.deactivation_energy / s.t_ref) / s.gas_constant
    inh = (s.entropy - s.deactivation_energy / temperature) / s.gas_constant
    expo = (s.activation_energy / s.gas_constant) * (inv(s.t_ref) - inv(temperature))
    m_ref, neg_ref = primal_value(inh_ref) >= 0 ? (inh_ref, -inh_ref) : (zero(inh_ref), inh_ref)
    m_cur, neg_cur = primal_value(inh) >= 0 ? (inh, -inh) : (zero(inh), inh)
    val = exp(expo + m_ref - m_cur) * ((one(neg_ref) + exp(neg_ref)) / (one(neg_cur) + exp(neg_cur)))
    return primal_value(temperature) > 0 ? val : oftype(val, NaN)
end

@inline function temperature_scalar(s::LloydTaylorTempScalar, temperature::Real)
    require_same_precision(temperature_scalar, s, temperature)
    t_eff = primal_max(temperature, s.t_min)
    lt = exp(s.e0 * (inv(s.t_ref - s.t_0) - inv(t_eff - s.t_0)))
    val = s.floor_value + (one(s.floor_value) - s.floor_value) * lt
    return primal_value(temperature) > 0 ? val : oftype(val, NaN)
end

@inline function temperature_scalar(s::TanhQ10TempScalar, temperature::Real)
    require_same_precision(temperature_scalar, s, temperature)
    ten = oftype(s.q10_base, 10)
    q_eff = s.q10_base + s.q10_amp * tanh((s.t_inflect - temperature) / s.t_width)
    base_val = q_eff ^ ((temperature - s.t_ref) / ten)
    mult = primal_value(temperature) <= primal_value(s.t_freeze_gate) ? s.freeze_factor : one(s.freeze_factor)
    val = base_val * mult
    return primal_value(temperature) > 0 ? val : oftype(val, NaN)
end

@inline function temperature_scalar(s::CappedExponentialTempScalar, temperature::Real)
    require_same_precision(temperature_scalar, s, temperature)
    ten = oftype(s.log_q10, 10)
    raw = exp(s.log_q10 * (temperature - s.t_cap) / ten)
    val = primal_min(raw, s.cap_value)
    return primal_value(temperature) > 0 ? val : oftype(val, NaN)
end

@inline function temperature_scalar(s::ClippedLinearTempScalar, temperature::Real)
    require_same_precision(temperature_scalar, s, temperature)
    frac = (temperature - s.t_low) / (s.t_high - s.t_low)
    lin = s.f_low + (s.f_high - s.f_low) * frac
    val = primal_clamp(lin, s.f_low, s.f_high)
    return primal_value(temperature) > 0 ? val : oftype(val, NaN)
end

@inline function temperature_scalar(s::GaussianTempScalar, temperature::Real)
    require_same_precision(temperature_scalar, s, temperature)
    dt = temperature - s.t_zero
    val = exp(s.a1 * dt - s.a2 * dt * dt)
    return primal_value(temperature) > 0 ? val : oftype(val, NaN)
end

@inline function temperature_scalar(s::CominsMcMurtrieTempScalar, temperature::Real)
    require_same_precision(temperature_scalar, s, temperature)
    tc = temperature - s.t_freeze
    T = typeof(tc + s.c0)
    primal_value(temperature) > 0 || return T(NaN)
    if primal_value(tc) > 0
        poly = s.c0 + s.c1 * (tc ^ s.exp_pos) - ((tc / s.t_max_scale) ^ s.exp_neg)
        return primal_max(poly, zero(T))
    elseif primal_value(temperature) >= primal_value(s.t_min_decomp)
        ten = oftype(s.q10_frozen, 10)
        return T(s.c0 * (s.q10_frozen ^ (tc / ten)))
    else
        return zero(T)
    end
end

@inline function temperature_scalar(s::PiecewiseSDGVMTempScalar, temperature::Real)
    require_same_precision(temperature_scalar, s, temperature)
    tc = temperature - s.t_freeze
    T = typeof(tc)
    P = primal_float_type(T)
    primal_value(temperature) > 0 || return T(NaN)
    tc_val = primal_value(tc)
    if tc_val < 0 || tc_val >= 47
        return zero(T)
    elseif tc_val < 10
        return T(P(3) / P(100) + (P(13) / P(1000)) * tc)
    elseif tc_val < 20
        return T(P(16) / P(100) + (P(34) / P(1000)) * (tc - P(10)))
    elseif tc_val < 30
        return T(P(50) / P(100) + (P(38) / P(1000)) * (tc - P(20)))
    elseif tc_val < 40
        return T(P(88) / P(100) + (P(8) / P(1000)) * (tc - P(30)))
    else
        return T(P(96) / P(100) - (P(10) / P(700)) * (tc - P(40)))
    end
end

@inline function temperature_scalar(
    law::AbstractTemperatureScalar,
    env::SoilEnvironment,
    routing::AbstractTemperatureRouting = SoilTempRouting(),
)
    require_same_precision(temperature_scalar, law, env, routing)
    t_eff = routed_temperature(routing, env)
    ft = temperature_scalar(law, t_eff)
    if routing isa TopLayerFreezeGateRouting
        return primal_value(env.t_top_soil) > primal_value(routing.t_gate) ? ft : zero(ft)
    end
    return ft
end
