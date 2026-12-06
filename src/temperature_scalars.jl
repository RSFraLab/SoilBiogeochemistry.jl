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
        is_finite_scalar(s.q10) && is_finite_scalar(s.q10_frozen) &&
            is_finite_scalar(s.t_ref) && is_finite_scalar(s.t_freeze) &&
            primal_value(s.q10) > 0 && primal_value(s.q10_frozen) > 0 &&
            primal_value(s.t_ref) > 0 && primal_value(s.t_freeze) > 0 ||
            throw(ArgumentError("Q10TempScalar requires finite positive q10, q10_frozen, t_ref, and t_freeze"))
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
        is_finite_scalar(s.activation_energy) && is_finite_scalar(s.t_ref) &&
            is_finite_scalar(s.gas_constant) && primal_value(s.t_ref) > 0 &&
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
            is_finite_scalar(s.entropy) && is_finite_scalar(s.t_ref) &&
            is_finite_scalar(s.gas_constant) && primal_value(s.t_ref) > 0 &&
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
    LloydTaylorTempScalar(; e0, t_ref, t_0, t_min, floor_value=zero(e0), strict_cutoff=false)
    LloydTaylorTempScalar(e0, t_ref, t_0, t_min, floor_value, strict_cutoff=false)

Parameterize the Lloyd & Taylor (1994) soil respiration scalar (`CABLE-POP`, `LPJ-EOSIM`,
`LPJmL`, `LPX-Bern`, `VISIT`):
``f_{\\mathrm{floor}} + (1 - f_{\\mathrm{floor}}) \\exp\\big[E_0 \\big((T_{\\mathrm{ref}} - T_0)^{-1} - (\\max(T, T_{\\min}) - T_0)^{-1}\\big)\\big]``.
Temperatures `t_ref`, `t_0`, and `t_min` are in K with `t_ref > t_0` and `t_min > t_0`.
When `strict_cutoff=true` (`LPJmL-5.10.0` `src/soil/temp_response.c:28-34`), temperatures
strictly below `t_min` return `0` while `T == t_min` retains its formula value.
"""
struct LloydTaylorTempScalar{FT<:Real} <: AbstractTemperatureScalar
    e0::FT
    t_ref::FT
    t_0::FT
    t_min::FT
    floor_value::FT
    strict_cutoff::Bool
    function LloydTaylorTempScalar{FT}(
        e0, t_ref, t_0, t_min, floor_value, strict_cutoff::Bool = false,
    ) where {FT<:Real}
        cfields = continuous_fields(
            FT, LloydTaylorTempScalar{FT}, (e0, t_ref, t_0, t_min, floor_value),
        )
        s = new{FT}(cfields..., strict_cutoff)
        is_finite_scalar(s.e0) && is_finite_scalar(s.t_ref) &&
            is_finite_scalar(s.t_0) && is_finite_scalar(s.t_min) &&
            is_finite_scalar(s.floor_value) &&
            primal_value(s.t_ref) > primal_value(s.t_0) &&
            primal_value(s.t_min) > primal_value(s.t_0) &&
            0 <= primal_value(s.floor_value) <= 1 ||
            throw(ArgumentError("LloydTaylorTempScalar requires finite parameters, t_ref > t_0, t_min > t_0, and floor_value in [0, 1]"))
        return s
    end
end
function LloydTaylorTempScalar(
    e0::Real, t_ref::Real, t_0::Real, t_min::Real, floor_value::Real,
    strict_cutoff::Bool = false,
)
    FT = scalar_type(LloydTaylorTempScalar, e0, t_ref, t_0, t_min, floor_value)
    return LloydTaylorTempScalar{FT}(e0, t_ref, t_0, t_min, floor_value, strict_cutoff)
end
LloydTaylorTempScalar(;
    e0::Real, t_ref::Real, t_0::Real, t_min::Real,
    floor_value::Real = zero(e0), strict_cutoff::Bool = false,
) = LloydTaylorTempScalar(e0, t_ref, t_0, t_min, floor_value, strict_cutoff)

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
PiecewiseSDGVMTempScalar(; t_freeze::Real = _SOIL_DEFAULTS.sdgvm.t_freeze_f64) =
    PiecewiseSDGVMTempScalar(t_freeze)

"""
    FreezingRampGate(; t_freeze=273.15, t_full=t_freeze+5, floor_value=exp(-3.3))
    FreezingRampGate(t_freeze, t_full, floor_value)

Parameterize the continuous sub-5 °C freezing ramp-and-floor decomposition gate of Jacobs,
Geyman, & Frankenberg (2026 PNAS, Eq. 14):
``g(T) = \\max\\big\\{f_{\\mathrm{floor}}, \\min\\big[1, (T - T_{\\mathrm{freeze}}) / (T_{\\mathrm{full}} - T_{\\mathrm{freeze}})\\big]\\big\\}``.

At and below `t_freeze` [K] (and until the linear ramp exceeds `floor_value`), `g(T)`
evaluates to `floor_value` (`exp(-3.3) ≈ 0.0369` for permafrost decomposition, or `0` for
advection freeze shutoff), then rises linearly with slope ``(T_{\\mathrm{full}} - T_{\\mathrm{freeze}})^{-1}``
to reach `1` at `t_full` [K].
"""
struct FreezingRampGate{FT<:Real} <: AbstractTemperatureScalar
    t_freeze::FT
    t_full::FT
    floor_value::FT
    function FreezingRampGate{FT}(fields::Vararg{Any,3}) where {FT<:Real}
        s = new{FT}(continuous_fields(FT, FreezingRampGate{FT}, fields)...)
        is_finite_scalar(s.t_freeze) && is_finite_scalar(s.t_full) &&
            is_finite_scalar(s.floor_value) &&
            primal_value(s.t_freeze) > 0 &&
            primal_value(s.t_full) > primal_value(s.t_freeze) &&
            0 <= primal_value(s.floor_value) <= 1 ||
            throw(ArgumentError("FreezingRampGate requires finite 0 < t_freeze < t_full [K] and floor_value in [0, 1]"))
        return s
    end
end
FreezingRampGate(fields::Vararg{Real,3}) =
    FreezingRampGate{scalar_type(FreezingRampGate, fields...)}(fields...)
function FreezingRampGate(;
    t_freeze::Real = _SOIL_DEFAULTS.freezing_point_f64,
    t_full::Real = t_freeze + oftype(t_freeze, _srat(typeof(t_freeze), _SOIL_DEFAULTS.pnas_gate.t_full - _SOIL_DEFAULTS.pnas_gate.t_freeze)),
    floor_value::Real = exp(oftype(t_freeze, _srat(typeof(t_freeze), _SOIL_DEFAULTS.pnas_gate.floor_log))),
)
    return FreezingRampGate(t_freeze, t_full, floor_value)
end

"""
    pnas_freezing_gate(::Type{FT}=Float64) where {FT<:Real}

Construct the Jacobs, Geyman, & Frankenberg (2026 PNAS, Eq. 14) decomposition freezing gate
`FreezingRampGate` in precision `FT` (`t_freeze = 273.15 K`, `t_full = 278.15 K`,
`floor_value = exp(-3.3)`).
"""
function pnas_freezing_gate(::Type{FT} = Float64) where {FT<:Real}
    is_continuous_scalar(FT) || throw(MethodError(pnas_freezing_gate, (FT,)))
    P = primal_float_type(FT)
    pg = _SOIL_DEFAULTS.pnas_gate
    return FreezingRampGate(
        FT(_srat(P, pg.t_freeze)),
        FT(_srat(P, pg.t_full)),
        FT(exp(_srat(P, pg.floor_log))),
    )
end

"""
    GatedTempScalar(base, gate)
    GatedTempScalar(; base, gate)

Multiply an [`AbstractTemperatureScalar`](@ref) `base` by a freeze-gate or envelope
[`AbstractTemperatureScalar`](@ref) `gate`: ``f_T(T) = f_{\\mathrm{base}}(T) \\cdot f_{\\mathrm{gate}}(T)``.
"""
struct GatedTempScalar{
    B<:AbstractTemperatureScalar,
    G<:AbstractTemperatureScalar,
} <: AbstractTemperatureScalar
    base::B
    gate::G
    function GatedTempScalar(base::B, gate::G) where {
        B<:AbstractTemperatureScalar,
        G<:AbstractTemperatureScalar,
    }
        require_same_precision(GatedTempScalar, base, gate)
        return new{B,G}(base, gate)
    end
end
GatedTempScalar(; base::AbstractTemperatureScalar, gate::AbstractTemperatureScalar) =
    GatedTempScalar(base, gate)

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
    t_p = primal_value(temperature)
    t_p > 0 || return oftype(val, NaN)
    if s.strict_cutoff && t_p < primal_value(s.t_min)
        return zero(val)
    end
    return val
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
    sd = _SOIL_DEFAULTS.sdgvm
    tc_val = primal_value(tc)
    if tc_val < zero(P) || tc_val >= _srat(P, sd.tc_max)
        return zero(T)
    elseif tc_val < _srat(P, sd.knot_1)
        return T(_srat(P, sd.c0_seg1) + _srat(P, sd.slope_seg1) * tc)
    elseif tc_val < _srat(P, sd.knot_2)
        return T(_srat(P, sd.c0_seg2) + _srat(P, sd.slope_seg2) * (tc - _srat(P, sd.knot_1)))
    elseif tc_val < _srat(P, sd.knot_3)
        return T(_srat(P, sd.c0_seg3) + _srat(P, sd.slope_seg3) * (tc - _srat(P, sd.knot_2)))
    elseif tc_val < _srat(P, sd.knot_4)
        return T(_srat(P, sd.c0_seg4) + _srat(P, sd.slope_seg4) * (tc - _srat(P, sd.knot_3)))
    else
        return T(_srat(P, sd.c0_seg5) - _srat(P, sd.slope_seg5) * (tc - _srat(P, sd.knot_4)))
    end
end

@inline function temperature_scalar(g::FreezingRampGate, temperature::Real)
    require_same_precision(temperature_scalar, g, temperature)
    frac = (temperature - g.t_freeze) / (g.t_full - g.t_freeze)
    val = primal_max(g.floor_value, primal_min(one(frac), frac))
    return primal_value(temperature) > 0 ? val : oftype(val, NaN)
end

@inline function temperature_scalar(s::GatedTempScalar, temperature::Real)
    require_same_precision(temperature_scalar, s, temperature)
    return temperature_scalar(s.base, temperature) * temperature_scalar(s.gate, temperature)
end

"""
    pnas_advection_factor(t_air::Real, precip_m_yr::Real;
        q10_v=..., t_ref=..., p_ref_m_yr=..., t_freeze=..., t_full=...)

Evaluate the dimensionless downward-advection climate multiplier of Jacobs, Geyman, &
Frankenberg (2026 PNAS):
``\\mathrm{clamp}\\big((T_{\\mathrm{air}} - T_{\\mathrm{freeze}})/(T_{\\mathrm{full}} - T_{\\mathrm{freeze}}), 0, 1\\big) \\cdot Q_{10,v}^{(T_{\\mathrm{air}} - T_{\\mathrm{ref}})/10} \\cdot \\max(P, 0) / P_{\\mathrm{ref}}``,
for `t_air` [K] and precipitation rate `precip_m_yr` [m yr⁻¹] (`1.0 m yr⁻¹ == 1000 mm yr⁻¹`).
"""
@inline function pnas_advection_factor(
    t_air::Real,
    precip_m_yr::Real;
    q10_v::Real = oftype(primal_value(t_air), 13) / oftype(primal_value(t_air), 10),
    t_ref::Real = oftype(primal_value(t_air), 28315) / oftype(primal_value(t_air), 100),
    p_ref_m_yr::Real = one(primal_value(t_air)),
    t_freeze::Real = oftype(primal_value(t_air), 27315) / oftype(primal_value(t_air), 100),
    t_full::Real = oftype(primal_value(t_air), 27815) / oftype(primal_value(t_air), 100),
)
    require_same_precision(pnas_advection_factor, t_air, precip_m_yr, q10_v, t_ref, p_ref_m_yr, t_freeze, t_full)
    primal_value(q10_v) > 0 && primal_value(p_ref_m_yr) > 0 &&
        primal_value(t_full) > primal_value(t_freeze) && primal_value(t_freeze) > 0 ||
        throw(ArgumentError("pnas_advection_factor requires positive q10_v, p_ref_m_yr and 0 < t_freeze < t_full"))
    ten = oftype(q10_v, 10)
    ramp = primal_clamp((t_air - t_freeze) / (t_full - t_freeze), zero(t_air), one(t_air))
    q_term = q10_v ^ ((t_air - t_ref) / ten)
    p_term = primal_max(precip_m_yr, zero(precip_m_yr)) / p_ref_m_yr
    val = ramp * q_term * p_term
    return primal_value(t_air) > 0 ? val : oftype(val, NaN)
end

"""
    harmonic_soil_temperatures(t_air_cycle::AbstractVector{<:Real}, zc::AbstractVector{<:Real};
        damping_depth=...)

Compute the `(length(zc), length(t_air_cycle))` matrix of depth-attenuated, phase-lagged
soil temperatures [K] from the first annual harmonic of `t_air_cycle` [K] at layer center
depths `zc` [m] (`≥ 0`) with e-folding `damping_depth` [m] (`2.0 m` in Jacobs, Geyman, &
Frankenberg 2026 PNAS). Custom array axes on `zc` and `t_air_cycle` are preserved.
"""
function harmonic_soil_temperatures(
    t_air_cycle::AbstractVector{<:Real},
    zc::AbstractVector{<:Real};
    damping_depth::Real = oftype(primal_value(first(zc)), 2),
)
    require_same_precision(harmonic_soil_temperatures, t_air_cycle, zc, damping_depth)
    isempty(t_air_cycle) && throw(ArgumentError("t_air_cycle must be non-empty"))
    isempty(zc) && throw(ArgumentError("zc must be non-empty"))
    primal_value(damping_depth) > 0 || throw(ArgumentError("damping_depth must be positive [m]"))
    all(z -> primal_value(z) >= 0, zc) || throw(ArgumentError("layer depths zc must be nonnegative [m]"))

    T = promote_type(eltype(t_air_cycle), eltype(zc), typeof(damping_depth))
    P = primal_float_type(T)
    m_len = length(t_air_cycle)
    inv_m = inv(P(m_len))
    two_pi = P(2) * P(pi)
    half = inv(P(2))

    t_sum = zero(T)
    for idx in eachindex(t_air_cycle)
        t_sum += T(t_air_cycle[idx])
    end
    t_bar = t_sum * T(inv_m)

    a1 = zero(T)
    b1 = zero(T)
    k = 0
    for idx in eachindex(t_air_cycle)
        k += 1
        dt_k = T(t_air_cycle[idx]) - t_bar
        theta_k = two_pi * ((P(k) - half) * inv_m)
        a1 += T(P(2) * inv_m) * dt_k * T(cos(theta_k))
        b1 += T(P(2) * inv_m) * dt_k * T(sin(theta_k))
    end

    out = similar(zc, T, (axes(zc, 1), axes(t_air_cycle, 1)))
    k = 0
    for m_ax in axes(t_air_cycle, 1)
        k += 1
        theta_k = two_pi * ((P(k) - half) * inv_m)
        for l_ax in axes(zc, 1)
            lag = T(zc[l_ax]) / T(damping_depth)
            atten = exp(-lag)
            phase = theta_k - lag
            out[l_ax, m_ax] = t_bar + atten * (a1 * cos(phase) + b1 * sin(phase))
        end
    end
    return out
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
