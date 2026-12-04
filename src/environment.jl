"""
    SoilEnvironment{FT}(; t_soil, t_air, theta_liq, theta_ice, theta_sat,
        theta_fc, theta_wilt, psi_mpa, precip_rate, o2_scalar, t_top_soil=t_soil)
    SoilEnvironment(t_soil, t_air, theta_liq, theta_ice, theta_sat, theta_fc,
        theta_wilt, psi_mpa, precip_rate, o2_scalar, t_top_soil)

Bundle instantaneous soil-layer and surface forcing variables for isolated soil
biogeochemistry evaluations without hidden global column dependencies.

# Fields
- `t_soil::FT`: layer soil temperature [K].
- `t_air::FT`: near-surface air temperature [K] (used by air-driven SOM models).
- `theta_liq::FT`: volumetric liquid water content [m³ m⁻³].
- `theta_ice::FT`: volumetric ice content [m³ m⁻³].
- `theta_sat::FT`: total soil porosity [m³ m⁻³].
- `theta_fc::FT`: volumetric field capacity [m³ m⁻³].
- `theta_wilt::FT`: volumetric wilting point [m³ m⁻³].
- `psi_mpa::FT`: soil matric potential [MPa] (`≤ 0`).
- `precip_rate::FT`: running-mean precipitation rate [m yr⁻¹] (used by Yasso).
- `o2_scalar::FT`: prescribed pore oxygen availability factor (`∈ [0, 1]`).
- `t_top_soil::FT`: top-layer soil temperature [K] (used by top-layer freeze gates).
"""
struct SoilEnvironment{FT<:Real} <: AbstractSoilScalar
    t_soil::FT
    t_air::FT
    theta_liq::FT
    theta_ice::FT
    theta_sat::FT
    theta_fc::FT
    theta_wilt::FT
    psi_mpa::FT
    precip_rate::FT
    o2_scalar::FT
    t_top_soil::FT
    function SoilEnvironment{FT}(fields::Vararg{Any,11}) where {FT<:Real}
        e = new{FT}(continuous_fields(FT, SoilEnvironment{FT}, fields)...)
        is_finite_scalar(e.t_soil) && is_finite_scalar(e.t_air) &&
            is_finite_scalar(e.theta_liq) && is_finite_scalar(e.theta_ice) &&
            is_finite_scalar(e.theta_sat) && is_finite_scalar(e.theta_fc) &&
            is_finite_scalar(e.theta_wilt) && is_finite_scalar(e.psi_mpa) &&
            is_finite_scalar(e.precip_rate) && is_finite_scalar(e.o2_scalar) &&
            is_finite_scalar(e.t_top_soil) ||
            throw(ArgumentError("all SoilEnvironment fields must be finite"))
        primal_value(e.t_soil) > 0 && primal_value(e.t_air) > 0 &&
            primal_value(e.t_top_soil) > 0 ||
            throw(ArgumentError("temperatures t_soil, t_air, and t_top_soil must be positive [K]"))
        primal_value(e.theta_sat) > 0 ||
            throw(ArgumentError("theta_sat must be positive"))
        0 <= primal_value(e.theta_wilt) <= primal_value(e.theta_fc) <= primal_value(e.theta_sat) ||
            throw(ArgumentError("moisture thresholds must satisfy 0 <= theta_wilt <= theta_fc <= theta_sat"))
        primal_value(e.theta_liq) >= 0 && primal_value(e.theta_ice) >= 0 ||
            throw(ArgumentError("theta_liq and theta_ice must be nonnegative"))
        return e
    end
end

SoilEnvironment(fields::Vararg{Real,11}) =
    SoilEnvironment{scalar_type(SoilEnvironment, fields...)}(fields...)

function SoilEnvironment(;
    t_soil::Real,
    t_air::Real = t_soil,
    theta_liq::Real,
    theta_ice::Real = zero(theta_liq),
    theta_sat::Real,
    theta_fc::Real,
    theta_wilt::Real,
    psi_mpa::Real,
    precip_rate::Real = zero(theta_liq),
    o2_scalar::Real = one(theta_liq),
    t_top_soil::Real = t_soil,
)
    return SoilEnvironment(
        t_soil, t_air, theta_liq, theta_ice, theta_sat, theta_fc,
        theta_wilt, psi_mpa, precip_rate, o2_scalar, t_top_soil,
    )
end

"""
    air_filled_porosity(env::SoilEnvironment)

Compute air-filled pore space ``\\max(\\theta_{\\mathrm{sat}} - \\theta_{\\mathrm{liq}} - \\theta_{\\mathrm{ice}}, 0)``
[m³ m⁻³] for `env`.
"""
@inline function air_filled_porosity(env::SoilEnvironment)
    avail = env.theta_sat - env.theta_liq - env.theta_ice
    return primal_max(avail, zero(avail))
end

"""
    water_filled_pore_space(env::SoilEnvironment; include_ice=false)

Compute water-filled pore space clamped to `[0, 1]`, counting `theta_liq + theta_ice`
when `include_ice=true` (`JULES` RothC convention) or `theta_liq` alone otherwise.
"""
@inline function water_filled_pore_space(env::SoilEnvironment; include_ice::Bool = false)
    w_num = include_ice ? (env.theta_liq + env.theta_ice) : env.theta_liq
    w = w_num / env.theta_sat
    return primal_clamp(w, zero(w), one(w))
end

"""
    AbstractTemperatureRouting

Supertype for routing an environmental temperature from [`SoilEnvironment`](@ref) into
an [`AbstractTemperatureScalar`](@ref).
"""
abstract type AbstractTemperatureRouting <: AbstractSoilScalar end

"""
    SoilTempRouting()

Route subsurface `env.t_soil` [K] into soil decomposition temperature laws.
"""
struct SoilTempRouting <: AbstractTemperatureRouting end

"""
    AirTempRouting()

Route near-surface `env.t_air` [K] into soil decomposition temperature laws, reproducing
air-temperature-driven SOM formulations (`CARDAMOM`, `GDSTEM`, `SDGVM`, `JSBACH` Yasso)
that exhibit zero direct sensitivity to `env.t_soil` when air temperature is clamped.
"""
struct AirTempRouting <: AbstractTemperatureRouting end

"""
    TopLayerFreezeGateRouting(t_gate)
    TopLayerFreezeGateRouting(; t_gate)

Route `env.t_soil` [K] when `env.t_top_soil > t_gate` and shut off decomposition (`0`)
across all layers when `env.t_top_soil ≤ t_gate` (`EDv3` `belowgrnd.cc:588` top-layer gate).
"""
struct TopLayerFreezeGateRouting{FT<:Real} <: AbstractTemperatureRouting
    t_gate::FT
    function TopLayerFreezeGateRouting{FT}(fields::Vararg{Any,1}) where {FT<:Real}
        r = new{FT}(continuous_fields(FT, TopLayerFreezeGateRouting{FT}, fields)...)
        is_finite_scalar(r.t_gate) && primal_value(r.t_gate) > 0 ||
            throw(ArgumentError("t_gate must be finite and positive [K]"))
        return r
    end
end
TopLayerFreezeGateRouting(t_gate::Real) =
    TopLayerFreezeGateRouting{scalar_type(TopLayerFreezeGateRouting, t_gate)}(t_gate)
TopLayerFreezeGateRouting(; t_gate::Real) = TopLayerFreezeGateRouting(t_gate)

"""
    routed_temperature(routing::AbstractTemperatureRouting, env::SoilEnvironment)

Extract the effective decomposition temperature [K] from `env` according to `routing`.
"""
@inline routed_temperature(::SoilTempRouting, env::SoilEnvironment) = env.t_soil
@inline routed_temperature(::AirTempRouting, env::SoilEnvironment) = env.t_air
@inline function routed_temperature(r::TopLayerFreezeGateRouting, env::SoilEnvironment)
    require_same_precision(routed_temperature, r, env)
    return env.t_soil + zero(r.t_gate)
end

@inline function _env_at_temperature(env::SoilEnvironment, ::SoilTempRouting, T_val)
    z = zero(T_val)
    return SoilEnvironment(
        T_val + zero(env.t_soil), env.t_air + z, env.theta_liq + z, env.theta_ice + z,
        env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
        env.precip_rate + z, env.o2_scalar + z, env.t_top_soil + z,
    )
end

@inline function _env_at_temperature(env::SoilEnvironment, ::AirTempRouting, T_val)
    z = zero(T_val)
    return SoilEnvironment(
        env.t_soil + z, T_val + zero(env.t_air), env.theta_liq + z, env.theta_ice + z,
        env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
        env.precip_rate + z, env.o2_scalar + z, env.t_top_soil + z,
    )
end

@inline function _env_at_temperature(env::SoilEnvironment, ::TopLayerFreezeGateRouting, T_val)
    z = zero(T_val)
    return SoilEnvironment(
        T_val + zero(env.t_soil), env.t_air + z, env.theta_liq + z, env.theta_ice + z,
        env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
        env.precip_rate + z, env.o2_scalar + z, T_val + zero(env.t_top_soil),
    )
end

@inline _env_at_temperature(env::SoilEnvironment, ::AbstractTemperatureRouting, T_val) =
    _env_at_temperature(env, SoilTempRouting(), T_val)

@inline function _perturb_routed_env(env::SoilEnvironment, ::SoilTempRouting, dh)
    z = zero(dh)
    return SoilEnvironment(
        env.t_soil + dh, env.t_air + z, env.theta_liq + z, env.theta_ice + z,
        env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
        env.precip_rate + z, env.o2_scalar + z, env.t_top_soil + z,
    )
end

@inline function _perturb_routed_env(env::SoilEnvironment, ::AirTempRouting, dh)
    z = zero(dh)
    return SoilEnvironment(
        env.t_soil + z, env.t_air + dh, env.theta_liq + z, env.theta_ice + z,
        env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
        env.precip_rate + z, env.o2_scalar + z, env.t_top_soil + z,
    )
end

@inline function _perturb_routed_env(env::SoilEnvironment, ::TopLayerFreezeGateRouting, dh)
    z = zero(dh)
    return SoilEnvironment(
        env.t_soil + dh, env.t_air + z, env.theta_liq + z, env.theta_ice + z,
        env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
        env.precip_rate + z, env.o2_scalar + z, env.t_top_soil + dh,
    )
end

@inline _perturb_routed_env(env::SoilEnvironment, ::AbstractTemperatureRouting, dh) =
    _perturb_routed_env(env, SoilTempRouting(), dh)
