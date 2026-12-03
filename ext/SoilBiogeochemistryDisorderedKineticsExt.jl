module SoilBiogeochemistryDisorderedKineticsExt

using DisorderedKinetics: DisorderedKinetics, ArrheniusXi, CascadeModel, CenturyArctanXi,
    CompartmentalModel, ConstantXi, DKModel, ParallelPools, Q10Xi, RothCXi,
    TemperatureResponse, compartmental_matrix, input_partition, ncompartments
import DisorderedKinetics: xi
using LinearAlgebra: Diagonal, I
using SoilBiogeochemistry: SoilBiogeochemistry, AbstractSoilBGCModel, AbstractMoistureScalar,
    AbstractOxygenScalar, AbstractTemperatureRouting, AbstractRateModifier,
    MultiplicativeModifier, CappedModifier, AirTempRouting, NoMoistureScalar, NoOxygenScalar,
    SoilTempRouting, TopLayerFreezeGateRouting, SoilEnvironment, CompartmentalCascade,
    environmental_modifier, moisture_scalar, oxygen_scalar, routed_temperature, decay_fraction,
    primal_float_type, primal_value, require_same_precision, npools

import SoilBiogeochemistry: DisorderedSoilModel, to_disordered_kinetics_model,
    compartmental_operator, soil_respiration, step_soil_carbon!, step_soil_carbon,
    steady_state_carbon, periodic_steady_state_carbon, steady_transit_time,
    steady_mean_age, steady_age_amplification, steady_radiocarbon_modern

struct DisorderedSoilWrapper{
    M<:CompartmentalModel,
    MW<:AbstractMoistureScalar,
    OX<:AbstractOxygenScalar,
    RT<:AbstractTemperatureRouting,
    FT<:Real,
} <: AbstractSoilBGCModel
    dk_model::M
    moisture::MW
    oxygen::OX
    routing::RT
    seconds_per_year::FT
end

function DisorderedSoilModel(
    dk_model::CompartmentalModel;
    moisture::AbstractMoistureScalar = NoMoistureScalar(),
    oxygen::AbstractOxygenScalar = NoOxygenScalar(),
    routing::AbstractTemperatureRouting = SoilTempRouting(),
    seconds_per_year::Real = 31557600.0,
)
    require_same_precision(DisorderedSoilModel, moisture, oxygen, routing, seconds_per_year)
    primal_value(seconds_per_year) > 0 ||
        throw(ArgumentError("seconds_per_year must be positive"))
    FT = typeof(float(seconds_per_year))
    return DisorderedSoilWrapper{typeof(dk_model),typeof(moisture),typeof(oxygen),typeof(routing),FT}(
        dk_model, moisture, oxygen, routing, FT(seconds_per_year),
    )
end

@inline SoilBiogeochemistry.npools(m::DisorderedSoilWrapper) = ncompartments(m.dk_model)

@inline function _abio_scale(m::DisorderedSoilWrapper, env::SoilEnvironment)
    fw = moisture_scalar(m.moisture, env)
    fo2 = oxygen_scalar(m.oxygen, env)
    gate = if m.routing isa TopLayerFreezeGateRouting
        primal_value(env.t_top_soil) > primal_value(m.routing.t_gate) ? one(fw) : zero(fw)
    else
        one(fw)
    end
    return (fw * fo2 * gate) / m.seconds_per_year
end

@inline function _input_partition_typed(::Type{P}, dk_model::CompartmentalModel) where {P<:AbstractFloat}
    u_raw = P.(collect(input_partition(dk_model)))
    s = sum(u_raw)
    return s > zero(P) ? (u_raw ./ s) : u_raw
end

@inline _xi_typed(::Type{P}, ::ConstantXi, t_eff) where {P} = one(t_eff)
@inline _xi_typed(::Type{P}, r::ArrheniusXi, t_eff) where {P} =
    exp((P(r.Ea_ref) / P(r.R)) * (inv(P(r.Tref)) - inv(t_eff)))
@inline _xi_typed(::Type{P}, r::Q10Xi, t_eff) where {P} =
    P(r.q10) ^ ((t_eff - P(r.Tref)) / P(10))

@inline function _catanf_typed(::Type{P}, tc) where {P}
    pi_p = P(pi)
    raw = P(11.75) + (P(29.7) / pi_p) * atan(pi_p * P(0.031) * (tc - P(15.4)))
    floor_val = P(0.01) * (P(11.75) + (P(29.7) / pi_p) * atan(pi_p * P(0.031) * (P(30.0) - P(15.4))))
    return primal_value(raw) >= primal_value(floor_val) ? raw : oftype(raw, floor_val)
end

@inline _xi_typed(::Type{P}, r::CenturyArctanXi, t_eff) where {P} =
    _catanf_typed(P, t_eff - P(273.15)) / _catanf_typed(P, P(r.Tref) - P(273.15))

@inline function _rothc_typed(::Type{P}, tc) where {P}
    primal_value(tc) < P(-5.0) && return zero(tc)
    return P(47.91) / (one(tc) + exp(P(106.06) / (tc + P(18.27))))
end

@inline _xi_typed(::Type{P}, r::RothCXi, t_eff) where {P} =
    _rothc_typed(P, t_eff - P(273.15)) / _rothc_typed(P, P(r.Tref) - P(273.15))

@inline function _xi_typed(::Type{P}, r::TemperatureResponse, t_eff) where {P}
    P === Float64 && return xi(r, t_eff)
    t_eff isa AbstractFloat && return P(xi(r, Float64(t_eff)))
    t0 = Float64(primal_value(t_eff))
    dt_dual = t_eff - P(primal_value(t_eff))
    h = 1.0e-6
    df = (xi(r, t0 + h) - xi(r, t0 - h)) / (2.0 * h)
    return P(xi(r, t0)) + P(df) * dt_dual
end

function _dk_operator_scaled(dk_model::DKModel, t_eff, scale, ::Type{P}) where {P<:AbstractFloat}
    rates = P(dk_model.A) .* exp.(P.(dk_model.E) ./ (-(P(dk_model.R) * t_eff)))
    return Diagonal((.-rates) .* scale)
end

function _dk_operator_scaled(dk_model::ParallelPools, t_eff, scale, ::Type{P}) where {P<:AbstractFloat}
    kT = (P.(dk_model.rates) .* _xi_typed(P, dk_model.ξ, t_eff)) .* scale
    return Diagonal(.-kT)
end

function _dk_operator_scaled(dk_model::CascadeModel, t_eff, scale, ::Type{P}) where {P<:AbstractFloat}
    kT = (P.(dk_model.k) .* _xi_typed(P, dk_model.ξ, t_eff)) .* scale
    dk_model.transfers || return Diagonal(.-kT)
    return P.(dk_model.Amat) * Diagonal(kT)
end

function _dk_operator_scaled(dk_model::CompartmentalModel, t_eff, scale, ::Type{P}) where {P<:AbstractFloat}
    if P === Float64
        return compartmental_matrix(dk_model, t_eff) .* scale
    elseif t_eff isa AbstractFloat
        B_yr = compartmental_matrix(dk_model, Float64(t_eff))
        return B_yr isa Diagonal ? Diagonal(P.(B_yr.diag) .* scale) : P.(B_yr) .* scale
    else
        t0 = Float64(primal_value(t_eff))
        dt_dual = t_eff - P(primal_value(t_eff))
        h = 1.0e-6
        B0 = compartmental_matrix(dk_model, t0)
        Bp = compartmental_matrix(dk_model, t0 + h)
        Bm = compartmental_matrix(dk_model, t0 - h)
        if B0 isa Diagonal
            dB = (Bp.diag .- Bm.diag) ./ (2.0 * h)
            return Diagonal((P.(B0.diag) .+ P.(dB) .* dt_dual) .* scale)
        else
            dB = (Matrix(Bp) .- Matrix(Bm)) ./ (2.0 * h)
            return (P.(Matrix(B0)) .+ P.(dB) .* dt_dual) .* scale
        end
    end
end

function compartmental_operator(m::DisorderedSoilWrapper, env::SoilEnvironment)
    require_same_precision(compartmental_operator, m.moisture, m.oxygen, m.routing, m.seconds_per_year, env)
    t_eff = routed_temperature(m.routing, env)
    scale = _abio_scale(m, env)
    P = primal_float_type(typeof(t_eff * scale))
    return _dk_operator_scaled(m.dk_model, t_eff, scale, P)
end

function soil_respiration(
    m::DisorderedSoilWrapper,
    pools::AbstractVector{<:Real},
    env::SoilEnvironment,
)
    require_same_precision(soil_respiration, m.seconds_per_year, pools, env)
    length(pools) == npools(m) ||
        throw(DimensionMismatch("pools length must equal $(npools(m))"))
    B = compartmental_operator(m, env)
    if B isa Diagonal
        d = B.diag
        p_idx = collect(eachindex(pools))
        s = zero(promote_type(eltype(B), eltype(pools)))
        @inbounds for j in eachindex(d)
            s += (-d[j]) * pools[p_idx[j]]
        end
        return s
    end
    B_mat = Matrix(B)
    n = size(B_mat, 1)
    p_idx = collect(eachindex(pools))
    s = zero(promote_type(eltype(B_mat), eltype(pools)))
    @inbounds for j in 1:n
        col_sum = zero(eltype(B_mat))
        for i in 1:n
            col_sum += B_mat[i, j]
        end
        s += (-col_sum) * pools[p_idx[j]]
    end
    return s
end

function step_soil_carbon!(
    c_next::AbstractVector{T},
    m::DisorderedSoilWrapper,
    c_curr::AbstractVector{<:Real},
    env::SoilEnvironment,
    litter_flux::Real,
    dt::Real,
) where {T<:Real}
    require_same_precision(step_soil_carbon!, c_next, m.seconds_per_year, c_curr, env, litter_flux, dt)
    primal_value(dt) > 0 || throw(ArgumentError("dt must be positive"))
    n = npools(m)
    axes(c_next, 1) == axes(c_curr, 1) && length(c_curr) == n ||
        throw(DimensionMismatch("c_next and c_curr must share axes of length $n"))
    P = primal_float_type(T)
    u = _input_partition_typed(P, m.dk_model)
    B = compartmental_operator(m, env)
    idx = collect(axes(c_next, 1))

    if B isa Diagonal
        d = B.diag
        rh_mass = zero(T)
        @inbounds for j in 1:n
            k_j = -d[j]
            f_j = decay_fraction(k_j, dt)
            decayed = c_curr[idx[j]] * f_j
            c_next[idx[j]] = T(c_curr[idx[j]] - decayed + u[j] * litter_flux * dt)
            rh_mass = T(rh_mass + decayed)
        end
        return c_next, T(rh_mass / dt)
    end

    B_mat = Matrix(B)
    rh_mass = zero(T)
    @inbounds for i in 1:n
        c_next[idx[i]] = T(c_curr[idx[i]] + u[i] * litter_flux * dt)
    end
    @inbounds for j in 1:n
        k_j = -B_mat[j, j]
        f_j = decay_fraction(k_j, dt)
        decayed = c_curr[idx[j]] * f_j
        c_next[idx[j]] = T(c_next[idx[j]] - decayed)
        col_resp = k_j
        if primal_value(k_j) > 0
            for i in 1:n
                i == j && continue
                a_ij = B_mat[i, j] / k_j
                c_next[idx[i]] = T(c_next[idx[i]] + a_ij * decayed)
                col_resp -= B_mat[i, j]
            end
            rh_mass = T(rh_mass + (col_resp / k_j) * decayed)
        end
    end
    return c_next, T(rh_mass / dt)
end

function step_soil_carbon(
    m::DisorderedSoilWrapper,
    c_curr::AbstractVector{<:Real},
    env::SoilEnvironment,
    litter_flux::Real,
    dt::Real,
)
    require_same_precision(step_soil_carbon, m.seconds_per_year, c_curr, env, litter_flux, dt)
    B = compartmental_operator(m, env)
    T = promote_type(eltype(B), eltype(c_curr), typeof(litter_flux), typeof(dt))
    c_next = similar(c_curr, T)
    return step_soil_carbon!(c_next, m, c_curr, env, litter_flux, dt)
end

function steady_state_carbon(
    m::DisorderedSoilWrapper,
    env::SoilEnvironment,
    mean_litter_flux::Real,
)
    require_same_precision(steady_state_carbon, m.seconds_per_year, env, mean_litter_flux)
    B = compartmental_operator(m, env)
    P = primal_float_type(eltype(B))
    u = _input_partition_typed(P, m.dk_model)
    return (-B) \ (u .* mean_litter_flux)
end

function periodic_steady_state_carbon(
    m::DisorderedSoilWrapper,
    envs::AbstractVector{<:SoilEnvironment},
    litter_fluxes::AbstractVector{<:Real},
    dt::Real,
)
    require_same_precision(periodic_steady_state_carbon, m.seconds_per_year, envs, litter_fluxes, dt)
    isempty(envs) && throw(ArgumentError("envs must be non-empty"))
    axes(envs) == axes(litter_fluxes) ||
        throw(DimensionMismatch("envs and litter_fluxes must share axes"))
    primal_value(dt) > 0 || throw(ArgumentError("dt must be positive"))
    n = npools(m)
    B0 = compartmental_operator(m, first(envs))
    P = primal_float_type(eltype(B0))
    u = _input_partition_typed(P, m.dk_model)
    T = promote_type(eltype(B0), eltype(u), eltype(litter_fluxes), typeof(dt))

    if B0 isa Diagonal
        cum_hazard = zeros(T, n)
        b_p = zeros(T, n)
        for t_idx in eachindex(envs, litter_fluxes)
            Bt = compartmental_operator(m, envs[t_idx])
            lit_t = litter_fluxes[t_idx]
            d = Bt.diag
            @inbounds for j in 1:n
                h_j = (-d[j]) * dt
                cum_hazard[j] += h_j
                m_jj = exp(-h_j)
                b_p[j] = m_jj * b_p[j] + T(u[j]) * lit_t * dt
            end
        end
        return T[
            iszero(primal_value(b_p[j])) && iszero(primal_value(cum_hazard[j])) ?
            zero(T) : b_p[j] / (-expm1(-cum_hazard[j]))
            for j in 1:n
        ]
    end

    Phi = Matrix{T}(I, n, n)
    b_p = zeros(T, n)
    M_step = Matrix{T}(undef, n, n)
    for t_idx in eachindex(envs, litter_fluxes)
        B_mat = Matrix(compartmental_operator(m, envs[t_idx]))
        lit_t = litter_fluxes[t_idx]
        fill!(M_step, zero(T))
        @inbounds for j in 1:n
            k_j = -B_mat[j, j]
            f_j = decay_fraction(k_j, dt)
            M_step[j, j] = one(T) - f_j
            if primal_value(k_j) > 0
                for i in 1:n
                    i == j && continue
                    M_step[i, j] = (B_mat[i, j] / k_j) * f_j
                end
            end
        end
        Phi = M_step * Phi
        b_p = M_step * b_p .+ T.(u) .* (lit_t * dt)
    end
    return (Matrix{T}(I, n, n) - Phi) \ b_p
end

function steady_transit_time(
    m::DisorderedSoilWrapper,
    env::SoilEnvironment;
    seconds_per_unit::Real = one(env.t_soil),
)
    require_same_precision(steady_transit_time, m.seconds_per_year, env, seconds_per_unit)
    B = compartmental_operator(m, env)
    P = primal_float_type(eltype(B))
    u = _input_partition_typed(P, m.dk_model)
    z1 = (-B) \ u
    return sum(z1) / seconds_per_unit
end

function steady_mean_age(
    m::DisorderedSoilWrapper,
    env::SoilEnvironment;
    seconds_per_unit::Real = one(env.t_soil),
)
    require_same_precision(steady_mean_age, m.seconds_per_year, env, seconds_per_unit)
    B = compartmental_operator(m, env)
    P = primal_float_type(eltype(B))
    u = _input_partition_typed(P, m.dk_model)
    z1 = (-B) \ u
    z2 = (-B) \ z1
    return (sum(z2) / sum(z1)) / seconds_per_unit
end

function steady_age_amplification(m::DisorderedSoilWrapper, env::SoilEnvironment)
    require_same_precision(steady_age_amplification, m.seconds_per_year, env)
    B = compartmental_operator(m, env)
    P = primal_float_type(eltype(B))
    u = _input_partition_typed(P, m.dk_model)
    z1 = (-B) \ u
    z2 = (-B) \ z1
    return sum(z2) / (sum(z1) ^ 2)
end

function steady_radiocarbon_modern(
    m::DisorderedSoilWrapper,
    env::SoilEnvironment,
    lambda_decay::Real,
)
    require_same_precision(steady_radiocarbon_modern, m.seconds_per_year, env, lambda_decay)
    primal_value(lambda_decay) > 0 || throw(ArgumentError("lambda_decay must be positive [s⁻¹]"))
    B = compartmental_operator(m, env)
    P = primal_float_type(eltype(B))
    u = _input_partition_typed(P, m.dk_model)
    z0 = (-B) \ u
    if B isa Diagonal
        d = B.diag
        z_rad = [u[j] / (lambda_decay - d[j]) for j in eachindex(d)]
        return sum(z_rad) / sum(z0)
    end
    n = size(B, 1)
    B_mat = Matrix(B)
    T = promote_type(eltype(B_mat), typeof(lambda_decay))
    z_rad = (lambda_decay * Matrix{T}(I, n, n) - B_mat) \ u
    return sum(z_rad) / sum(z0)
end

struct SoilBGCTemperatureXi{M<:AbstractRateModifier,FT<:Real} <: TemperatureResponse
    modifier::M
    env_ref::SoilEnvironment{FT}
    xi_ref::FT
end

@inline _modifier_routing(m::MultiplicativeModifier) = m.routing
@inline _modifier_routing(m::CappedModifier) = _modifier_routing(m.base)
@inline _modifier_routing(::AbstractRateModifier) = SoilTempRouting()

@inline function _env_at_temperature(env::SoilEnvironment{FT}, routing::AbstractTemperatureRouting, T) where {FT}
    z = zero(T)
    if routing isa AirTempRouting
        return SoilEnvironment(
            env.t_soil + z, T + zero(env.t_air), env.theta_liq + z, env.theta_ice + z,
            env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
            env.precip_rate + z, env.o2_scalar + z, env.t_top_soil + z,
        )
    elseif routing isa TopLayerFreezeGateRouting
        return SoilEnvironment(
            T + zero(env.t_soil), env.t_air + z, env.theta_liq + z, env.theta_ice + z,
            env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
            env.precip_rate + z, env.o2_scalar + z, T + zero(env.t_top_soil),
        )
    else
        return SoilEnvironment(
            T + zero(env.t_soil), env.t_air + z, env.theta_liq + z, env.theta_ice + z,
            env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
            env.precip_rate + z, env.o2_scalar + z, env.t_top_soil + z,
        )
    end
end

function xi(r::SoilBGCTemperatureXi{M,FT}, T) where {M,FT}
    t_conv = T isa AbstractFloat ? FT(T) : T
    env_t = _env_at_temperature(r.env_ref, _modifier_routing(r.modifier), t_conv)
    return environmental_modifier(r.modifier, env_t) / r.xi_ref
end

function to_disordered_kinetics_model(
    cascade::CompartmentalCascade,
    env_ref::SoilEnvironment;
    seconds_per_year::Real = 31557600.0,
    name::AbstractString = "SoilBiogeochemistryCascade",
)
    primal_value(seconds_per_year) > 0 ||
        throw(ArgumentError("seconds_per_year must be positive"))
    B_sec = Matrix(compartmental_operator(cascade, env_ref))
    B_yr = Float64.(B_sec .* seconds_per_year)
    n = size(B_yr, 1)
    rates_yr = Float64[-B_yr[j, j] for j in 1:n]
    all(>(0.0), rates_yr) ||
        throw(DomainError(rates_yr, "to_disordered_kinetics_model requires strictly positive pool decay rates at env_ref"))
    A_mat = Matrix{Float64}(undef, n, n)
    for j in 1:n, i in 1:n
        A_mat[i, j] = i == j ? -1.0 : B_yr[i, j] / rates_yr[j]
    end
    u_vec = Float64.(collect(cascade.input_fractions))
    names = String.(cascade.pool_names)
    xi_resp = if cascade.modifier isa AbstractRateModifier
        xi_r = environmental_modifier(cascade.modifier, env_ref)
        SoilBGCTemperatureXi(cascade.modifier, env_ref, xi_r)
    else
        ConstantXi()
    end
    return CascadeModel(String(name), names, rates_yr, A_mat, u_vec; ξ = xi_resp)
end

end # module SoilBiogeochemistryDisorderedKineticsExt
