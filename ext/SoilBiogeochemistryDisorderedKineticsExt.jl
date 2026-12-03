module SoilBiogeochemistryDisorderedKineticsExt

using DisorderedKinetics: DisorderedKinetics, AbstractLayeredModel, AdvectiveLayeredModel,
    ArrheniusXi, CascadeModel, CenturyArctanXi, CompartmentalModel, ConstantXi, DKModel,
    GaussianEa, LayeredModel, ParallelPools, Q10Xi, R_GAS, RothCXi, TemperatureResponse,
    compartmental_matrix, from_reference, input_partition, ncompartments, node_energies
import DisorderedKinetics: xi
using LinearAlgebra: Diagonal, I
using SoilBiogeochemistry: SoilBiogeochemistry, AbstractMoistureScalar, AbstractOxygenScalar,
    AbstractRateModifier, AbstractSoilBGCModel, AbstractTemperatureRouting,
    AbstractTemperatureScalar, AirTempRouting, CappedModifier, CompartmentalCascade,
    ConstantTempScalar, MultiplicativeModifier, NoMoistureScalar, NoOxygenScalar,
    SoilEnvironment, SoilTempRouting, TopLayerFreezeGateRouting, decay_fraction,
    environmental_modifier, moisture_scalar, oxygen_scalar, pnas_freezing_gate,
    primal_float_type, primal_value, require_same_precision, routed_temperature,
    surface_and_root_input_weights, temperature_scalar

import SoilBiogeochemistry: DisorderedSoilModel, VerticalSoilColumn, compartmental_operator,
    is_diagonal_pool_model, model_scalar_type, npools, periodic_steady_state_carbon,
    pnas_disordered_soil_model, pnas_dk_model, pnas_vertical_soil_column,
    pool_activation_energies, pool_input_fractions, soil_respiration,
    steady_age_amplification, steady_mean_age, steady_radiocarbon_modern,
    steady_state_carbon, steady_transit_time, step_soil_carbon, step_soil_carbon!,
    to_disordered_kinetics_column, to_disordered_kinetics_model

struct DisorderedSoilWrapper{
    M<:CompartmentalModel,
    TG<:AbstractTemperatureScalar,
    MW<:AbstractMoistureScalar,
    OX<:AbstractOxygenScalar,
    RT<:AbstractTemperatureRouting,
    FT<:Real,
} <: AbstractSoilBGCModel
    dk_model::M
    temperature_gate::TG
    moisture::MW
    oxygen::OX
    routing::RT
    seconds_per_year::FT
end

function DisorderedSoilModel(
    dk_model::CompartmentalModel;
    temperature_gate::Union{Nothing,AbstractTemperatureScalar} = nothing,
    moisture::AbstractMoistureScalar = NoMoistureScalar(),
    oxygen::AbstractOxygenScalar = NoOxygenScalar(),
    routing::AbstractTemperatureRouting = SoilTempRouting(),
    seconds_per_year::Real = 31557600.0,
)
    if dk_model isa AbstractLayeredModel
        throw(ArgumentError(
            "LayeredModel / AdvectiveLayeredModel is a 1D column; wrap it with VerticalSoilColumn(layered; ...) instead of DisorderedSoilModel",
        ))
    end
    require_same_precision(DisorderedSoilModel, moisture, oxygen, routing, seconds_per_year)
    primal_value(seconds_per_year) > 0 ||
        throw(ArgumentError("seconds_per_year must be positive"))
    FT = typeof(float(seconds_per_year))
    t_gate = temperature_gate === nothing ? ConstantTempScalar(one(FT)) : temperature_gate
    require_same_precision(DisorderedSoilModel, t_gate, seconds_per_year)
    return DisorderedSoilWrapper{
        typeof(dk_model),typeof(t_gate),typeof(moisture),typeof(oxygen),typeof(routing),FT,
    }(
        dk_model, t_gate, moisture, oxygen, routing, FT(seconds_per_year),
    )
end

@inline model_scalar_type(::DisorderedSoilWrapper{<:Any,<:Any,<:Any,<:Any,<:Any,FT}) where {FT} = FT
@inline npools(m::DisorderedSoilWrapper) = ncompartments(m.dk_model)

@inline function _input_partition_typed(::Type{P}, dk_model::CompartmentalModel) where {P<:AbstractFloat}
    u_raw = P.(collect(input_partition(dk_model)))
    s = sum(u_raw)
    return s > zero(P) ? (u_raw ./ s) : u_raw
end

function pool_input_fractions(m::DisorderedSoilWrapper{<:Any,<:Any,<:Any,<:Any,<:Any,FT}) where {FT}
    P = primal_float_type(FT)
    return FT.(_input_partition_typed(P, m.dk_model))
end

function is_diagonal_pool_model(m::DisorderedSoilWrapper)
    dk = m.dk_model
    dk isa Union{DKModel,ParallelPools} && return true
    dk isa CascadeModel && return !dk.transfers
    return false
end

function pool_activation_energies(
    m::DisorderedSoilWrapper{<:Any,<:Any,<:Any,<:Any,<:Any,FT},
    env::SoilEnvironment,
) where {FT}
    require_same_precision(pool_activation_energies, m.seconds_per_year, env)
    T = promote_type(FT, typeof(env.t_soil))
    P = primal_float_type(T)
    dk = m.dk_model
    if dk isa DKModel
        return T[T(P(e)) for e in node_energies(dk)]
    elseif dk isa ParallelPools && dk.energies !== nothing
        return T[T(P(e)) for e in dk.energies]
    end
    B0 = compartmental_operator(m, env)
    h = P === Float32 ? T(1.0f-2) : (P === Float64 ? T(1.0e-5) : T(P(10) ^ (-12)))
    t_s = env.t_soil
    env_p = SoilEnvironment(
        t_s + h, env.t_air, env.theta_liq, env.theta_ice, env.theta_sat,
        env.theta_fc, env.theta_wilt, env.psi_mpa, env.precip_rate,
        env.o2_scalar, env.t_top_soil,
    )
    env_m = SoilEnvironment(
        t_s - h, env.t_air, env.theta_liq, env.theta_ice, env.theta_sat,
        env.theta_fc, env.theta_wilt, env.psi_mpa, env.precip_rate,
        env.o2_scalar, env.t_top_soil,
    )
    Bp = compartmental_operator(m, env_p)
    Bm = compartmental_operator(m, env_m)
    r_kj = T(P(8314462618) / P(1000000000000))
    rt2 = r_kj * t_s * t_s
    two_h = h + h
    n = npools(m)
    out = Vector{T}(undef, n)
    @inbounds for j in 1:n
        kp = B0 isa Diagonal ? -Bp.diag[j] : -Bp[j, j]
        km = B0 isa Diagonal ? -Bm.diag[j] : -Bm[j, j]
        if primal_value(kp) > 0 && primal_value(km) > 0
            out[j] = rt2 * (log(kp) - log(km)) / two_h
        else
            out[j] = zero(T)
        end
    end
    return out
end

@inline function _abio_scale(m::DisorderedSoilWrapper, env::SoilEnvironment)
    fg = temperature_scalar(m.temperature_gate, env, m.routing)
    fw = moisture_scalar(m.moisture, env)
    fo2 = oxygen_scalar(m.oxygen, env)
    return (fg * fw * fo2) / m.seconds_per_year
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
    require_same_precision(
        compartmental_operator, m.temperature_gate, m.moisture, m.oxygen, m.routing, m.seconds_per_year, env,
    )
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
    dt::Real;
    depth_factor::Real = one(dt),
) where {T<:Real}
    require_same_precision(step_soil_carbon!, c_next, m.seconds_per_year, c_curr, env, litter_flux, dt, depth_factor)
    primal_value(dt) > 0 || throw(ArgumentError("dt must be positive"))
    primal_value(depth_factor) >= 0 || throw(ArgumentError("depth_factor must be nonnegative"))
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
            k_j = (-d[j]) * depth_factor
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
        k_j_raw = -B_mat[j, j]
        k_j = k_j_raw * depth_factor
        f_j = decay_fraction(k_j, dt)
        decayed = c_curr[idx[j]] * f_j
        c_next[idx[j]] = T(c_next[idx[j]] - decayed)
        col_resp = k_j_raw
        if primal_value(k_j_raw) > 0
            for i in 1:n
                i == j && continue
                a_ij = B_mat[i, j] / k_j_raw
                c_next[idx[i]] = T(c_next[idx[i]] + a_ij * decayed)
                col_resp -= B_mat[i, j]
            end
            rh_mass = T(rh_mass + (col_resp / k_j_raw) * decayed)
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

function pnas_dk_model(;
    mu_ea::Real = 55.0,
    sigma_ea::Real = 5.0,
    tau_ref::Real = 11.766183441958892,
    t_ref::Real = 283.15,
    n_nodes::Integer = 28,
    gas_constant::Real = R_GAS,
)
    return from_reference(;
        pool_turnover = Float64(tau_ref),
        Tref = Float64(t_ref),
        dist = GaussianEa(Float64(mu_ea), Float64(sigma_ea)),
        N = Int(n_nodes),
        R = Float64(gas_constant),
    )
end

function pnas_disordered_soil_model(
    ::Type{FT} = Float64;
    mu_ea::Real = 55.0,
    sigma_ea::Real = 5.0,
    tau_ref::Real = 11.766183441958892,
    t_ref::Real = 283.15,
    n_nodes::Integer = 28,
    gas_constant::Real = R_GAS,
    freezing_gate::AbstractTemperatureScalar = pnas_freezing_gate(FT),
    moisture::AbstractMoistureScalar = NoMoistureScalar(),
    oxygen::AbstractOxygenScalar = NoOxygenScalar(),
    routing::AbstractTemperatureRouting = SoilTempRouting(),
    seconds_per_year::Real = FT(primal_float_type(FT)(31557600)),
) where {FT<:Real}
    dk = pnas_dk_model(; mu_ea, sigma_ea, tau_ref, t_ref, n_nodes, gas_constant)
    return DisorderedSoilModel(
        dk;
        temperature_gate = freezing_gate,
        moisture = moisture,
        oxygen = oxygen,
        routing = routing,
        seconds_per_year = FT(seconds_per_year),
    )
end

function VerticalSoilColumn(
    layered::AbstractLayeredModel;
    temperature_gate::Union{Nothing,AbstractTemperatureScalar} = nothing,
    moisture::AbstractMoistureScalar = NoMoistureScalar(),
    oxygen::AbstractOxygenScalar = NoOxygenScalar(),
    routing::AbstractTemperatureRouting = SoilTempRouting(),
    depth_efolding::Union{Nothing,Real} = nothing,
    seconds_per_year::Real = 31557600.0,
)
    require_same_precision(VerticalSoilColumn, moisture, oxygen, routing, seconds_per_year)
    temperature_gate !== nothing && require_same_precision(VerticalSoilColumn, temperature_gate, seconds_per_year)
    depth_efolding !== nothing && require_same_precision(VerticalSoilColumn, depth_efolding, seconds_per_year)
    primal_value(seconds_per_year) > 0 ||
        throw(ArgumentError("seconds_per_year must be positive"))
    FT = typeof(float(seconds_per_year))
    P = primal_float_type(FT)
    base_soil = DisorderedSoilModel(
        layered.base;
        temperature_gate = temperature_gate,
        moisture = moisture,
        oxygen = oxygen,
        routing = routing,
        seconds_per_year = FT(seconds_per_year),
    )
    dz_ft = FT[FT(P(x)) for x in layered.dz]
    w_ft = FT[FT(P(x)) for x in layered.w]
    sec = FT(seconds_per_year)
    d_ft = layered.D isa Real ? (FT(P(layered.D)) / sec) : FT[FT(P(x)) / sec for x in layered.D]
    v_ft = if layered isa AdvectiveLayeredModel
        layered.v isa Real ? (FT(P(layered.v)) / sec) : FT[FT(P(x)) / sec for x in layered.v]
    else
        zero(FT)
    end
    return VerticalSoilColumn(;
        base = base_soil,
        dz = dz_ft,
        diffusivity = d_ft,
        advection = v_ft,
        input_weights = w_ft,
        mix_mask = layered.mix,
        depth_efolding = depth_efolding,
    )
end

function pnas_vertical_soil_column(
    ::Type{FT} = Float64;
    dz::AbstractVector{<:Real} = vcat(
        fill(FT(primal_float_type(FT)(1) / primal_float_type(FT)(10)), 10),
        fill(FT(primal_float_type(FT)(1) / primal_float_type(FT)(4)), 4),
    ),
    mu_ea::Real = 55.0,
    sigma_ea::Real = 5.0,
    tau_ref::Real = 11.766183441958892,
    t_ref::Real = 283.15,
    n_nodes::Integer = 28,
    gas_constant::Real = R_GAS,
    d_cm2_yr::Real = FT(primal_float_type(FT)(31232055166201125) / primal_float_type(FT)(10000000000000000)),
    v_mm_yr::Real = FT(primal_float_type(FT)(12979520793176383) / primal_float_type(FT)(100000000000000000)),
    root_fraction::Real = FT(primal_float_type(FT)(1) / primal_float_type(FT)(4)),
    root_efolding::Real = FT(primal_float_type(FT)(1) / primal_float_type(FT)(4)),
    freezing_gate::AbstractTemperatureScalar = pnas_freezing_gate(FT),
    moisture::AbstractMoistureScalar = NoMoistureScalar(),
    oxygen::AbstractOxygenScalar = NoOxygenScalar(),
    routing::AbstractTemperatureRouting = SoilTempRouting(),
    depth_efolding::Union{Nothing,Real} = nothing,
    seconds_per_year::Real = FT(primal_float_type(FT)(31557600)),
) where {FT<:Real}
    require_same_precision(
        pnas_vertical_soil_column,
        dz, d_cm2_yr, v_mm_yr, root_fraction, root_efolding,
        freezing_gate, moisture, oxygen, routing, seconds_per_year,
    )
    depth_efolding !== nothing && require_same_precision(pnas_vertical_soil_column, depth_efolding, seconds_per_year)
    P = primal_float_type(FT)
    sec = FT(seconds_per_year)
    base_m = pnas_disordered_soil_model(
        FT;
        mu_ea = mu_ea,
        sigma_ea = sigma_ea,
        tau_ref = tau_ref,
        t_ref = t_ref,
        n_nodes = n_nodes,
        gas_constant = gas_constant,
        freezing_gate = freezing_gate,
        moisture = moisture,
        oxygen = oxygen,
        routing = routing,
        seconds_per_year = sec,
    )
    d_m2_s = (FT(d_cm2_yr) * FT(inv(P(10000)))) / sec
    v_m_s = (FT(v_mm_yr) * FT(inv(P(1000)))) / sec
    w_in = surface_and_root_input_weights(dz; root_fraction = FT(root_fraction), root_efolding = FT(root_efolding))
    return VerticalSoilColumn(;
        base = base_m,
        dz = dz,
        diffusivity = d_m2_s,
        advection = v_m_s,
        input_weights = collect(w_in),
        depth_efolding = depth_efolding,
    )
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

function to_disordered_kinetics_column(
    col::VerticalSoilColumn,
    layer_envs_ref::AbstractVector{<:SoilEnvironment};
    seconds_per_year::Real = 31557600.0,
)
    primal_value(seconds_per_year) > 0 ||
        throw(ArgumentError("seconds_per_year must be positive"))
    isinf(primal_value(col.depth_efolding)) ||
        throw(ArgumentError("DisorderedKinetics.AbstractLayeredModel has no empirical depth_efolding; require depth_efolding == Inf"))
    length(layer_envs_ref) == length(col.dz) ||
        throw(DimensionMismatch("layer_envs_ref must match column layer count $(length(col.dz))"))

    base_dk = if col.base isa DisorderedSoilWrapper
        col.base.dk_model
    elseif col.base isa CompartmentalCascade
        to_disordered_kinetics_model(col.base, first(layer_envs_ref); seconds_per_year)
    else
        throw(ArgumentError("unsupported column base model $(typeof(col.base))"))
    end

    sec_f64 = Float64(primal_value(seconds_per_year))
    dz_f64 = Float64[Float64(primal_value(x)) for x in col.dz]
    w_f64 = Float64[Float64(primal_value(x)) for x in col.input_weights]
    d_f64 = isempty(col.diffusivity) ? 0.0 : Float64[Float64(primal_value(x)) * sec_f64 for x in col.diffusivity]
    v_f64 = Float64[Float64(primal_value(x)) * sec_f64 for x in col.advection]
    if all(iszero, v_f64)
        return LayeredModel(
            base_dk;
            dz = dz_f64,
            D = d_f64,
            input_profile = w_f64,
            mix = col.mix_mask,
        )
    end
    return AdvectiveLayeredModel(
        base_dk;
        dz = dz_f64,
        D = d_f64,
        v = v_f64,
        input_profile = w_f64,
        mix = col.mix_mask,
    )
end

end # module SoilBiogeochemistryDisorderedKineticsExt
