module SoilBiogeochemistryDisorderedKineticsExt

using DisorderedKinetics: DisorderedKinetics, AbstractLayeredModel, AdvectiveLayeredModel,
    ArrheniusXi, CascadeModel, CenturyArctanXi, CompartmentalModel, ConstantXi, DKModel,
    GaussianEa, LayeredModel, ParallelPools, Q10Xi, R_GAS, RothCXi, TemperatureResponse,
    from_reference, gausshermite
import DisorderedKinetics: compartmental_matrix, input_partition, labels, ncompartments,
    node_energies, xi
using LinearAlgebra: Diagonal, I, LAPACKException, SingularException, ZeroPivotException
using SoilBiogeochemistry: SoilBiogeochemistry, AbstractMoistureScalar, AbstractOxygenScalar,
    AbstractRateModifier, AbstractSoilBGCModel, AbstractTemperatureRouting,
    AbstractTemperatureScalar, AirTempRouting, CappedModifier, CompartmentalCascade,
    ConstantTempScalar, MultiplicativeModifier, NoMoistureScalar, NoOxygenScalar,
    SoilEnvironment, SoilTempRouting, TopLayerFreezeGateRouting, decay_fraction,
    environmental_modifier, expm_affine_operators, expm_affine_step, is_exact_zero_scalar,
    is_finite_scalar, load_soil_reference_params, moisture_scalar, oxygen_scalar, phi1_decay,
    pnas_freezing_gate, primal_float_type,
    primal_value, require_same_precision, routed_temperature,
    surface_and_root_input_weights, temperature_scalar

@inline _srat(::Type{P}, r::Rational{<:Integer}) where {P<:Real} =
    primal_float_type(P)(numerator(r)) / primal_float_type(P)(denominator(r))

function _ext_dec_rat(x::Real)
    s = lowercase(string(Float64(x)))
    parts_e = split(s, 'e')
    mant = parts_e[1]
    exp10 = length(parts_e) == 2 ? parse(Int, parts_e[2]) : 0
    parts_d = split(mant, '.')
    ip = parts_d[1]
    fp = length(parts_d) == 2 ? parts_d[2] : ""
    num = parse(Int128, ip * fp)
    k = length(fp) - exp10
    return k >= 0 ? (num // (Int128(10) ^ k)) : ((num * (Int128(10) ^ (-k))) // Int128(1))
end

const _SOIL_DEFAULTS = let raw = load_soil_reference_params()
    cst = raw["constants"]
    num = raw["numerical"]
    dk_can = raw["disordered_kinetics"]["pnas_2026"]
    dk_ill = raw["disordered_kinetics"]["pnas_2026_illustration"]
    dk_cru = raw["disordered_kinetics"]["pnas_2026_cru_global_fit"]
    dk_blo = raw["disordered_kinetics"]["pnas_2026_blodgett_cru_fit"]
    dk_xi = raw["disordered_kinetics"]["xi_curves"]
    (
        seconds_per_year = _ext_dec_rat(cst["seconds_per_year"]),
        seconds_per_year_f64 = Float64(cst["seconds_per_year"]),
        gas_constant_kj = _ext_dec_rat(cst["gas_constant_kj"]),
        freezing_point = _ext_dec_rat(cst["freezing_point"]),
        cm2_to_m2 = _ext_dec_rat(cst["cm2_to_m2"]),
        mm_to_m = _ext_dec_rat(cst["mm_to_m"]),
        q10_decade_k = _ext_dec_rat(cst["q10_decade_k"]),
        phi1_taylor_cutoff = _ext_dec_rat(num["phi1_taylor_cutoff"]),
        fd_temp_step_f32 = Float32(num["fd_temp_step_f32"]),
        fd_temp_step_f64 = Float64(num["fd_temp_step_f64"]),
        uniform_rel_tol_f32 = Float32(num["uniform_rel_tol_f32"]),
        uniform_rel_tol_f64 = Float64(num["uniform_rel_tol_f64"]),
        uniform_floor_f32 = Float32(num["uniform_floor_f32"]),
        uniform_floor_f64 = Float64(num["uniform_floor_f64"]),
        probe_temps_k = Tuple(_ext_dec_rat(v) for v in num["probe_temps_k"]),
        pnas = (
            default_top_dz = _ext_dec_rat(dk_can["default_top_dz_m"]),
            default_bot_dz = _ext_dec_rat(dk_can["default_bot_dz_m"]),
            canonical = (
                mu_ea = _ext_dec_rat(dk_can["mu_ea_kj_mol"]),
                sigma_ea = _ext_dec_rat(dk_can["sigma_ea_kj_mol"]),
                tau_ref = _ext_dec_rat(dk_can["tau_ref_yr"]),
                t_ref = _ext_dec_rat(dk_can["t_ref_k"]),
                d_cm2_yr = _ext_dec_rat(dk_can["d_cm2_yr"]),
                v_mm_yr = _ext_dec_rat(dk_can["v_ref_mm_yr"]),
                root_fraction = _ext_dec_rat(dk_can["root_fraction"]),
                root_efolding = _ext_dec_rat(dk_can["root_efolding_m"]),
            ),
            illustration = (
                mu_ea = _ext_dec_rat(dk_ill["mu_ea_kj_mol"]),
                sigma_ea = _ext_dec_rat(dk_ill["sigma_ea_kj_mol"]),
                tau_ref = _ext_dec_rat(dk_ill["tau_ref_yr"]),
                t_ref = _ext_dec_rat(dk_ill["t_ref_k"]),
                d_cm2_yr = _ext_dec_rat(dk_can["d_cm2_yr"]),
                v_mm_yr = _ext_dec_rat(dk_can["v_ref_mm_yr"]),
                root_fraction = _ext_dec_rat(dk_can["root_fraction"]),
                root_efolding = _ext_dec_rat(dk_can["root_efolding_m"]),
            ),
            cru_global_fit = (
                mu_ea = _ext_dec_rat(dk_cru["mu_ea_kj_mol"]),
                sigma_ea = _ext_dec_rat(dk_cru["sigma_ea_kj_mol"]),
                tau_ref = _ext_dec_rat(dk_cru["tau_ref_yr"]),
                t_ref = _ext_dec_rat(dk_cru["t_ref_k"]),
                d_cm2_yr = _ext_dec_rat(dk_cru["d_cm2_yr"]),
                v_mm_yr = _ext_dec_rat(dk_cru["v_ref_mm_yr"]),
                root_fraction = _ext_dec_rat(dk_cru["root_fraction"]),
                root_efolding = _ext_dec_rat(dk_cru["root_efolding_m"]),
            ),
            blodgett_cru_fit = (
                mu_ea = _ext_dec_rat(dk_blo["mu_ea_kj_mol"]),
                sigma_ea = _ext_dec_rat(dk_blo["sigma_ea_kj_mol"]),
                tau_ref = _ext_dec_rat(dk_blo["tau_ref_yr"]),
                t_ref = _ext_dec_rat(dk_blo["t_ref_k"]),
                d_cm2_yr = _ext_dec_rat(dk_blo["d_cm2_yr"]),
                v_mm_yr = _ext_dec_rat(dk_blo["v_mm_yr"]),
                root_fraction = _ext_dec_rat(dk_blo["root_fraction"]),
                root_efolding = _ext_dec_rat(dk_blo["root_efolding_m"]),
            ),
            xi = (
                catanf_c1 = _ext_dec_rat(dk_xi["catanf_c1"]),
                catanf_c2 = _ext_dec_rat(dk_xi["catanf_c2"]),
                catanf_c3 = _ext_dec_rat(dk_xi["catanf_c3"]),
                catanf_c4 = _ext_dec_rat(dk_xi["catanf_c4"]),
                catanf_floor_scale = _ext_dec_rat(dk_xi["catanf_floor_scale"]),
                catanf_floor_tc = _ext_dec_rat(dk_xi["catanf_floor_tc"]),
                rothc_min_tc = _ext_dec_rat(dk_xi["rothc_min_tc"]),
                rothc_num = _ext_dec_rat(dk_xi["rothc_num"]),
                rothc_exp_num = _ext_dec_rat(dk_xi["rothc_exp_num"]),
                rothc_tc_shift = _ext_dec_rat(dk_xi["rothc_tc_shift"]),
            ),
        ),
    )
end

const _expm_step_operators = expm_affine_operators
const _expm_step_state = expm_affine_step
const _is_exact_zero_scalar = is_exact_zero_scalar
const _phi1_decay = phi1_decay

@inline _primal_max(a::Real, b::Real) =
    (T = promote_type(typeof(a), typeof(b)); primal_value(a) >= primal_value(b) ? T(a) : T(b))

@inline function _root_array(a::AbstractArray)
    p = parent(a)
    while p !== a
        a = p
        p = parent(a)
    end
    return a
end

@inline function _work_scalar_type(::Type{T}) where {T<:Real}
    primal_float_type(T) === Float32 || return T
    W = promote_type(T, Float64)
    return isconcretetype(W) ? W : T
end

@inline function _arrays_may_alias(a::AbstractArray, b::AbstractArray)
    a === b && return true
    ra = _root_array(a)
    rb = _root_array(b)
    ra === rb && return true
    if ra isa Array && rb isa Array
        na = UInt(sizeof(ra))
        nb = UInt(sizeof(rb))
        (iszero(na) || iszero(nb)) && return false
        return GC.@preserve ra rb begin
            pa = UInt(pointer(ra))
            pb = UInt(pointer(rb))
            pa >= pb ? (pa - pb < nb) : (pb - pa < na)
        end
    end
    return false
end

function _to_onebased_vector(v::AbstractVector{T}) where {T}
    out = Vector{T}(undef, length(v))
    for (k, i) in enumerate(eachindex(v))
        @inbounds out[k] = v[i]
    end
    return out
end

function _to_onebased_matrix(A::AbstractMatrix{T}) where {T}
    m, n = size(A)
    out = Matrix{T}(undef, m, n)
    for (cj, j) in enumerate(axes(A, 2)), (ci, i) in enumerate(axes(A, 1))
        @inbounds out[ci, cj] = A[i, j]
    end
    return out
end

function _to_onebased_matrix(::Type{T}, A::AbstractMatrix) where {T}
    m, n = size(A)
    out = Matrix{T}(undef, m, n)
    for (cj, j) in enumerate(axes(A, 2)), (ci, i) in enumerate(axes(A, 1))
        @inbounds out[ci, cj] = T(A[i, j])
    end
    return out
end

function _safe_linear_solve(A, rhs, msg::AbstractString)
    sol = try
        A \ rhs
    catch err
        if err isa SingularException || err isa ZeroPivotException || err isa LAPACKException
            throw(DomainError(A, msg))
        end
        rethrow()
    end
    all(is_finite_scalar, sol) || throw(DomainError(A, msg))
    return sol
end

@inline function _phi1_and_complement(k::Real, dt::Real)
    x = k * dt
    T = typeof(x)
    P = primal_float_type(T)
    xp = abs(primal_value(x))
    if xp > _srat(P, _SOIL_DEFAULTS.phi1_taylor_cutoff)
        em = expm1(-x)
        phi1 = (-em) / x
        om = xp >= one(P) ? (one(T) - phi1) : (x + em) / x
        return phi1, om
    end
    term = x / T(P(2))
    acc = term
    n_lim = P === Float32 ? 8 : (P === Float64 ? 15 : 256)
    tol = eps(P)
    extra = 0
    for m in 1:n_lim
        term = -(term * x) / T(P(m + 2))
        acc += term
        if P !== Float32 && P !== Float64
            tp = abs(primal_value(term))
            if m >= 6 && (iszero(tp) || tp <= tol * max(abs(primal_value(acc)), one(P)))
                extra += 1
                extra >= 4 && break
            end
        end
    end
    return one(T) - acc, acc
end

@inline _modifier_routing(m::MultiplicativeModifier) = m.routing
@inline _modifier_routing(m::CappedModifier) = _modifier_routing(m.base)
@inline _modifier_routing(::AbstractRateModifier) = SoilTempRouting()

@inline function _env_at_temperature(env::SoilEnvironment, routing::AbstractTemperatureRouting, T_val)
    z = zero(T_val)
    if routing isa AirTempRouting
        return SoilEnvironment(
            env.t_soil + z, T_val + zero(env.t_air), env.theta_liq + z, env.theta_ice + z,
            env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
            env.precip_rate + z, env.o2_scalar + z, env.t_top_soil + z,
        )
    elseif routing isa TopLayerFreezeGateRouting
        return SoilEnvironment(
            T_val + zero(env.t_soil), env.t_air + z, env.theta_liq + z, env.theta_ice + z,
            env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
            env.precip_rate + z, env.o2_scalar + z, T_val + zero(env.t_top_soil),
        )
    end
    return SoilEnvironment(
        T_val + zero(env.t_soil), env.t_air + z, env.theta_liq + z, env.theta_ice + z,
        env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
        env.precip_rate + z, env.o2_scalar + z, env.t_top_soil + z,
    )
end

@inline function _perturb_routed_env(env::SoilEnvironment, routing::AbstractTemperatureRouting, dh)
    z = zero(dh)
    if routing isa AirTempRouting
        return SoilEnvironment(
            env.t_soil + z, env.t_air + dh, env.theta_liq + z, env.theta_ice + z,
            env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
            env.precip_rate + z, env.o2_scalar + z, env.t_top_soil + z,
        )
    elseif routing isa TopLayerFreezeGateRouting
        return SoilEnvironment(
            env.t_soil + dh, env.t_air + z, env.theta_liq + z, env.theta_ice + z,
            env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
            env.precip_rate + z, env.o2_scalar + z, env.t_top_soil + dh,
        )
    end
    return SoilEnvironment(
        env.t_soil + dh, env.t_air + z, env.theta_liq + z, env.theta_ice + z,
        env.theta_sat + z, env.theta_fc + z, env.theta_wilt + z, env.psi_mpa + z,
        env.precip_rate + z, env.o2_scalar + z, env.t_top_soil + z,
    )
end

@inline function _safe_temp_step(::Type{T}, env::SoilEnvironment, routing::AbstractTemperatureRouting) where {T<:Real}
    P = primal_float_type(T)
    h_base = P === Float32 ? P(_SOIL_DEFAULTS.fd_temp_step_f32) : (P === Float64 ? P(_SOIL_DEFAULTS.fd_temp_step_f64) : cbrt(eps(P)))
    h_lim = primal_value(routed_temperature(routing, env)) / P(4)
    if routing isa TopLayerFreezeGateRouting
        h_lim = min(h_lim, primal_value(env.t_top_soil) / P(4))
    end
    return T(min(h_base, h_lim))
end

import SoilBiogeochemistry: DisorderedSoilModel, VerticalSoilColumn, compartmental_operator,
    is_diagonal_pool_model, model_scalar_type, npools, periodic_steady_state_carbon,
    pnas_disordered_soil_model, pnas_dk_model, pnas_vertical_soil_column,
    pool_activation_energies, pool_input_fractions, soil_respiration,
    steady_age_amplification, steady_mean_age, steady_radiocarbon_modern,
    steady_state_carbon, steady_transit_time, step_soil_carbon, step_soil_carbon!,
    to_disordered_kinetics_column, to_disordered_kinetics_model

function _gh_normalized(::Type{P}, n_nodes::Int) where {P<:AbstractFloat}
    n_nodes >= 1 || throw(ArgumentError("n_nodes must be >= 1"))
    x64, w64 = gausshermite(n_nodes)
    u64 = w64 ./ sum(w64)
    P === Float64 && return x64, u64
    if P === Float32
        u32 = Float32.(u64)
        return Float32.(x64), u32 ./ sum(u32)
    end
    n_nodes == 1 && return P[zero(P)], P[one(P)]
    xs = P.(x64)
    us = Vector{P}(undef, n_nodes)
    two = P(2)
    c0 = P(pi) ^ (-inv(P(4)))
    sqrt_pi = sqrt(P(pi))
    for i in 1:n_nodes
        x = xs[i]
        for _ in 1:8
            h_prev = zero(P)
            h_curr = c0
            for k in 1:n_nodes
                h_next = sqrt(two / P(k)) * x * h_curr - sqrt(P(k - 1) / P(k)) * h_prev
                h_prev = h_curr
                h_curr = h_next
            end
            dh = sqrt(two * P(n_nodes)) * h_prev
            x -= h_curr / dh
        end
        xs[i] = x
        h_prev = zero(P)
        h_curr = c0
        sum_sq = h_curr * h_curr
        for k in 1:(n_nodes - 1)
            h_next = sqrt(two / P(k)) * x * h_curr - sqrt(P(k - 1) / P(k)) * h_prev
            h_prev = h_curr
            h_curr = h_next
            sum_sq += h_curr * h_curr
        end
        us[i] = inv(sum_sq * sqrt_pi)
    end
    us ./= sum(us)
    return xs, us
end

struct DisorderedSoilWrapper{
    M<:CompartmentalModel,
    TG<:AbstractTemperatureScalar,
    MW<:AbstractMoistureScalar,
    OX<:AbstractOxygenScalar,
    RT<:AbstractTemperatureRouting,
    FT<:Real,
    NE<:Union{Nothing,Vector{FT}},
    LP<:Union{Nothing,FT},
} <: AbstractSoilBGCModel
    dk_model::M
    temperature_gate::TG
    moisture::MW
    oxygen::OX
    routing::RT
    seconds_per_year::FT
    node_ea::NE
    input_weights::Vector{FT}
    log_prefactor::LP
    gas_constant::FT
end

@inline function _input_partition_typed(::Type{P}, dk_model::CompartmentalModel) where {P<:AbstractFloat}
    u_raw = P.(collect(input_partition(dk_model)))
    s = sum(u_raw)
    return s > zero(P) ? (u_raw ./ s) : u_raw
end

function DisorderedSoilModel(
    dk_model::CompartmentalModel;
    temperature_gate::Union{Nothing,AbstractTemperatureScalar} = nothing,
    moisture::AbstractMoistureScalar = NoMoistureScalar(),
    oxygen::AbstractOxygenScalar = NoOxygenScalar(),
    routing::AbstractTemperatureRouting = SoilTempRouting(),
    seconds_per_year::Real = _SOIL_DEFAULTS.seconds_per_year_f64,
)
    if dk_model isa AbstractLayeredModel
        throw(ArgumentError(
            "LayeredModel / AdvectiveLayeredModel is a 1D column; wrap it with VerticalSoilColumn(layered; ...) instead of DisorderedSoilModel",
        ))
    end
    require_same_precision(DisorderedSoilModel, moisture, oxygen, routing, seconds_per_year)
    (is_finite_scalar(seconds_per_year) && primal_value(seconds_per_year) > 0) ||
        throw(ArgumentError("seconds_per_year must be finite and positive"))
    FT = typeof(float(seconds_per_year))
    P = primal_float_type(FT)
    t_gate = temperature_gate === nothing ? ConstantTempScalar(one(FT)) : temperature_gate
    require_same_precision(DisorderedSoilModel, t_gate, seconds_per_year)

    r_default = P === Float64 ? FT(R_GAS) : FT(_srat(P, _SOIL_DEFAULTS.gas_constant_kj))
    if dk_model isa DKModel
        if dk_model.dist isa GaussianEa && P !== Float64
            xs, us = _gh_normalized(P, length(dk_model.E))
            mu_p = P(dk_model.dist.μE)
            sig_p = P(dk_model.dist.σE)
            sqrt2 = sqrt(P(2))
            e_vec = FT[FT(mu_p + sig_p * sqrt2 * xs[i]) for i in eachindex(xs)]
            u_vec = FT[FT(us[i]) for i in eachindex(us)]
        else
            e_vec = FT[FT(P(e)) for e in dk_model.E]
            u_vec = FT.(_input_partition_typed(P, dk_model))
        end
        log_a = FT(log(P(dk_model.A)))
        r_val = FT(P(dk_model.R))
        return DisorderedSoilWrapper{
            typeof(dk_model),typeof(t_gate),typeof(moisture),typeof(oxygen),typeof(routing),
            FT,Vector{FT},FT,
        }(
            dk_model, t_gate, moisture, oxygen, routing, FT(seconds_per_year),
            e_vec, u_vec, log_a, r_val,
        )
    end

    u_vec = FT.(_input_partition_typed(P, dk_model))
    e_opt = if dk_model isa ParallelPools && dk_model.energies !== nothing
        FT[FT(P(e)) for e in dk_model.energies]
    else
        nothing
    end
    return DisorderedSoilWrapper{
        typeof(dk_model),typeof(t_gate),typeof(moisture),typeof(oxygen),typeof(routing),
        FT,typeof(e_opt),Nothing,
    }(
        dk_model, t_gate, moisture, oxygen, routing, FT(seconds_per_year),
        e_opt, u_vec, nothing, r_default,
    )
end

@inline model_scalar_type(
    ::DisorderedSoilWrapper{<:Any,<:Any,<:Any,<:Any,<:Any,FT},
) where {FT} = FT

@inline npools(m::DisorderedSoilWrapper) = length(m.input_weights)
@inline pool_input_fractions(m::DisorderedSoilWrapper) = copy(m.input_weights)

function is_diagonal_pool_model(m::DisorderedSoilWrapper)
    m.log_prefactor !== nothing && return true
    dk = m.dk_model
    dk isa Union{DKModel,ParallelPools} && return true
    dk isa CascadeModel && return !dk.transfers
    return false
end

function pool_activation_energies(
    m::DisorderedSoilWrapper{<:Any,<:Any,<:Any,<:Any,<:Any,FT},
    env::SoilEnvironment;
    include_gate::Bool = false,
) where {FT}
    require_same_precision(pool_activation_energies, m.seconds_per_year, env)
    t_routed = routed_temperature(m.routing, env)
    abio_0 = _abio_scale(m, env)
    T = promote_type(FT, typeof(env.t_soil), typeof(t_routed), typeof(abio_0), typeof(m.gas_constant))
    P = primal_float_type(T)
    t_eff = T(t_routed)
    h = _safe_temp_step(T, env, m.routing)
    two_h = h + h
    r_kj = m.log_prefactor !== nothing ? T(m.gas_constant) : T(_srat(P, _SOIL_DEFAULTS.gas_constant_kj))
    rt2 = r_kj * t_eff * t_eff
    n = npools(m)

    if m.node_ea !== nothing && !include_gate
        return T[T(e) for e in m.node_ea]
    end
    if m.log_prefactor !== nothing && m.node_ea !== nothing
        env_p = _perturb_routed_env(env, m.routing, h)
        env_m = _perturb_routed_env(env, m.routing, -h)
        ab_p = _abio_scale(m, env_p)
        ab_m = _abio_scale(m, env_m)
        if primal_value(ab_p) > 0 && primal_value(ab_m) > 0
            ea_gate = T(rt2 * (log(ab_p) - log(ab_m)) / two_h)
            return T[T(e) + ea_gate for e in m.node_ea]
        end
        fg_p = temperature_scalar(m.temperature_gate, env_p, m.routing)
        fg_m = temperature_scalar(m.temperature_gate, env_m, m.routing)
        if primal_value(fg_p) > 0 && primal_value(fg_m) > 0
            ea_gate = T(rt2 * (log(fg_p) - log(fg_m)) / two_h)
            return T[T(e) + ea_gate for e in m.node_ea]
        end
        return zeros(T, n)
    end

    inv_sec = inv(m.seconds_per_year)
    if !include_gate
        Bp_raw = _dk_operator_scaled(m.dk_model, t_eff + h, inv_sec, P)
        Bm_raw = _dk_operator_scaled(m.dk_model, t_eff - h, inv_sec, P)
        out = Vector{T}(undef, n)
        @inbounds for j in 1:n
            kp = Bp_raw isa Diagonal ? -Bp_raw.diag[j] : -Bp_raw[j, j]
            km = Bm_raw isa Diagonal ? -Bm_raw.diag[j] : -Bm_raw[j, j]
            out[j] = (primal_value(kp) > 0 && primal_value(km) > 0) ?
                T(rt2 * (log(kp) - log(km)) / two_h) : zero(T)
        end
        return out
    end

    env_p = _perturb_routed_env(env, m.routing, h)
    env_m = _perturb_routed_env(env, m.routing, -h)
    Bp = compartmental_operator(m, env_p)
    Bm = compartmental_operator(m, env_m)
    t_eff_p = routed_temperature(m.routing, env_p)
    t_eff_m = routed_temperature(m.routing, env_m)
    fg_p = temperature_scalar(m.temperature_gate, env_p, m.routing) * inv_sec
    fg_m = temperature_scalar(m.temperature_gate, env_m, m.routing) * inv_sec
    Bp_th = _dk_operator_scaled(m.dk_model, t_eff_p, fg_p, P)
    Bm_th = _dk_operator_scaled(m.dk_model, t_eff_m, fg_m, P)
    out = Vector{T}(undef, n)
    @inbounds for j in 1:n
        kp = Bp isa Diagonal ? -Bp.diag[j] : -Bp[j, j]
        km = Bm isa Diagonal ? -Bm.diag[j] : -Bm[j, j]
        if primal_value(kp) > 0 && primal_value(km) > 0
            out[j] = T(rt2 * (log(kp) - log(km)) / two_h)
        else
            kp_t = Bp_th isa Diagonal ? -Bp_th.diag[j] : -Bp_th[j, j]
            km_t = Bm_th isa Diagonal ? -Bm_th.diag[j] : -Bm_th[j, j]
            if primal_value(kp_t) > 0 && primal_value(km_t) > 0
                out[j] = T(rt2 * (log(kp_t) - log(km_t)) / two_h)
            else
                out[j] = zero(T)
            end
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
    P(r.q10) ^ ((t_eff - P(r.Tref)) / _srat(P, _SOIL_DEFAULTS.q10_decade_k))

@inline function _cast_precision(::Type{P}, ref, val) where {P<:AbstractFloat}
    V = typeof(val)
    primal_float_type(V) === P && return val
    (val isa AbstractFloat || val isa Integer) && return P(val)
    return convert(typeof(ref), val)
end

@inline function _catanf_typed(::Type{P}, tc) where {P}
    pi_p = P(pi)
    xi_p = _SOIL_DEFAULTS.pnas.xi
    c1 = _srat(P, xi_p.catanf_c1)
    c2 = _srat(P, xi_p.catanf_c2)
    c3 = _srat(P, xi_p.catanf_c3)
    c4 = _srat(P, xi_p.catanf_c4)
    raw = c1 + (c2 / pi_p) * atan(pi_p * c3 * (tc - c4))
    floor_val = _srat(P, xi_p.catanf_floor_scale) *
        (c1 + (c2 / pi_p) * atan(pi_p * c3 * (_srat(P, xi_p.catanf_floor_tc) - c4)))
    return primal_value(raw) >= primal_value(floor_val) ? raw : oftype(raw, floor_val)
end

@inline function _xi_typed(::Type{P}, r::CenturyArctanXi, t_eff) where {P}
    t0 = _srat(P, _SOIL_DEFAULTS.freezing_point)
    return _catanf_typed(P, t_eff - t0) / _catanf_typed(P, P(r.Tref) - t0)
end

@inline function _rothc_typed(::Type{P}, tc) where {P}
    xi_p = _SOIL_DEFAULTS.pnas.xi
    primal_value(tc) < _srat(P, xi_p.rothc_min_tc) && return zero(tc)
    return _srat(P, xi_p.rothc_num) /
        (one(tc) + exp(_srat(P, xi_p.rothc_exp_num) / (tc + _srat(P, xi_p.rothc_tc_shift))))
end

@inline function _xi_typed(::Type{P}, r::RothCXi, t_eff) where {P}
    t0 = _srat(P, _SOIL_DEFAULTS.freezing_point)
    return _rothc_typed(P, t_eff - t0) / _rothc_typed(P, P(r.Tref) - t0)
end

@inline function _xi_typed(::Type{P}, r::TemperatureResponse, t_eff) where {P}
    val = xi(r, t_eff)
    return _cast_precision(P, t_eff, val)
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
    B_yr = compartmental_matrix(dk_model, t_eff)
    if B_yr isa Diagonal
        return Diagonal(map(x -> _cast_precision(P, t_eff, x) * scale, B_yr.diag))
    end
    B_mat = _to_onebased_matrix(B_yr)
    return map(x -> _cast_precision(P, t_eff, x) * scale, B_mat)
end

function compartmental_operator(m::DisorderedSoilWrapper, env::SoilEnvironment)
    require_same_precision(
        compartmental_operator, m.temperature_gate, m.moisture, m.oxygen, m.routing, m.seconds_per_year, env,
    )
    t_eff = routed_temperature(m.routing, env)
    scale = _abio_scale(m, env)
    if m.node_ea !== nothing && m.log_prefactor !== nothing
        denom = m.gas_constant * t_eff
        rates = exp.(m.log_prefactor .- (m.node_ea ./ denom))
        return Diagonal((.-rates) .* scale)
    end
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
    B_mat = _to_onebased_matrix(B)
    n = size(B_mat, 1)
    p_idx = collect(eachindex(pools))
    s = zero(promote_type(eltype(B_mat), eltype(pools)))
    @inbounds for j in 1:n
        col_sum = zero(eltype(B_mat))
        for i in 1:n
            col_sum += B_mat[i, j]
        end
        s += _primal_max(-col_sum, zero(col_sum)) * pools[p_idx[j]]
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
    _arrays_may_alias(c_next, c_curr) && (c_curr = copy(c_curr))
    u = m.input_weights
    B = compartmental_operator(m, env)
    ax = axes(c_next, 1)

    if B isa Diagonal
        d = B.diag
        rh_mass = zero(T)
        for (j, i_ax) in enumerate(ax)
            @inbounds k_j = (-d[j]) * depth_factor
            f_j = decay_fraction(k_j, dt)
            phi1_j, om_phi1_j = _phi1_and_complement(k_j, dt)
            @inbounds c_j = c_curr[i_ax]
            decayed = c_j * f_j
            @inbounds in_j = u[j] * litter_flux * dt
            @inbounds c_next[i_ax] = T(c_j - decayed + in_j * phi1_j)
            rh_mass = T(rh_mass + decayed + in_j * om_phi1_j)
        end
        return c_next, T(rh_mass / dt)
    end

    B_raw = _to_onebased_matrix(B)
    B_mat = Matrix{T}(undef, n, n)
    r_resp = Vector{T}(undef, n)
    c0_vec = Vector{T}(undef, n)
    j_vec = Vector{T}(undef, n)
    df_t = T(depth_factor)
    for (j, i_ax) in enumerate(ax)
        @inbounds c0_vec[j] = T(c_curr[i_ax])
        @inbounds j_vec[j] = T(u[j] * litter_flux)
        col_sum = zero(T)
        @inbounds for i in 1:n
            val = T(B_raw[i, j]) * df_t
            B_mat[i, j] = val
            col_sum += val
        end
        @inbounds r_resp[j] = _primal_max(-col_sum, zero(T))
    end
    c_out, rh_mass = _expm_step_state(B_mat, r_resp, c0_vec, j_vec, T(dt))
    for (i, i_ax) in enumerate(ax)
        @inbounds c_next[i_ax] = c_out[i]
    end
    return c_next, T(rh_mass / T(dt))
end

function step_soil_carbon(
    m::DisorderedSoilWrapper,
    c_curr::AbstractVector{<:Real},
    env::SoilEnvironment,
    litter_flux::Real,
    dt::Real;
    depth_factor::Real = one(dt),
)
    require_same_precision(step_soil_carbon, m.seconds_per_year, c_curr, env, litter_flux, dt, depth_factor)
    B = compartmental_operator(m, env)
    T = promote_type(eltype(B), eltype(c_curr), typeof(litter_flux), typeof(dt), typeof(depth_factor))
    c_next = similar(c_curr, T)
    return step_soil_carbon!(c_next, m, c_curr, env, litter_flux, dt; depth_factor)
end

function steady_state_carbon(
    m::DisorderedSoilWrapper,
    env::SoilEnvironment,
    mean_litter_flux::Real,
)
    require_same_precision(steady_state_carbon, m.seconds_per_year, env, mean_litter_flux)
    B = compartmental_operator(m, env)
    u = m.input_weights
    rhs = u .* mean_litter_flux
    return _safe_linear_solve(
        -B, rhs,
        "steady_state_carbon compartmental operator is singular; no unique finite equilibrium exists",
    )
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
    u = m.input_weights
    T = promote_type(eltype(B0), eltype(u), eltype(litter_fluxes), typeof(dt))
    W = _work_scalar_type(T)
    u_w = W[W(u[j]) for j in 1:n]
    dt_w = W(dt)

    if B0 isa Diagonal
        cum_hazard = zeros(W, n)
        b_p = zeros(W, n)
        for t_idx in eachindex(envs, litter_fluxes)
            Bt = compartmental_operator(m, envs[t_idx])
            lit_w = W(litter_fluxes[t_idx])
            d = Bt.diag
            @inbounds for j in 1:n
                k_j = -W(d[j])
                h_j = k_j * dt_w
                cum_hazard[j] += h_j
                b_p[j] = exp(-h_j) * b_p[j] + u_w[j] * lit_w * dt_w * _phi1_decay(k_j, dt_w)
            end
        end
        sol_w = Vector{W}(undef, n)
        for j in 1:n
            if iszero(primal_value(cum_hazard[j]))
                _is_exact_zero_scalar(b_p[j]) ||
                    throw(DomainError(cum_hazard[j], "periodic_steady_state_carbon pool $j has zero cumulative decay with nonzero litter input"))
                sol_w[j] = zero(W)
            else
                sol_w[j] = b_p[j] / (-expm1(-cum_hazard[j]))
            end
        end
        return T === W ? sol_w : T.(sol_w)
    end

    D_cycle = zeros(W, n, n)
    b_p = zeros(W, n)
    for t_idx in eachindex(envs, litter_fluxes)
        B_mat = _to_onebased_matrix(W, compartmental_operator(m, envs[t_idx]))
        lit_w = W(litter_fluxes[t_idx])
        P_step, D_step, Psi_step = _expm_step_operators(B_mat, dt_w)
        D_cycle = D_step .+ D_cycle .+ D_step * D_cycle
        b_p = P_step * b_p .+ Psi_step * (u_w .* lit_w)
    end
    sol_w = if all(_is_exact_zero_scalar, b_p)
        zeros(W, n)
    else
        _safe_linear_solve(
            .-D_cycle, b_p,
            "periodic_steady_state_carbon monodromy defect is singular; no unique periodic equilibrium exists",
        )
    end
    return T === W ? sol_w : T.(sol_w)
end

function steady_transit_time(
    m::DisorderedSoilWrapper,
    env::SoilEnvironment;
    seconds_per_unit::Real = one(env.t_soil),
)
    require_same_precision(steady_transit_time, m.seconds_per_year, env, seconds_per_unit)
    B = compartmental_operator(m, env)
    u = m.input_weights
    z1 = _safe_linear_solve(-B, u, "steady_transit_time compartmental operator is singular")
    return sum(z1) / seconds_per_unit
end

function steady_mean_age(
    m::DisorderedSoilWrapper,
    env::SoilEnvironment;
    seconds_per_unit::Real = one(env.t_soil),
)
    require_same_precision(steady_mean_age, m.seconds_per_year, env, seconds_per_unit)
    B = compartmental_operator(m, env)
    u = m.input_weights
    neg_B = -B
    z1 = _safe_linear_solve(neg_B, u, "steady_mean_age compartmental operator is singular")
    z2 = _safe_linear_solve(neg_B, z1, "steady_mean_age compartmental operator is singular")
    return (sum(z2) / sum(z1)) / seconds_per_unit
end

function steady_age_amplification(m::DisorderedSoilWrapper, env::SoilEnvironment)
    require_same_precision(steady_age_amplification, m.seconds_per_year, env)
    B = compartmental_operator(m, env)
    u = m.input_weights
    neg_B = -B
    z1 = _safe_linear_solve(neg_B, u, "steady_age_amplification compartmental operator is singular")
    z2 = _safe_linear_solve(neg_B, z1, "steady_age_amplification compartmental operator is singular")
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
    u = m.input_weights
    z0 = _safe_linear_solve(-B, u, "steady_radiocarbon_modern compartmental operator is singular")
    if B isa Diagonal
        d = B.diag
        z_rad = [u[j] / (lambda_decay - d[j]) for j in eachindex(d)]
        return sum(z_rad) / sum(z0)
    end
    n = size(B, 1)
    B_mat = _to_onebased_matrix(B)
    T = promote_type(eltype(B_mat), typeof(lambda_decay))
    z_rad = _safe_linear_solve(
        lambda_decay * Matrix{T}(I, n, n) - B_mat, u,
        "steady_radiocarbon_modern radiocarbon operator is singular",
    )
    return sum(z_rad) / sum(z0)
end

@inline _default_pnas_rgas(::Type{Float64}) = R_GAS
@inline _default_pnas_rgas(::Type{P}) where {P<:AbstractFloat} =
    _srat(P, _SOIL_DEFAULTS.gas_constant_kj)

function _pnas_preset_params(::Type{P}, preset::Symbol) where {P<:AbstractFloat}
    raw = if preset === :canonical
        _SOIL_DEFAULTS.pnas.canonical
    elseif preset === :illustration
        _SOIL_DEFAULTS.pnas.illustration
    elseif preset === :cru_global_fit
        _SOIL_DEFAULTS.pnas.cru_global_fit
    elseif preset === :blodgett_cru_fit
        _SOIL_DEFAULTS.pnas.blodgett_cru_fit
    else
        throw(ArgumentError(
            "unknown PNAS preset :$preset; expected :canonical, :illustration, :cru_global_fit, or :blodgett_cru_fit",
        ))
    end
    return (;
        mu_ea = _srat(P, raw.mu_ea),
        sigma_ea = _srat(P, raw.sigma_ea),
        tau_ref = _srat(P, raw.tau_ref),
        t_ref = _srat(P, raw.t_ref),
        d_cm2_yr = _srat(P, raw.d_cm2_yr),
        v_mm_yr = _srat(P, raw.v_mm_yr),
        root_fraction = _srat(P, raw.root_fraction),
        root_efolding = _srat(P, raw.root_efolding),
    )
end

function _raw_pnas_dk_model(;
    preset::Symbol = :canonical,
    mu_ea::Union{Nothing,Real} = nothing,
    sigma_ea::Union{Nothing,Real} = nothing,
    tau_ref::Union{Nothing,Real} = nothing,
    t_ref::Union{Nothing,Real} = nothing,
    n_nodes::Integer = 28,
    gas_constant::Real = R_GAS,
)
    pars = _pnas_preset_params(Float64, preset)
    mu_v = mu_ea === nothing ? pars.mu_ea : Float64(primal_value(mu_ea))
    sig_v = sigma_ea === nothing ? pars.sigma_ea : Float64(primal_value(sigma_ea))
    tau_v = tau_ref === nothing ? pars.tau_ref : Float64(primal_value(tau_ref))
    tref_v = t_ref === nothing ? pars.t_ref : Float64(primal_value(t_ref))
    return from_reference(;
        pool_turnover = tau_v,
        Tref = tref_v,
        dist = GaussianEa(mu_v, sig_v),
        N = Int(n_nodes),
        R = Float64(primal_value(gas_constant)),
    )
end

@inline function _require_f64_dk_param(val, name::Symbol)
    val === nothing && return nothing
    if !(val isa Float64)
        throw(ArgumentError(
            "pnas_dk_model keyword `$name` must be Float64 (got $(typeof(val))); DisorderedKinetics.DKModel stores Float64-only fields and cannot propagate dual numbers or non-Float64 scalars — use pnas_disordered_soil_model(FT; ...) instead",
        ))
    end
    isfinite(val) || throw(ArgumentError("pnas_dk_model keyword `$name` must be finite"))
    return nothing
end

function pnas_dk_model(;
    preset::Symbol = :canonical,
    mu_ea::Union{Nothing,Real} = nothing,
    sigma_ea::Union{Nothing,Real} = nothing,
    tau_ref::Union{Nothing,Real} = nothing,
    t_ref::Union{Nothing,Real} = nothing,
    n_nodes::Integer = 28,
    gas_constant::Real = R_GAS,
)
    _require_f64_dk_param(mu_ea, :mu_ea)
    _require_f64_dk_param(sigma_ea, :sigma_ea)
    _require_f64_dk_param(tau_ref, :tau_ref)
    _require_f64_dk_param(t_ref, :t_ref)
    _require_f64_dk_param(gas_constant, :gas_constant)
    return _raw_pnas_dk_model(;
        preset = preset,
        mu_ea = mu_ea,
        sigma_ea = sigma_ea,
        tau_ref = tau_ref,
        t_ref = t_ref,
        n_nodes = n_nodes,
        gas_constant = gas_constant,
    )
end

function pnas_disordered_soil_model(
    ::Type{FT} = Float64;
    preset::Symbol = :canonical,
    mu_ea::Union{Nothing,Real} = nothing,
    sigma_ea::Union{Nothing,Real} = nothing,
    tau_ref::Union{Nothing,Real} = nothing,
    t_ref::Union{Nothing,Real} = nothing,
    n_nodes::Integer = 28,
    gas_constant::Real = _default_pnas_rgas(primal_float_type(FT)),
    freezing_gate::AbstractTemperatureScalar = pnas_freezing_gate(FT),
    moisture::AbstractMoistureScalar = NoMoistureScalar(),
    oxygen::AbstractOxygenScalar = NoOxygenScalar(),
    routing::AbstractTemperatureRouting = SoilTempRouting(),
    seconds_per_year::Real = FT(_srat(primal_float_type(FT), _SOIL_DEFAULTS.seconds_per_year)),
) where {FT<:Real}
    P0 = primal_float_type(FT)
    pars = _pnas_preset_params(P0, preset)
    mu_arg = mu_ea === nothing ? pars.mu_ea : mu_ea
    sig_arg = sigma_ea === nothing ? pars.sigma_ea : sigma_ea
    tau_arg = tau_ref === nothing ? pars.tau_ref : tau_ref
    tref_arg = t_ref === nothing ? pars.t_ref : t_ref
    require_same_precision(
        pnas_disordered_soil_model,
        zero(FT), mu_arg, sig_arg, tau_arg, tref_arg, gas_constant,
        freezing_gate, moisture, oxygen, routing, seconds_per_year,
    )
    is_finite_scalar(mu_arg) || throw(ArgumentError("mu_ea must be finite [kJ mol⁻¹]"))
    (is_finite_scalar(sig_arg) && primal_value(sig_arg) > 0) ||
        throw(ArgumentError("sigma_ea must be finite and positive [kJ mol⁻¹]"))
    (is_finite_scalar(tau_arg) && primal_value(tau_arg) > 0) ||
        throw(ArgumentError("tau_ref must be finite and positive [yr]"))
    (is_finite_scalar(tref_arg) && primal_value(tref_arg) > 0) ||
        throw(ArgumentError("t_ref must be finite and positive [K]"))
    (is_finite_scalar(gas_constant) && primal_value(gas_constant) > 0) ||
        throw(ArgumentError("gas_constant must be finite and positive [kJ mol⁻¹ K⁻¹]"))
    (is_finite_scalar(seconds_per_year) && primal_value(seconds_per_year) > 0) ||
        throw(ArgumentError("seconds_per_year must be finite and positive [s yr⁻¹]"))
    n_int = Int(n_nodes)
    n_int >= 1 || throw(ArgumentError("n_nodes must be >= 1"))

    FT_eff = promote_type(
        FT, typeof(mu_arg), typeof(sig_arg), typeof(tau_arg),
        typeof(tref_arg), typeof(gas_constant), typeof(seconds_per_year),
    )
    P = primal_float_type(FT_eff)
    dk = _raw_pnas_dk_model(;
        preset = preset, mu_ea = mu_arg, sigma_ea = sig_arg,
        tau_ref = tau_arg, t_ref = tref_arg, n_nodes = n_int, gas_constant = gas_constant,
    )
    xs, us = _gh_normalized(P, n_int)
    sqrt2 = sqrt(P(2))
    mu_t = FT_eff(mu_arg)
    sig_t = FT_eff(sig_arg)
    tau_t = FT_eff(tau_arg)
    tref_t = FT_eff(tref_arg)
    r_t = FT_eff(gas_constant)
    sec_t = FT_eff(seconds_per_year)

    e_vec = FT_eff[mu_t + sig_t * FT_eff(sqrt2 * xs[i]) for i in 1:n_int]
    u_vec = FT_eff[FT_eff(us[i]) for i in 1:n_int]
    log_a = -log(tau_t) + mu_t / (r_t * tref_t)

    return DisorderedSoilWrapper{
        typeof(dk),typeof(freezing_gate),typeof(moisture),typeof(oxygen),typeof(routing),
        FT_eff,Vector{FT_eff},FT_eff,
    }(
        dk, freezing_gate, moisture, oxygen, routing, sec_t,
        e_vec, u_vec, log_a, r_t,
    )
end

function VerticalSoilColumn(
    layered::AbstractLayeredModel;
    temperature_gate::Union{Nothing,AbstractTemperatureScalar} = nothing,
    moisture::AbstractMoistureScalar = NoMoistureScalar(),
    oxygen::AbstractOxygenScalar = NoOxygenScalar(),
    routing::AbstractTemperatureRouting = SoilTempRouting(),
    depth_efolding::Union{Nothing,Real} = nothing,
    bottom_boundary::Symbol = :closed,
    bottom_advection::Union{Nothing,Real} = nothing,
    seconds_per_year::Real = _SOIL_DEFAULTS.seconds_per_year_f64,
)
    require_same_precision(VerticalSoilColumn, moisture, oxygen, routing, seconds_per_year)
    temperature_gate !== nothing && require_same_precision(VerticalSoilColumn, temperature_gate, seconds_per_year)
    depth_efolding !== nothing && require_same_precision(VerticalSoilColumn, depth_efolding, seconds_per_year)
    bottom_advection !== nothing && require_same_precision(VerticalSoilColumn, bottom_advection, seconds_per_year)
    (is_finite_scalar(seconds_per_year) && primal_value(seconds_per_year) > 0) ||
        throw(ArgumentError("seconds_per_year must be finite and positive"))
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
        bottom_boundary = bottom_boundary,
        bottom_advection = bottom_advection,
    )
end

function pnas_vertical_soil_column(
    ::Type{FT} = Float64;
    preset::Symbol = :canonical,
    dz::AbstractVector{<:Real} = vcat(
        fill(FT(_srat(primal_float_type(FT), _SOIL_DEFAULTS.pnas.default_top_dz)), 10),
        fill(FT(_srat(primal_float_type(FT), _SOIL_DEFAULTS.pnas.default_bot_dz)), 4),
    ),
    mu_ea::Union{Nothing,Real} = nothing,
    sigma_ea::Union{Nothing,Real} = nothing,
    tau_ref::Union{Nothing,Real} = nothing,
    t_ref::Union{Nothing,Real} = nothing,
    n_nodes::Integer = 28,
    gas_constant::Real = _default_pnas_rgas(primal_float_type(FT)),
    d_cm2_yr::Union{Nothing,Real} = nothing,
    v_mm_yr::Union{Nothing,Real} = nothing,
    root_fraction::Union{Nothing,Real} = nothing,
    root_efolding::Union{Nothing,Real} = nothing,
    freezing_gate::AbstractTemperatureScalar = pnas_freezing_gate(FT),
    moisture::AbstractMoistureScalar = NoMoistureScalar(),
    oxygen::AbstractOxygenScalar = NoOxygenScalar(),
    routing::AbstractTemperatureRouting = SoilTempRouting(),
    depth_efolding::Union{Nothing,Real} = nothing,
    bottom_boundary::Symbol = :closed,
    bottom_advection::Union{Nothing,Real} = nothing,
    seconds_per_year::Real = FT(_srat(primal_float_type(FT), _SOIL_DEFAULTS.seconds_per_year)),
) where {FT<:Real}
    P0 = primal_float_type(FT)
    pars = _pnas_preset_params(P0, preset)
    mu_arg = mu_ea === nothing ? pars.mu_ea : mu_ea
    sig_arg = sigma_ea === nothing ? pars.sigma_ea : sigma_ea
    tau_arg = tau_ref === nothing ? pars.tau_ref : tau_ref
    tref_arg = t_ref === nothing ? pars.t_ref : t_ref
    d_arg = d_cm2_yr === nothing ? pars.d_cm2_yr : d_cm2_yr
    v_arg = v_mm_yr === nothing ? pars.v_mm_yr : v_mm_yr
    rf_arg = root_fraction === nothing ? pars.root_fraction : root_fraction
    ref_arg = root_efolding === nothing ? pars.root_efolding : root_efolding

    require_same_precision(
        pnas_vertical_soil_column,
        zero(FT), dz, mu_arg, sig_arg, tau_arg, tref_arg, gas_constant,
        d_arg, v_arg, rf_arg, ref_arg,
        freezing_gate, moisture, oxygen, routing, seconds_per_year,
    )
    depth_efolding !== nothing && require_same_precision(pnas_vertical_soil_column, depth_efolding, seconds_per_year)
    bottom_advection !== nothing && require_same_precision(pnas_vertical_soil_column, bottom_advection, seconds_per_year)
    (is_finite_scalar(d_arg) && is_finite_scalar(v_arg) && is_finite_scalar(rf_arg) && is_finite_scalar(ref_arg)) ||
        throw(ArgumentError("pnas_vertical_soil_column transport and root parameters must be finite"))
    FT_def = depth_efolding === nothing ? FT : typeof(depth_efolding)
    FT_ba = bottom_advection === nothing ? FT : typeof(bottom_advection)
    FT_eff = promote_type(
        FT, eltype(dz), typeof(mu_arg), typeof(sig_arg), typeof(tau_arg),
        typeof(tref_arg), typeof(gas_constant), typeof(d_arg), typeof(v_arg),
        typeof(rf_arg), typeof(ref_arg), typeof(seconds_per_year), FT_def, FT_ba,
    )
    P = primal_float_type(FT_eff)
    sec = FT_eff(seconds_per_year)
    base_m = pnas_disordered_soil_model(
        FT_eff;
        preset = preset,
        mu_ea = mu_arg,
        sigma_ea = sig_arg,
        tau_ref = tau_arg,
        t_ref = tref_arg,
        n_nodes = n_nodes,
        gas_constant = gas_constant,
        freezing_gate = freezing_gate,
        moisture = moisture,
        oxygen = oxygen,
        routing = routing,
        seconds_per_year = sec,
    )
    d_m2_s = (FT_eff(d_arg) * FT_eff(_srat(P, _SOIL_DEFAULTS.cm2_to_m2))) / sec
    v_m_s = (FT_eff(v_arg) * FT_eff(_srat(P, _SOIL_DEFAULTS.mm_to_m))) / sec
    w_in = surface_and_root_input_weights(
        dz;
        root_fraction = FT_eff(rf_arg),
        root_efolding = FT_eff(ref_arg),
    )
    return VerticalSoilColumn(;
        base = base_m,
        dz = dz,
        diffusivity = d_m2_s,
        advection = v_m_s,
        input_weights = _to_onebased_vector(w_in),
        depth_efolding = depth_efolding,
        bottom_boundary = bottom_boundary,
        bottom_advection = bottom_advection,
    )
end

struct SoilBGCTemperatureXi{M<:AbstractRateModifier,FT<:Real} <: TemperatureResponse
    modifier::M
    env_ref::SoilEnvironment{FT}
    xi_ref::FT
end

function xi(r::SoilBGCTemperatureXi{M,FT}, T) where {M,FT}
    t_conv = T isa AbstractFloat ? FT(T) : T
    env_t = _env_at_temperature(r.env_ref, _modifier_routing(r.modifier), t_conv)
    return environmental_modifier(r.modifier, env_t) / r.xi_ref
end

struct SoilBGCCompartmentalAdapter{W<:AbstractSoilBGCModel,FT<:Real} <: CompartmentalModel
    wrapper::W
    env_ref::SoilEnvironment{FT}
    seconds_per_year::Float64
    u::Vector{Float64}
    energies::Union{Nothing,Vector{Float64}}
    pool_labels::Vector{String}
end

function _adapter_operator_sec(m::DisorderedSoilWrapper, env_ref::SoilEnvironment, t_conv)
    env_t = _env_at_temperature(env_ref, m.routing, t_conv)
    return compartmental_operator(m, env_t)
end

function _adapter_operator_sec(c::CompartmentalCascade, env_ref::SoilEnvironment, t_conv)
    if c.modifier isa AbstractRateModifier
        env_t = _env_at_temperature(env_ref, _modifier_routing(c.modifier), t_conv)
        B = compartmental_operator(c, env_t)
        return is_diagonal_pool_model(c) ?
            Diagonal([B[i, i] for i in axes(B, 1)]) : _to_onebased_matrix(B)
    end
    ax = axes(c.base_rates, 1)
    n = length(c.base_rates)
    mods = c.modifier
    rates = Vector{Any}(undef, n)
    for (cj, j) in enumerate(ax)
        mj = mods[j]
        env_tj = _env_at_temperature(env_ref, _modifier_routing(mj), t_conv)
        rates[cj] = c.base_rates[j] * environmental_modifier(mj, env_tj)
    end
    T_el = promote_type(eltype(c.transfer), map(typeof, rates)...)
    if is_diagonal_pool_model(c)
        diag_v = Vector{T_el}(undef, n)
        for (cj, j) in enumerate(ax)
            @inbounds diag_v[cj] = T_el(c.transfer[j, j]) * T_el(rates[cj])
        end
        return Diagonal(diag_v)
    end
    B = Matrix{T_el}(undef, n, n)
    for (cj, j) in enumerate(ax)
        kj = T_el(rates[cj])
        for (ci, i) in enumerate(ax)
            @inbounds B[ci, cj] = T_el(c.transfer[i, j]) * kj
        end
    end
    return B
end

function compartmental_matrix(a::SoilBGCCompartmentalAdapter{W,FT}, T) where {W,FT}
    P_ref = primal_float_type(FT)
    cast_f64 = (T isa Float64) || (T isa Integer)
    t_conv = if cast_f64
        FT(T)
    elseif T isa AbstractFloat
        typeof(T) === P_ref ? FT(T) : T
    else
        T
    end
    B_sec = _adapter_operator_sec(a.wrapper, a.env_ref, t_conv)
    sec_scale = cast_f64 ? a.seconds_per_year : oftype(primal_value(T), a.seconds_per_year)
    if B_sec isa Diagonal
        if cast_f64
            return Diagonal(Float64.(primal_value.(B_sec.diag)) .* a.seconds_per_year)
        end
        return Diagonal(B_sec.diag .* sec_scale)
    end
    B_mat = _to_onebased_matrix(B_sec)
    if cast_f64
        return Float64.(primal_value.(B_mat)) .* a.seconds_per_year
    end
    return B_mat .* sec_scale
end

input_partition(a::SoilBGCCompartmentalAdapter) = a.u
ncompartments(a::SoilBGCCompartmentalAdapter) = length(a.u)
node_energies(a::SoilBGCCompartmentalAdapter) = a.energies
labels(a::SoilBGCCompartmentalAdapter) = a.pool_labels

function to_disordered_kinetics_model(
    m::DisorderedSoilWrapper,
    env_ref::SoilEnvironment;
    seconds_per_year::Real = m.seconds_per_year,
    name::AbstractString = "",
)
    _ = name
    require_same_precision(to_disordered_kinetics_model, m.seconds_per_year, env_ref, seconds_per_year)
    (is_finite_scalar(seconds_per_year) && primal_value(seconds_per_year) > 0) ||
        throw(ArgumentError("seconds_per_year must be finite and positive"))
    u_f64 = Float64[Float64(primal_value(x)) for x in m.input_weights]
    u_f64 ./= sum(u_f64)
    e_f64 = if m.node_ea !== nothing
        Float64[Float64(primal_value(e)) for e in m.node_ea]
    else
        ne = node_energies(m.dk_model)
        ne === nothing ? nothing : Float64.(collect(ne))
    end
    labs = String.(collect(labels(m.dk_model)))
    return SoilBGCCompartmentalAdapter{typeof(m),typeof(env_ref.t_soil)}(
        m, env_ref, Float64(primal_value(seconds_per_year)), u_f64, e_f64, labs,
    )
end

function to_disordered_kinetics_model(
    cascade::CompartmentalCascade,
    env_ref::SoilEnvironment;
    seconds_per_year::Real = oftype(primal_value(first(cascade.base_rates)), 31557600),
    name::AbstractString = "SoilBiogeochemistryCascade",
)
    require_same_precision(to_disordered_kinetics_model, cascade, env_ref, seconds_per_year)
    (is_finite_scalar(seconds_per_year) && primal_value(seconds_per_year) > 0) ||
        throw(ArgumentError("seconds_per_year must be finite and positive"))
    u_vec = Float64[Float64(primal_value(x)) for x in _to_onebased_vector(cascade.input_fractions)]
    u_vec ./= sum(u_vec)
    names = String.(cascade.pool_names)
    if cascade.modifier isa AbstractVector
        return SoilBGCCompartmentalAdapter{typeof(cascade),typeof(env_ref.t_soil)}(
            cascade, env_ref, Float64(primal_value(seconds_per_year)), u_vec, nothing, names,
        )
    end
    B_sec = _to_onebased_matrix(compartmental_operator(cascade, env_ref))
    B_yr = Float64.(primal_value.(B_sec .* seconds_per_year))
    n = size(B_yr, 1)
    rates_yr = Float64[-B_yr[j, j] for j in 1:n]
    all(>(zero(Float64)), rates_yr) ||
        throw(DomainError(rates_yr, "to_disordered_kinetics_model requires strictly positive pool decay rates at env_ref"))
    A_mat = Matrix{Float64}(undef, n, n)
    for j in 1:n, i in 1:n
        A_mat[i, j] = i == j ? -one(Float64) : B_yr[i, j] / rates_yr[j]
    end
    xi_r = environmental_modifier(cascade.modifier, env_ref)
    xi_resp = SoilBGCTemperatureXi(cascade.modifier, env_ref, xi_r)
    return CascadeModel(String(name), names, rates_yr, A_mat, u_vec; ξ = xi_resp)
end

@inline _model_routing(m::DisorderedSoilWrapper) = m.routing
@inline _model_routing(m::CompartmentalCascade) =
    m.modifier isa AbstractRateModifier ? _modifier_routing(m.modifier) : SoilTempRouting()

function _uniform_probe_temperatures(
    routing::AbstractTemperatureRouting,
    layer_envs::AbstractVector{<:SoilEnvironment},
)
    t1 = routed_temperature(routing, first(layer_envs))
    T = typeof(t1)
    P = primal_float_type(T)
    cands = T[t1]
    for idx in Iterators.drop(eachindex(layer_envs), 1)
        ti = T(routed_temperature(routing, layer_envs[idx]))
        if all(c -> primal_value(c) != primal_value(ti), cands)
            push!(cands, ti)
        end
    end
    for r_probe in _SOIL_DEFAULTS.probe_temps_k
        tf = T(_srat(P, r_probe))
        if all(c -> primal_value(c) != primal_value(tf), cands)
            push!(cands, tf)
        end
    end
    return cands
end

function _check_layer_uniform_nonthermal!(
    base::AbstractSoilBGCModel,
    layer_envs_ref::AbstractVector{<:SoilEnvironment},
)
    length(layer_envs_ref) <= 1 && return nothing
    e1 = first(layer_envs_ref)
    P_env = primal_float_type(typeof(e1.t_soil))
    rel_tol = P_env === Float32 ? P_env(_SOIL_DEFAULTS.uniform_rel_tol_f32) : P_env(_SOIL_DEFAULTS.uniform_rel_tol_f64)
    floor_tol = P_env === Float32 ? P_env(_SOIL_DEFAULTS.uniform_floor_f32) : P_env(_SOIL_DEFAULTS.uniform_floor_f64)
    err_msg = "DisorderedKinetics.AbstractLayeredModel requires layer-uniform non-temperature modifiers across layer_envs_ref; use column_profile_diagnostics for depth-varying moisture/oxygen columns"
    if base isa CompartmentalCascade && base.modifier isa AbstractVector
        ax = axes(base.base_rates, 1)
        mods = base.modifier
        for j in ax
            mj = mods[j]
            rj = _modifier_routing(mj)
            for t_probe in _uniform_probe_temperatures(rj, layer_envs_ref)
                e1_iso = _env_at_temperature(e1, rj, t_probe)
                k1 = primal_value(base.base_rates[j] * environmental_modifier(mj, e1_iso))
                max_k = abs(k1)
                for idx in Iterators.drop(eachindex(layer_envs_ref), 1)
                    el_iso = _env_at_temperature(layer_envs_ref[idx], rj, t_probe)
                    kl = primal_value(base.base_rates[j] * environmental_modifier(mj, el_iso))
                    scale_ref = max(abs(k1), abs(kl), oftype(max_k, floor_tol))
                    if abs(kl - k1) > oftype(max_k, rel_tol) * scale_ref
                        throw(ArgumentError(err_msg))
                    end
                    max_k = max(max_k, abs(kl))
                end
                max_k > zero(max_k) && break
            end
        end
        return nothing
    end
    rout = _model_routing(base)
    for t_probe in _uniform_probe_temperatures(rout, layer_envs_ref)
        e1_iso = _env_at_temperature(e1, rout, t_probe)
        B1 = _to_onebased_matrix(compartmental_operator(base, e1_iso))
        p1 = primal_value.(B1)
        m1 = maximum(abs, p1)
        max_b = m1
        for idx in Iterators.drop(eachindex(layer_envs_ref), 1)
            el_iso = _env_at_temperature(layer_envs_ref[idx], rout, t_probe)
            Bl = _to_onebased_matrix(compartmental_operator(base, el_iso))
            pl = primal_value.(Bl)
            ml = maximum(abs, pl)
            scale_ref = max(m1, ml, oftype(m1, floor_tol))
            diff = maximum(abs, pl .- p1)
            if diff > oftype(m1, rel_tol) * scale_ref
                throw(ArgumentError(err_msg))
            end
            max_b = max(max_b, ml)
        end
        max_b > zero(max_b) && break
    end
    return nothing
end

function to_disordered_kinetics_column(
    col::VerticalSoilColumn,
    layer_envs_ref::AbstractVector{<:SoilEnvironment};
    seconds_per_year::Real = oftype(primal_value(first(col.dz)), 31557600),
)
    require_same_precision(to_disordered_kinetics_column, col.dz, layer_envs_ref, seconds_per_year)
    (is_finite_scalar(seconds_per_year) && primal_value(seconds_per_year) > 0) ||
        throw(ArgumentError("seconds_per_year must be finite and positive"))
    col.bottom_boundary === :closed ||
        throw(ArgumentError("DisorderedKinetics.AbstractLayeredModel only supports bottom_boundary = :closed; use column_profile_diagnostics for :free_drainage columns"))
    isinf(primal_value(col.depth_efolding)) ||
        throw(ArgumentError("DisorderedKinetics.AbstractLayeredModel has no empirical depth_efolding; require depth_efolding == Inf"))
    length(layer_envs_ref) == length(col.dz) ||
        throw(DimensionMismatch("layer_envs_ref must match column layer count $(length(col.dz))"))

    if !(col.base isa Union{DisorderedSoilWrapper,CompartmentalCascade})
        throw(ArgumentError("unsupported column base model $(typeof(col.base))"))
    end
    _check_layer_uniform_nonthermal!(col.base, layer_envs_ref)
    base_dk = to_disordered_kinetics_model(col.base, first(layer_envs_ref); seconds_per_year)

    sec_f64 = Float64(primal_value(seconds_per_year))
    dz_f64 = Float64[Float64(primal_value(x)) for x in col.dz]
    w_f64 = Float64[Float64(primal_value(x)) for x in col.input_weights]
    d_f64 = isempty(col.diffusivity) ? zero(Float64) : Float64[Float64(primal_value(x)) * sec_f64 for x in col.diffusivity]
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
