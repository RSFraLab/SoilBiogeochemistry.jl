"""
    SoilNitrogenParameters(; cn_som_target, cn_litter_default, immob_km_kg_m2,
        plant_uptake_vmax_s, plant_uptake_km_kg_m2, leach_rate_s, denit_rate_s,
        bnf_n_dep_flux_s, root_uptake_efolding_m, humification_tau_s)

Parameterize stoichiometric soil organic nitrogen mineralization, microbial mineral-N
immobilization, Michaelis–Menten root N uptake, liquid-phase leaching, and gaseous
denitrification across 0D cascades and 1D vertical soil columns.

# Fields
- `cn_som_target::FT`: humified microbial SOM C:N mass ratio [kgC kgN⁻¹] (`> 0`).
- `cn_litter_default::FT`: fallback litter C:N mass ratio [kgC kgN⁻¹] (`> 0`) used when
  explicit `litter_n_flux` is not supplied to [`step_soil_cn`](@ref).
- `immob_km_kg_m2::FT`: half-saturation mineral-N stock for microbial immobilization
  [kgN m⁻²] (`> 0`).
- `plant_uptake_vmax_s::FT`: maximum specific fine-root mineral-N uptake rate
  [kgN kgC_root⁻¹ s⁻¹] (`≥ 0`).
- `plant_uptake_km_kg_m2::FT`: half-saturation mineral-N stock for root uptake
  [kgN m⁻²] (`> 0`).
- `leach_rate_s::FT`: reference liquid-phase mineral-N leaching rate [s⁻¹] (`≥ 0`).
- `denit_rate_s::FT`: reference gaseous denitrification rate [s⁻¹] (`≥ 0`).
- `bnf_n_dep_flux_s::FT`: external mineral-N input flux (atmospheric deposition plus
  biological nitrogen fixation) [kgN m⁻² s⁻¹] (`≥ 0`).
- `root_uptake_efolding_m::FT`: exponential fine-root N-uptake depth scale [m] (`> 0`).
- `humification_tau_s::FT`: SOM C:N homeostatic relaxation timescale [s] (`> 0`).
"""
struct SoilNitrogenParameters{FT<:Real} <: AbstractSoilScalar
    cn_som_target::FT
    cn_litter_default::FT
    immob_km_kg_m2::FT
    plant_uptake_vmax_s::FT
    plant_uptake_km_kg_m2::FT
    leach_rate_s::FT
    denit_rate_s::FT
    bnf_n_dep_flux_s::FT
    root_uptake_efolding_m::FT
    humification_tau_s::FT
    function SoilNitrogenParameters{FT}(fields::Vararg{Any,10}) where {FT<:Real}
        p = new{FT}(continuous_fields(FT, SoilNitrogenParameters{FT}, fields)...)
        primal_value(p.cn_som_target) > 0 &&
            primal_value(p.cn_litter_default) > 0 &&
            primal_value(p.immob_km_kg_m2) > 0 &&
            primal_value(p.plant_uptake_vmax_s) >= 0 &&
            primal_value(p.plant_uptake_km_kg_m2) > 0 &&
            primal_value(p.leach_rate_s) >= 0 &&
            primal_value(p.denit_rate_s) >= 0 &&
            primal_value(p.bnf_n_dep_flux_s) >= 0 &&
            primal_value(p.root_uptake_efolding_m) > 0 &&
            primal_value(p.humification_tau_s) > 0 ||
            throw(ArgumentError("SoilNitrogenParameters inputs out of physical domain"))
        return p
    end
end

SoilNitrogenParameters(fields::Vararg{Real,10}) =
    SoilNitrogenParameters{scalar_type(SoilNitrogenParameters, fields...)}(fields...)

function SoilNitrogenParameters(;
    cn_som_target::Real,
    cn_litter_default::Real = oftype(cn_som_target, _srat(typeof(cn_som_target), _SOIL_DEFAULTS.nitrogen.cn_litter_default)),
    immob_km_kg_m2::Real = oftype(cn_som_target, _srat(typeof(cn_som_target), _SOIL_DEFAULTS.nitrogen.immob_km_kg_m2)),
    plant_uptake_vmax_s::Real,
    plant_uptake_km_kg_m2::Real = oftype(cn_som_target, _srat(typeof(cn_som_target), _SOIL_DEFAULTS.nitrogen.plant_uptake_km_kg_m2)),
    leach_rate_s::Real = zero(cn_som_target),
    denit_rate_s::Real = zero(cn_som_target),
    bnf_n_dep_flux_s::Real = zero(cn_som_target),
    root_uptake_efolding_m::Real = oftype(cn_som_target, _srat(typeof(cn_som_target), _SOIL_DEFAULTS.nitrogen.root_uptake_efolding_m)),
    humification_tau_s::Real = oftype(cn_som_target, _srat(typeof(cn_som_target), _SOIL_DEFAULTS.nitrogen.humification_tau_s)),
)
    return SoilNitrogenParameters(
        cn_som_target, cn_litter_default, immob_km_kg_m2,
        plant_uptake_vmax_s, plant_uptake_km_kg_m2, leach_rate_s, denit_rate_s,
        bnf_n_dep_flux_s, root_uptake_efolding_m, humification_tau_s,
    )
end

"""
    SoilNitrogenState(n_org, n_min)
    SoilNitrogenState(; n_org, n_min)

Hold areal soil organic nitrogen `n_org` [kgN m⁻²] and mineral nitrogen `n_min` [kgN m⁻²]
across 1 layer (0D models) or `nlayers(col)` vertical layers (`VerticalSoilColumn`).
Both vectors must share identical axes and contain finite nonnegative entries.
"""
struct SoilNitrogenState{FT<:Real,V<:AbstractVector{FT}}
    n_org::V
    n_min::V
    function SoilNitrogenState{FT,V}(n_org::V, n_min::V) where {FT<:Real,V<:AbstractVector{FT}}
        is_continuous_scalar(FT) || throw(MethodError(SoilNitrogenState{FT,V}, (n_org, n_min)))
        isempty(n_org) && throw(ArgumentError("SoilNitrogenState vectors must be non-empty"))
        axes(n_org) == axes(n_min) ||
            throw(DimensionMismatch("n_org and n_min must share identical axes"))
        all(x -> is_finite_scalar(x) && primal_value(x) >= 0, n_org) &&
            all(x -> is_finite_scalar(x) && primal_value(x) >= 0, n_min) ||
            throw(ArgumentError("SoilNitrogenState requires finite nonnegative nitrogen stocks [kgN m⁻²]"))
        return new{FT,V}(n_org, n_min)
    end
end

function SoilNitrogenState(n_org::AbstractVector{<:Real}, n_min::AbstractVector{<:Real})
    require_same_precision(SoilNitrogenState, n_org, n_min)
    FT = promote_type(eltype(n_org), eltype(n_min))
    is_continuous_scalar(FT) || throw(MethodError(SoilNitrogenState, (n_org, n_min)))
    axes(n_org) == axes(n_min) ||
        throw(DimensionMismatch("n_org and n_min must share identical axes"))
    o_ft = eltype(n_org) === FT ? copy(n_org) : FT.(n_org)
    m_ft = eltype(n_min) === FT ? copy(n_min) : FT.(n_min)
    if typeof(o_ft) !== typeof(m_ft)
        m_conv = similar(o_ft)
        for i in eachindex(o_ft, m_ft)
            @inbounds m_conv[i] = m_ft[i]
        end
        return SoilNitrogenState{FT,typeof(o_ft)}(o_ft, m_conv)
    end
    return SoilNitrogenState{FT,typeof(o_ft)}(o_ft, m_ft)
end

SoilNitrogenState(; n_org::AbstractVector{<:Real}, n_min::AbstractVector{<:Real}) =
    SoilNitrogenState(n_org, n_min)

"""
    total_organic_nitrogen(state::SoilNitrogenState)

Return column-integrated soil organic nitrogen `sum(state.n_org)` [kgN m⁻²].
"""
@inline total_organic_nitrogen(s::SoilNitrogenState) = sum(s.n_org)

"""
    total_mineral_nitrogen(state::SoilNitrogenState)

Return column-integrated plant-available mineral nitrogen `sum(state.n_min)` [kgN m⁻²].
"""
@inline total_mineral_nitrogen(s::SoilNitrogenState) = sum(s.n_min)

"""
    total_soil_nitrogen(state::SoilNitrogenState)

Return total conserved soil nitrogen `sum(state.n_org) + sum(state.n_min)` [kgN m⁻²].
"""
@inline total_soil_nitrogen(s::SoilNitrogenState) = sum(s.n_org) + sum(s.n_min)

"""
    SoilNitrogenFluxes{FT}

Store column-integrated soil nitrogen transformation, uptake, and loss fluxes [kgN m⁻² s⁻¹]
returned by [`step_soil_cn`](@ref).

`net_mineralization_s` equals `gross_mineralization_s - immobilization_s`, and exact mass
conservation holds unconditionally:
`total_soil_nitrogen(n_next) - total_soil_nitrogen(n_curr) == (litter_n_flux_s + external_n_input_s - plant_uptake_s - mineral_leaching_s - organic_leaching_s - denitrification_s) * dt`.
"""
struct SoilNitrogenFluxes{FT<:Real} <: AbstractSoilScalar
    litter_n_flux_s::FT
    external_n_input_s::FT
    gross_mineralization_s::FT
    immobilization_s::FT
    net_mineralization_s::FT
    plant_uptake_s::FT
    mineral_leaching_s::FT
    organic_leaching_s::FT
    denitrification_s::FT
    deep_net_mineralization_s::FT
    function SoilNitrogenFluxes{FT}(fields::Vararg{Any,10}) where {FT<:Real}
        return new{FT}(continuous_fields(FT, SoilNitrogenFluxes{FT}, fields)...)
    end
end

SoilNitrogenFluxes(fields::Vararg{Real,10}) =
    SoilNitrogenFluxes{scalar_type(SoilNitrogenFluxes, fields...)}(fields...)

"""
    root_uptake_weights(dz::AbstractVector{<:Real}, root_efolding::Real)

Compute normalized per-layer fine-root mineral-N uptake weights integrating
`exp(-z / root_efolding)` across each layer thickness in `dz` [m]. Preserves custom axes
on `dz`.
"""
function root_uptake_weights(dz::AbstractVector{<:Real}, root_efolding::Real)
    require_same_precision(root_uptake_weights, dz, root_efolding)
    isempty(dz) && throw(ArgumentError("dz must be non-empty"))
    all(x -> is_finite_scalar(x) && primal_value(x) > 0, dz) ||
        throw(ArgumentError("all layer thicknesses dz must be finite and positive [m]"))
    is_finite_scalar(root_efolding) && primal_value(root_efolding) > 0 ||
        throw(ArgumentError("root_efolding must be finite and positive [m]"))

    T = promote_type(eltype(dz), typeof(root_efolding))
    is_continuous_scalar(T) || throw(MethodError(root_uptake_weights, (dz, root_efolding)))
    ef = T(root_efolding)
    out = similar(dz, T)
    z_top = zero(T)
    w_tot = zero(T)
    for i in eachindex(dz)
        z_bot = z_top + T(dz[i])
        wi = exp(-z_top / ef) - exp(-z_bot / ef)
        out[i] = wi
        w_tot += wi
        z_top = z_bot
    end
    for i in eachindex(out)
        out[i] = out[i] / w_tot
    end
    return out
end

"""
    init_soil_nitrogen_state(soil_model::AbstractSoilBGCModel, c_state,
        params::SoilNitrogenParameters; initial_n_min_total=...) -> SoilNitrogenState

Initialize a stoichiometrically balanced [`SoilNitrogenState`](@ref) from areal soil carbon
`c_state` [kgC m⁻²] (`n_org = c_layer / params.cn_som_target`), distributing
`initial_n_min_total` [kgN m⁻²] across vertical layers according to fine-root uptake weights.
"""
function init_soil_nitrogen_state(
    soil_model::AbstractSoilBGCModel,
    c_state::Union{Real,AbstractVector{<:Real}},
    params::SoilNitrogenParameters;
    initial_n_min_total::Real = params.plant_uptake_km_kg_m2,
)
    require_same_precision(init_soil_nitrogen_state, zero(model_scalar_type(soil_model)), c_state, params, initial_n_min_total)
    is_finite_scalar(initial_n_min_total) && primal_value(initial_n_min_total) >= 0 ||
        throw(ArgumentError("initial_n_min_total must be finite and nonnegative [kgN m⁻²]"))
    c_tot = c_state isa Real ? c_state : sum(c_state)
    is_finite_scalar(c_tot) && primal_value(c_tot) >= 0 ||
        throw(ArgumentError("c_state total must be finite and nonnegative [kgC m⁻²]"))
    T = promote_type(typeof(c_tot), typeof(params.cn_som_target), typeof(initial_n_min_total))
    return SoilNitrogenState(T[T(c_tot) / T(params.cn_som_target)], T[T(initial_n_min_total)])
end

function init_soil_nitrogen_state(
    col::VerticalSoilColumn,
    c_mat::AbstractMatrix{<:Real},
    params::SoilNitrogenParameters;
    initial_n_min_total::Real = params.plant_uptake_km_kg_m2,
)
    require_same_precision(init_soil_nitrogen_state, zero(model_scalar_type(col)), c_mat, params, initial_n_min_total)
    nb = npools(col.base)
    nl = nlayers(col)
    size(c_mat) == (nb, nl) ||
        throw(DimensionMismatch("c_mat must have size ($nb, $nl)"))
    is_finite_scalar(initial_n_min_total) && primal_value(initial_n_min_total) >= 0 ||
        throw(ArgumentError("initial_n_min_total must be finite and nonnegative [kgN m⁻²]"))
    w_r = root_uptake_weights(col.dz, params.root_uptake_efolding_m)
    T = promote_type(eltype(c_mat), eltype(w_r), typeof(params.cn_som_target), typeof(initial_n_min_total))
    n_org = Vector{T}(undef, nl)
    n_min = Vector{T}(undef, nl)
    r_ax = collect(axes(c_mat, 1))
    c_ax = collect(axes(c_mat, 2))
    @inbounds for l in 1:nl
        cl = zero(T)
        for p in 1:nb
            cp = T(c_mat[r_ax[p], c_ax[l]])
            is_finite_scalar(cp) && primal_value(cp) >= 0 ||
                throw(ArgumentError("c_mat entries must be finite and nonnegative"))
            cl += cp
        end
        n_org[l] = cl / T(params.cn_som_target)
        n_min[l] = T(initial_n_min_total) * T(w_r[l])
    end
    return SoilNitrogenState(n_org, n_min)
end

@inline function _citardauq_pos_part(x::T, scale::T) where {T<:Real}
    P = primal_float_type(T)
    half = inv(T(P(2)))
    r = hypot(x, scale)
    if primal_value(x) >= zero(P)
        return half * (x + r)
    end
    return half * ((scale * scale) / (r - x))
end

@inline function _layer_n_env_scalars(env::SoilEnvironment, ::Type{T}) where {T<:Real}
    P = primal_float_type(T)
    nd = _SOIL_DEFAULTS.nitrogen
    t_s = T(env.t_soil)
    t_frz = T(_srat(P, _SOIL_DEFAULTS.freezing_point))
    t_ref = T(_srat(P, nd.t_ref_k))
    # Smooth unfrozen thermal scalar for root N uptake (Q10 = 1.8 above freezing, smooth ramp across [-3, +2] C)
    s_frz = T(_srat(P, nd.freeze_ramp_width_k))
    half = T(_srat(P, _SOIL_DEFAULTS.expm_norm_half))
    u_temp = half * (one(T) + tanh((t_s - t_frz) / s_frz))
    f_q10 = exp(log(T(_srat(P, nd.uptake_q10))) * ((t_s - t_ref) / T(_srat(P, _SOIL_DEFAULTS.q10_decade_k))))
    f_temp_up = u_temp * f_q10

    th_sat = primal_max(T(env.theta_sat), T(_srat(P, nd.min_theta_sat)))
    wfps_liq = primal_clamp(T(env.theta_liq) / th_sat, zero(T), one(T))
    # Liquid water accessibility for dissolved ion diffusion to roots & drainage
    f_liq_up = (wfps_liq * wfps_liq) / (T(_srat(P, nd.liq_uptake_half_sq)) + wfps_liq * wfps_liq)
    f_liq_leach = wfps_liq * wfps_liq * u_temp
    # Denitrification rises sharply in warm waterlogged anoxic pores (WFPS_liq -> 1)
    f_denit = (wfps_liq * wfps_liq * wfps_liq * wfps_liq) * f_q10
    return f_temp_up * f_liq_up, f_liq_leach, f_denit
end

@inline function _step_single_layer_nitrogen(
    c_curr_l::T,
    rh_l::T,
    n_org_curr_l::T,
    n_min_curr_l::T,
    lit_c_l::T,
    lit_n_l::T,
    ext_n_l::T,
    v_up_pot_l::T,
    env_l::SoilEnvironment,
    params::SoilNitrogenParameters,
    runoff_scale::T,
    dt_t::T,
    km_scale::T = one(T),
) where {T<:Real}
    P = primal_float_type(T)
    nd = _SOIL_DEFAULTS.nitrogen
    c_av = c_curr_l + lit_c_l * dt_t
    n_org_av = n_org_curr_l + lit_n_l * dt_t
    rh_mass = primal_clamp(rh_l * dt_t, zero(T), c_av)

    # Regularized decomposed fraction f_resp in [0, 1] free of 0/0 at c_av == 0
    c_reg = T(P === Float32 ? nd.c_reg_f32 : (P === Float64 ? nd.c_reg_f64 : eps(P)^2))
    f_resp = primal_value(c_av) > zero(P) ?
        primal_clamp(rh_mass / (c_av + c_reg), zero(T), one(T)) : zero(T)

    gross_min_base_mass = f_resp * n_org_av
    c_rem = primal_max(c_av - rh_mass, zero(T))
    n_org_rem = primal_max(n_org_av - gross_min_base_mass, zero(T))

    cn_som = T(params.cn_som_target)
    tau_h = T(params.humification_tau_s)
    # Continuous-time stoichiometric flux balance (step-size invariant as dt -> 0):
    # instantaneous litter stoichiometry + smooth pre-step SOM C:N homeostatic relaxation
    # (evaluated at start-of-step stocks so current-step litter is never counted twice).
    df_stoich = (lit_c_l / cn_som) - lit_n_l
    df_relax = ((c_curr_l / cn_som) - n_org_curr_l) / tau_h
    df_net = df_stoich + df_relax

    km_imm_l = T(params.immob_km_kg_m2) * km_scale
    km_up_l = T(params.plant_uptake_km_kg_m2) * km_scale
    s_rate = km_imm_l / tau_h * T(_srat(P, nd.citardauq_rate_mult))
    d_immob_pot = _citardauq_pos_part(df_net, s_rate)
    d_extra_min_pot = d_immob_pot - df_net # exact Citardauq identity psi_+(-x) == psi_+(x) - x >= 0

    # Bound homeostatic excess mineralization smoothly by remaining organic N stock
    extra_min_mass = if primal_value(n_org_rem) > zero(P)
        k_ex = d_extra_min_pot / (n_org_rem + km_imm_l * T(_srat(P, nd.extra_min_km_mult)))
        n_org_rem * decay_fraction(k_ex, dt_t)
    else
        zero(T)
    end
    n_org_after_min = primal_max(n_org_rem - extra_min_mass, zero(T))
    gross_min_s = (gross_min_base_mass + extra_min_mass) / dt_t

    _, f_leach_env, f_denit_env = _layer_n_env_scalars(env_l, T)
    # Co-located microbial internal N retention satisfies humification demand from gross_min_s
    # first via a C^inf hyperbolic minimum in [0, min(gross_min_s, d_immob_pot)], drawing on
    # bulk mineral N only for net immobilization excess.
    ab_sum = gross_min_s + d_immob_pot
    disc_int = hypot(gross_min_s - d_immob_pot, T(_srat(P, nd.internal_ret_smooth)) * ab_sum + s_rate)
    f_imm_int_s = (T(P(2)) * gross_min_s * d_immob_pot) / (ab_sum + disc_int)
    s_min_from_org = gross_min_s - f_imm_int_s
    d_immob_ext = d_immob_pot - f_imm_int_s

    k_imm = d_immob_ext / (km_imm_l + n_min_curr_l)
    k_up = v_up_pot_l / (km_up_l + n_min_curr_l)
    k_leach = T(params.leach_rate_s) * primal_max(runoff_scale, zero(T)) * f_leach_env
    k_denit = T(params.denit_rate_s) * f_denit_env
    k_tot = (k_imm + k_up) + (k_leach + k_denit)

    s_min = ext_n_l + s_min_from_org
    phi1, om_phi1 = _phi1_and_complement(k_tot, dt_t)
    f_dec = decay_fraction(k_tot, dt_t)
    # Exact linear-in-N_min exponential integrator over dt_t:
    # n_min_next = exp(-k_tot*dt)*n_min + dt*phi_1(-k_tot*dt)*s_min >= 0
    # sink_mass  = f_dec*n_min + dt*(1 - phi_1)*s_min >= 0 (cancellation-free!)
    n_min_next = (one(T) - f_dec) * n_min_curr_l + (dt_t * phi1) * s_min
    sink_tot_s = (f_dec * n_min_curr_l) / dt_t + om_phi1 * s_min

    if is_exact_zero_scalar(k_tot) || primal_value(k_tot) <= zero(P)
        z = zero(T)
        n_org_only = n_org_after_min + f_imm_int_s * dt_t
        return n_org_only, n_min_next, gross_min_s, f_imm_int_s, z, z, z
    end

    # Partition sink_tot_s across the 4 pathways assigning residual to the dominant rate
    p_imm = primal_value(k_imm)
    p_up = primal_value(k_up)
    p_lch = primal_value(k_leach)
    p_den = primal_value(k_denit)
    p_max = max(max(p_imm, p_up), max(p_lch, p_den))
    inv_kt = inv(k_tot)
    if p_imm == p_max
        f_up_s = sink_tot_s * (k_up * inv_kt)
        f_leach_s = sink_tot_s * (k_leach * inv_kt)
        f_denit_s = sink_tot_s * (k_denit * inv_kt)
        f_imm_ext_s = sink_tot_s - ((f_up_s + f_leach_s) + f_denit_s)
    elseif p_up == p_max
        f_imm_ext_s = sink_tot_s * (k_imm * inv_kt)
        f_leach_s = sink_tot_s * (k_leach * inv_kt)
        f_denit_s = sink_tot_s * (k_denit * inv_kt)
        f_up_s = sink_tot_s - ((f_imm_ext_s + f_leach_s) + f_denit_s)
    elseif p_lch == p_max
        f_imm_ext_s = sink_tot_s * (k_imm * inv_kt)
        f_up_s = sink_tot_s * (k_up * inv_kt)
        f_denit_s = sink_tot_s * (k_denit * inv_kt)
        f_leach_s = sink_tot_s - ((f_imm_ext_s + f_up_s) + f_denit_s)
    else
        f_imm_ext_s = sink_tot_s * (k_imm * inv_kt)
        f_up_s = sink_tot_s * (k_up * inv_kt)
        f_leach_s = sink_tot_s * (k_leach * inv_kt)
        f_denit_s = sink_tot_s - ((f_imm_ext_s + f_up_s) + f_leach_s)
    end

    f_imm_tot_s = f_imm_int_s + f_imm_ext_s
    n_org_next = n_org_after_min + f_imm_tot_s * dt_t
    return n_org_next, n_min_next, gross_min_s, f_imm_tot_s, f_up_s, f_leach_s, f_denit_s
end

"""
    step_soil_cn(soil_model::AbstractSoilBGCModel, c_curr, n_curr::SoilNitrogenState,
        env_or_layers, params::SoilNitrogenParameters, litter_c_flux::Real, dt::Real;
        <keyword arguments>) -> (c_next, n_next, rh_mean, c_leach_mean, n_fluxes)

Advance coupled soil organic carbon `c_curr` [kgC m⁻²] and nitrogen `n_curr` [kgN m⁻²]
over `dt > 0` [s] under carbon input `litter_c_flux` [kgC m⁻² s⁻¹], returning updated
states `(c_next, n_next)`, mean heterotrophic respiration `rh_mean` [kgC m⁻² s⁻¹], bottom
dissolved organic carbon leaching `c_leach_mean` [kgC m⁻² s⁻¹], and
`n_fluxes::SoilNitrogenFluxes`.

# Keywords
- `c_root_kgc_m2::Real=0`: live fine-root carbon biomass driving Michaelis–Menten N uptake [kgC m⁻²].
- `plant_n_demand_s::Union{Nothing,Real}=nothing`: optional whole-plant N demand ceiling [kgN m⁻² s⁻¹].
- `litter_n_flux_s::Union{Nothing,Real}=nothing`: explicit incoming litter N flux [kgN m⁻² s⁻¹]
  (defaults to `litter_c_flux / params.cn_litter_default`).
- `external_n_input_s::Union{Nothing,Real}=nothing`: override for `params.bnf_n_dep_flux_s` [kgN m⁻² s⁻¹].
- `runoff_scale::Real=1`: dimensionless hydrological drainage multiplier scaling mineral-N leaching.
- `advection_scale::Real=1`: dimensionless vertical transport velocity multiplier for `VerticalSoilColumn`.
- `active_depth_m::Real=1`: active soil thickness [m] when `soil_model isa DAMMSoilModel`.
- `representative_z_m::Real=0`: representative O₂ depth [m] when `soil_model isa DAMMSoilModel`.
- `deep_threshold_m::Real=0.5`: depth threshold [m] above which `deep_net_mineralization_s`
  accumulates net subsoil N mineralization in `VerticalSoilColumn`.
"""
function step_soil_cn(
    soil_model::AbstractSoilBGCModel,
    c_curr::Union{Real,AbstractVector{<:Real}},
    n_curr::SoilNitrogenState,
    env::SoilEnvironment,
    params::SoilNitrogenParameters,
    litter_c_flux::Real,
    dt::Real;
    c_root_kgc_m2::Real = zero(dt),
    plant_n_demand_s::Union{Nothing,Real} = nothing,
    litter_n_flux_s::Union{Nothing,Real} = nothing,
    external_n_input_s::Union{Nothing,Real} = nothing,
    runoff_scale::Real = one(dt),
    active_depth_m::Real = one(dt),
    representative_z_m::Real = zero(dt),
)
    require_same_precision(
        step_soil_cn, zero(model_scalar_type(soil_model)), c_curr, n_curr.n_org, n_curr.n_min,
        env, params, litter_c_flux, dt, c_root_kgc_m2, runoff_scale, active_depth_m, representative_z_m,
    )
    plant_n_demand_s !== nothing && require_same_precision(step_soil_cn, dt, plant_n_demand_s)
    litter_n_flux_s !== nothing && require_same_precision(step_soil_cn, dt, litter_n_flux_s)
    external_n_input_s !== nothing && require_same_precision(step_soil_cn, dt, external_n_input_s)

    is_finite_scalar(dt) && primal_value(dt) > 0 || throw(ArgumentError("dt must be finite and positive"))
    is_finite_scalar(litter_c_flux) && primal_value(litter_c_flux) >= 0 ||
        throw(ArgumentError("litter_c_flux must be finite and nonnegative"))
    is_finite_scalar(c_root_kgc_m2) && primal_value(c_root_kgc_m2) >= 0 ||
        throw(ArgumentError("c_root_kgc_m2 must be finite and nonnegative"))
    length(n_curr.n_org) == 1 ||
        throw(DimensionMismatch("0D step_soil_cn expects 1-layer SoilNitrogenState, got length $(length(n_curr.n_org))"))

    c_next, rh_mean, c_tot_curr = if soil_model isa DAMMSoilModel
        primal_value(active_depth_m) > 0 && primal_value(representative_z_m) >= 0 ||
            throw(ArgumentError("active_depth_m > 0 and representative_z_m >= 0 required"))
        is_vec = c_curr isa AbstractVector
        if is_vec
            length(c_curr) == 1 || throw(DimensionMismatch("DAMMSoilModel expects scalar or 1-element vector"))
            c_ar = first(c_curr)
        else
            c_ar = c_curr
        end
        cv_next, rh_v = step_soil_carbon(
            soil_model, c_ar / active_depth_m, env, litter_c_flux / active_depth_m, dt;
            depth = representative_z_m,
        )
        ca_next = cv_next * active_depth_m
        c_out = if is_vec
            v_out = similar(c_curr, typeof(ca_next))
            v_out[firstindex(v_out)] = ca_next
            v_out
        else
            ca_next
        end
        c_out, rh_v * active_depth_m, c_ar
    else
        cn, rhm = step_soil_carbon(soil_model, c_curr, env, litter_c_flux, dt)
        cn, rhm, sum(c_curr)
    end

    lit_n = litter_n_flux_s === nothing ? (litter_c_flux / params.cn_litter_default) : litter_n_flux_s
    ext_n = external_n_input_s === nothing ? params.bnf_n_dep_flux_s : external_n_input_s
    is_finite_scalar(lit_n) && primal_value(lit_n) >= 0 ||
        throw(ArgumentError("litter_n_flux_s must be finite and nonnegative"))
    is_finite_scalar(ext_n) && primal_value(ext_n) >= 0 ||
        throw(ArgumentError("external_n_input_s must be finite and nonnegative"))

    T = promote_type(
        typeof(c_tot_curr), typeof(rh_mean), eltype(n_curr.n_org), typeof(params.cn_som_target),
        typeof(litter_c_flux), typeof(lit_n), typeof(ext_n), typeof(dt), typeof(c_root_kgc_m2),
        typeof(runoff_scale), plant_n_demand_s === nothing ? typeof(dt) : typeof(plant_n_demand_s),
    )

    f_up_env, _, _ = _layer_n_env_scalars(env, T)
    v_up_raw = T(params.plant_uptake_vmax_s) * T(c_root_kgc_m2) * f_up_env
    v_up_eff = if plant_n_demand_s === nothing
        v_up_raw
    else
        dem = primal_max(T(plant_n_demand_s), zero(T))
        P = primal_float_type(T)
        nd = _SOIL_DEFAULTS.nitrogen
        reg = T(P === Float32 ? nd.demand_reg_f32 : P(nd.demand_reg_f64))
        (v_up_raw * dem) / (v_up_raw + dem + reg)
    end

    i1 = firstindex(n_curr.n_org)
    no_next, nm_next, g_min, f_imm, f_up, f_lch, f_den = _step_single_layer_nitrogen(
        T(c_tot_curr), T(rh_mean), T(n_curr.n_org[i1]), T(n_curr.n_min[i1]),
        T(litter_c_flux), T(lit_n), T(ext_n), v_up_eff, env, params, T(runoff_scale), T(dt),
    )

    no_vec = similar(n_curr.n_org, T)
    nm_vec = similar(n_curr.n_min, T)
    no_vec[i1] = no_next
    nm_vec[i1] = nm_next
    n_next = SoilNitrogenState(no_vec, nm_vec)
    net_min = g_min - f_imm
    flx = SoilNitrogenFluxes{T}(
        T(lit_n), T(ext_n), g_min, f_imm, net_min, f_up, f_lch, zero(T), f_den, zero(T),
    )
    return c_next, n_next, T(rh_mean), zero(T), flx
end

function step_soil_cn(
    col::VerticalSoilColumn{FT},
    c_curr::AbstractMatrix{<:Real},
    n_curr::SoilNitrogenState,
    env_or_layers::Union{SoilEnvironment,AbstractVector{<:SoilEnvironment}},
    params::SoilNitrogenParameters,
    litter_c_flux::Real,
    dt::Real;
    c_root_kgc_m2::Real = zero(dt),
    plant_n_demand_s::Union{Nothing,Real} = nothing,
    litter_n_flux_s::Union{Nothing,Real} = nothing,
    external_n_input_s::Union{Nothing,Real} = nothing,
    runoff_scale::Real = one(dt),
    advection_scale::Real = one(FT),
    deep_threshold_m::Real = oftype(dt, _srat(typeof(dt), _SOIL_DEFAULTS.nitrogen.deep_threshold_m)),
) where {FT}
    layer_envs = env_or_layers isa SoilEnvironment ? fill(env_or_layers, nlayers(col)) : env_or_layers
    require_same_precision(
        step_soil_cn, zero(FT), c_curr, n_curr.n_org, n_curr.n_min, layer_envs, params,
        litter_c_flux, dt, c_root_kgc_m2, runoff_scale, advection_scale, deep_threshold_m,
    )
    plant_n_demand_s !== nothing && require_same_precision(step_soil_cn, dt, plant_n_demand_s)
    litter_n_flux_s !== nothing && require_same_precision(step_soil_cn, dt, litter_n_flux_s)
    external_n_input_s !== nothing && require_same_precision(step_soil_cn, dt, external_n_input_s)

    is_finite_scalar(dt) && primal_value(dt) > 0 || throw(ArgumentError("dt must be finite and positive"))
    is_finite_scalar(litter_c_flux) && primal_value(litter_c_flux) >= 0 ||
        throw(ArgumentError("litter_c_flux must be finite and nonnegative"))
    is_finite_scalar(c_root_kgc_m2) && primal_value(c_root_kgc_m2) >= 0 ||
        throw(ArgumentError("c_root_kgc_m2 must be finite and nonnegative"))

    nb = npools(col.base)
    nl = nlayers(col)
    size(c_curr) == (nb, nl) || throw(DimensionMismatch("c_curr must have size ($nb, $nl)"))
    length(layer_envs) == nl || throw(DimensionMismatch("layer_envs must have length $nl"))
    length(n_curr.n_org) == nl ||
        throw(DimensionMismatch("SoilNitrogenState length ($(length(n_curr.n_org))) must match nlayers ($nl)"))

    lit_n = litter_n_flux_s === nothing ? (litter_c_flux / params.cn_litter_default) : litter_n_flux_s
    ext_n = external_n_input_s === nothing ? params.bnf_n_dep_flux_s : external_n_input_s
    is_finite_scalar(lit_n) && primal_value(lit_n) >= 0 ||
        throw(ArgumentError("litter_n_flux_s must be finite and nonnegative"))
    is_finite_scalar(ext_n) && primal_value(ext_n) >= 0 ||
        throw(ArgumentError("external_n_input_s must be finite and nonnegative"))

    env_idx = collect(eachindex(layer_envs))
    e1 = layer_envs[env_idx[1]]
    T = promote_type(
        FT, eltype(c_curr), eltype(n_curr.n_org), typeof(e1.t_soil), typeof(params.cn_som_target),
        typeof(litter_c_flux), typeof(lit_n), typeof(ext_n), typeof(dt), typeof(c_root_kgc_m2),
        typeof(runoff_scale), typeof(advection_scale), typeof(deep_threshold_m),
        plant_n_demand_s === nothing ? typeof(dt) : typeof(plant_n_demand_s),
    )
    P = primal_float_type(T)
    dt_t = T(dt)

    c_next = similar(c_curr, T)
    r_idx = collect(axes(c_next, 1))
    c_idx = collect(axes(c_next, 2))
    cr_idx = collect(axes(c_curr, 1))
    cc_idx = collect(axes(c_curr, 2))
    n_ax = collect(eachindex(n_curr.n_org))

    u_ref = pool_input_fractions(col.base)
    b_idx = collect(eachindex(u_ref))
    tmp_curr = similar(u_ref, T)
    tmp_next = similar(u_ref, T)

    w_root = root_uptake_weights(col.dz, params.root_uptake_efolding_m)
    v_up_layers = Vector{T}(undef, nl)
    v_up_tot = zero(T)
    @inbounds for l in 1:nl
        f_up_l, _, _ = _layer_n_env_scalars(layer_envs[env_idx[l]], T)
        vl = T(params.plant_uptake_vmax_s) * T(c_root_kgc_m2) * T(w_root[l]) * f_up_l
        v_up_layers[l] = vl
        v_up_tot += vl
    end
    nd = _SOIL_DEFAULTS.nitrogen
    dem_scale = if plant_n_demand_s === nothing
        one(T)
    else
        dem = primal_max(T(plant_n_demand_s), zero(T))
        reg = T(P === Float32 ? nd.demand_reg_f32 : P(nd.demand_reg_f64))
        dem / (v_up_tot + dem + reg)
    end

    rh_total = zero(T)
    gross_min_tot = zero(T)
    immob_tot = zero(T)
    uptake_tot = zero(T)
    min_leach_tot = zero(T)
    denit_tot = zero(T)
    deep_net_min_tot = zero(T)

    n_org_mid = Vector{T}(undef, nl)
    n_min_mid = Vector{T}(undef, nl)
    f_mob_layer = Vector{T}(undef, nl)
    c_reg_mob = T(P === Float32 ? nd.c_reg_f32 : (P === Float64 ? nd.c_reg_f64 : eps(P)^2))
    top_share = T(_srat(P, nd.ext_n_top_share))
    root_share = one(T) - top_share

    for l in 1:nl
        c_layer_0 = zero(T)
        @inbounds for p in 1:nb
            cp = T(c_curr[cr_idx[p], cc_idx[l]])
            tmp_curr[b_idx[p]] = cp
            c_layer_0 += cp
        end
        w_in_l = T(col.input_weights[l])
        lit_c_l = T(litter_c_flux) * w_in_l
        lit_n_l = T(lit_n) * w_in_l
        # External N deposition + root-symbiotic BNF enters topsoil + root profile
        ext_n_l = T(ext_n) * (top_share * (l == 1 ? one(T) : zero(T)) + root_share * T(w_root[l]))
        rz_l = _layer_depth_scale(col, T, l)

        _, rh_l_raw = step_soil_carbon!(
            tmp_next, col.base, tmp_curr, layer_envs[env_idx[l]], lit_c_l, dt_t;
            depth_factor = rz_l,
        )
        rh_l = T(rh_l_raw)
        rh_total += rh_l

        c_tot_post = zero(T)
        c_mob_post = zero(T)
        @inbounds for p in 1:nb
            cp_n = tmp_next[b_idx[p]]
            c_next[r_idx[p], c_idx[l]] = cp_n
            c_tot_post += cp_n
            col.mix_mask[p] && (c_mob_post += cp_n)
        end
        f_mob_layer[l] = all(col.mix_mask) ? one(T) :
            (primal_value(c_tot_post) > zero(P) ? primal_clamp(c_mob_post / (c_tot_post + c_reg_mob), zero(T), one(T)) : zero(T))

        no_l, nm_l, g_min_l, f_imm_l, f_up_l, f_lch_l, f_den_l = _step_single_layer_nitrogen(
            c_layer_0, rh_l, T(n_curr.n_org[n_ax[l]]), T(n_curr.n_min[n_ax[l]]),
            lit_c_l, lit_n_l, ext_n_l, v_up_layers[l] * dem_scale,
            layer_envs[env_idx[l]], params, T(runoff_scale), dt_t,
            T(col.dz[l]),
        )
        n_org_mid[l] = no_l
        n_min_mid[l] = nm_l
        gross_min_tot += g_min_l
        immob_tot += f_imm_l
        uptake_tot += f_up_l
        min_leach_tot += f_lch_l
        denit_tot += f_den_l
        if primal_value(col.zc[l]) >= primal_value(deep_threshold_m)
            deep_net_min_tot += (g_min_l - f_imm_l)
        end
    end

    # Apply identical backward-Euler tridiagonal vertical transport to mixed C pools and mobile N_org
    s_pos, s_neg = _split_signed(T(advection_scale))
    r_leach_dt = _bottom_leach_rate(col, T, s_pos, s_neg) * dt_t

    n_org_mob = T[f_mob_layer[l] * n_org_mid[l] for l in 1:nl]
    n_org_immob = T[(one(T) - f_mob_layer[l]) * n_org_mid[l] for l in 1:nl]

    if nl > 1
        dl = Vector{T}(undef, nl - 1)
        d = ones(T, nl)
        du = Vector{T}(undef, nl - 1)
        @inbounds for l in 1:(nl - 1)
            r_down, r_up = _face_upwind_rates(col, T, l, s_pos, s_neg)
            rd = T(r_down * dt_t)
            ru = T(r_up * dt_t)
            d[l] += rd
            dl[l] = -rd
            d[l + 1] += ru
            du[l] = -ru
        end
        if col.bottom_boundary === :free_drainage
            @inbounds d[nl] += r_leach_dt
        end
        tri = Tridiagonal(dl, d, du)
        rhs = Vector{T}(undef, nl)
        for p in 1:nb
            col.mix_mask[p] || continue
            @inbounds for l in 1:nl
                rhs[l] = c_next[r_idx[p], c_idx[l]]
            end
            sol_p = _safe_linear_solve(tri, rhs, "backward-Euler vertical transport matrix is singular")
            @inbounds for l in 1:nl
                c_next[r_idx[p], c_idx[l]] = sol_p[l]
            end
        end
        n_org_mob = _safe_linear_solve(tri, n_org_mob, "backward-Euler vertical N transport matrix is singular")
    elseif col.bottom_boundary === :free_drainage
        inv_a = inv(one(T) + r_leach_dt)
        @inbounds for p in 1:nb
            col.mix_mask[p] || continue
            c_next[r_idx[p], c_idx[1]] *= inv_a
        end
        n_org_mob[1] *= inv_a
    end

    no_out = similar(n_curr.n_org, T)
    nm_out = similar(n_curr.n_min, T)
    @inbounds for l in 1:nl
        no_out[n_ax[l]] = n_org_mob[l] + n_org_immob[l]
        nm_out[n_ax[l]] = n_min_mid[l]
    end
    n_next = SoilNitrogenState(no_out, nm_out)

    c_leach_mean = col.bottom_boundary === :closed ? zero(T) :
        primal_max(T(litter_c_flux) - rh_total - (sum(c_next) - sum(c_curr)) / dt_t, zero(T))
    org_leach_s = col.bottom_boundary === :closed ? zero(T) :
        primal_max((sum(n_org_mid) - sum(no_out)) / dt_t, zero(T))

    flx = SoilNitrogenFluxes{T}(
        T(lit_n), T(ext_n), gross_min_tot, immob_tot, gross_min_tot - immob_tot,
        uptake_tot, min_leach_tot, org_leach_s, denit_tot, deep_net_min_tot,
    )
    return c_next, n_next, rh_total, c_leach_mean, flx
end
