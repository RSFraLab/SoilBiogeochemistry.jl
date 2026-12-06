"""
    AbstractSoilBGCModel

Supertype for soil organic carbon and heterotrophic respiration models.
"""
abstract type AbstractSoilBGCModel <: AbstractSoilScalar end

"""
    CompartmentalCascade(; transfer, base_rates, input_fractions, modifier, pool_names=Symbol[])
    CompartmentalCascade(transfer, base_rates, input_fractions, modifier, pool_names)

Construct a linear or quasi-linear ``n``-pool compartmental soil carbon model
``\\mathrm{d}\\mathbf{C}/\\mathrm{d}t = \\mathbf{u} \\, I(t) + \\mathbf{A} \\, \\mathrm{diag}(\\mathbf{k} \\odot \\boldsymbol{\\xi}(\\mathrm{env})) \\, \\mathbf{C}``,
unifying `CENTURY`, `RothC`, `CASA'`, `CTC`, `Yasso`, `LPJmL`, and `DALEC` cascades.

# Contracts
- `transfer`: ``n \\times n`` transfer matrix ``\\mathbf{A}`` with `A[i, i] == -1`,
  nonnegative off-diagonals `A[i, j] ≥ 0`, and nonpositive column sums
  `sum(A[:, j]) ≤ 0` (the respired ``\\mathrm{CO_2}`` fraction of pool `j` is `-sum(A[:, j])`).
- `base_rates`: ``n``-element vector of base turnover rate constants [s⁻¹] (`> 0`).
- `input_fractions`: ``n``-element vector of litter input partition weights (`≥ 0`, `sum ≈ 1`).
- `modifier`: either a single [`AbstractRateModifier`](@ref) shared across all pools or an
  `AbstractVector{<:AbstractRateModifier}` of per-pool modifiers (e.g. `LPJmL` capped SOM
  alongside uncapped surface litter).
"""
struct CompartmentalCascade{
    FT<:Real,
    TM<:AbstractMatrix{FT},
    TV<:AbstractVector{FT},
    M,
} <: AbstractSoilBGCModel
    transfer::TM
    base_rates::TV
    input_fractions::TV
    modifier::M
    pool_names::Vector{Symbol}
    function CompartmentalCascade(
        transfer::TM,
        base_rates::TV,
        input_fractions::TV,
        modifier::M,
        pool_names::Vector{Symbol} = Symbol[],
    ) where {
        FT<:Real,
        TM<:AbstractMatrix{FT},
        TV<:AbstractVector{FT},
        M<:Union{AbstractRateModifier,AbstractVector{<:AbstractRateModifier}},
    }
        is_continuous_scalar(FT) || throw(MethodError(CompartmentalCascade, (transfer, base_rates, input_fractions, modifier, pool_names)))
        require_same_precision(CompartmentalCascade, transfer, base_rates, input_fractions, modifier)
        ax = axes(base_rates, 1)
        axes(input_fractions, 1) == ax ||
            throw(DimensionMismatch("input_fractions axis must match base_rates axis"))
        axes(transfer) == (ax, ax) ||
            throw(DimensionMismatch("transfer axes must match (axes(base_rates, 1), axes(base_rates, 1))"))
        n = length(base_rates)
        n > 0 || throw(ArgumentError("CompartmentalCascade requires at least one pool"))
        if modifier isa AbstractVector
            axes(modifier, 1) == ax ||
                throw(DimensionMismatch("per-pool modifier vector axis must match base_rates axis"))
            P_expected = primal_float_type(FT)
            for j in ax
                P_j = runtime_precision_type(modifier[j])
                (P_j === Nothing || P_j === P_expected) ||
                    throw(MethodError(CompartmentalCascade, (transfer, base_rates, input_fractions, modifier, pool_names)))
            end
        end
        PFT = primal_float_type(FT)
        diag_tol = PFT(8) * eps(PFT)
        col_tol = PFT(max(16, 8 * n)) * eps(PFT)
        u_sum = zero(PFT)
        for j in ax
            kj_raw = base_rates[j]
            is_finite_scalar(kj_raw) && primal_value(kj_raw) > 0 ||
                throw(ArgumentError("base_rates[$j] must be finite and strictly positive"))
            uj_raw = input_fractions[j]
            is_finite_scalar(uj_raw) ||
                throw(ArgumentError("input_fractions[$j] must be finite"))
            uj = primal_value(uj_raw)
            uj >= 0 || throw(ArgumentError("input_fractions[$j] must be nonnegative"))
            u_sum += uj
            col_sum = zero(PFT)
            for i in ax
                aij_raw = transfer[i, j]
                is_finite_scalar(aij_raw) ||
                    throw(ArgumentError("transfer[$i, $j] must be finite"))
                aij = primal_value(aij_raw)
                if i == j
                    abs(aij + one(PFT)) <= diag_tol ||
                        throw(ArgumentError("diagonal transfer[$j, $j] must equal -1"))
                else
                    aij >= zero(PFT) ||
                        throw(ArgumentError("off-diagonal transfer[$i, $j] must be nonnegative (got $aij)"))
                end
                col_sum += aij
            end
            col_sum <= col_tol ||
                throw(ArgumentError("column $j of transfer has positive sum ($col_sum), violating mass conservation"))
        end
        abs(u_sum - one(PFT)) <= col_tol ||
            throw(ArgumentError("input_fractions must sum to 1 (got $u_sum)"))
        names_out = isempty(pool_names) ? [Symbol("pool_", k) for k in 1:n] : copy(pool_names)
        length(names_out) == n ||
            throw(DimensionMismatch("pool_names must have length $n"))
        return new{FT,TM,TV,M}(transfer, base_rates, input_fractions, modifier, names_out)
    end
end

function CompartmentalCascade(;
    transfer::AbstractMatrix{<:Real},
    base_rates::AbstractVector{<:Real},
    input_fractions::AbstractVector{<:Real},
    modifier::Union{AbstractRateModifier,AbstractVector{<:AbstractRateModifier}},
    pool_names::AbstractVector{Symbol} = Symbol[],
)
    return CompartmentalCascade(transfer, base_rates, input_fractions, modifier, collect(pool_names))
end

"""
    npools(model::CompartmentalCascade)

Return the number of carbon pools in `model`.
"""
@inline npools(model::CompartmentalCascade) = length(model.base_rates)

"""
    model_scalar_type(model::AbstractSoilBGCModel)

Return the continuous scalar precision type `FT` parameterizing `model`.
"""
@inline model_scalar_type(::CompartmentalCascade{FT}) where {FT} = FT

"""
    pool_input_fractions(model::AbstractSoilBGCModel)

Return the litter-input partition vector across the compartments of `model` (`sum == 1`).
"""
@inline pool_input_fractions(model::CompartmentalCascade) = model.input_fractions

"""
    is_diagonal_pool_model(model::AbstractSoilBGCModel) -> Bool

Return `true` if compartments in `model` decay in parallel without inter-pool carbon
transfers (diagonal compartmental matrix), enabling `O(n_p n_l)` decoupled depth-block
solvers in [`VerticalSoilColumn`](@ref).
"""
is_diagonal_pool_model(::AbstractSoilBGCModel) = false
function is_diagonal_pool_model(model::CompartmentalCascade)
    ax = axes(model.transfer, 1)
    @inbounds for j in ax, i in ax
        i == j && continue
        is_exact_zero_scalar(model.transfer[i, j]) || return false
    end
    return true
end

@inline _ungated_temp_scalar(s::GatedTempScalar) = _ungated_temp_scalar(s.base)
@inline _ungated_temp_scalar(s::AbstractTemperatureScalar) = s

function _ungated_thermal_pair(mod::AbstractRateModifier, t_p::Real, t_m::Real)
    if mod isa MultiplicativeModifier
        base_t = _ungated_temp_scalar(mod.temperature)
        return temperature_scalar(base_t, t_p), temperature_scalar(base_t, t_m)
    elseif mod isa CappedModifier
        return _ungated_thermal_pair(mod.base, t_p, t_m)
    end
    return nothing
end

function _thermal_only_rate_pair(mod::AbstractRateModifier, env_p::SoilEnvironment, env_m::SoilEnvironment)
    if mod isa MultiplicativeModifier && !(mod.moisture isa FreezeStepLinearMoisture)
        return (
            temperature_scalar(mod.temperature, env_p, mod.routing),
            temperature_scalar(mod.temperature, env_m, mod.routing),
        )
    elseif mod isa CappedModifier
        return _thermal_only_rate_pair(mod.base, env_p, env_m)
    end
    return (
        environmental_modifier(mod, env_p),
        environmental_modifier(mod, env_m),
    )
end

@inline function _modifier_result_type(model::CompartmentalCascade, env::SoilEnvironment)
    ax = axes(model.base_rates, 1)
    j0 = first(ax)
    if model.modifier isa AbstractRateModifier
        return typeof(model.base_rates[j0] * environmental_modifier(model.modifier, env))
    end
    T = typeof(model.base_rates[j0] * environmental_modifier(model.modifier[j0], env))
    for j in Iterators.drop(ax, 1)
        T = promote_type(T, typeof(model.base_rates[j] * environmental_modifier(model.modifier[j], env)))
    end
    return T
end

@inline function _safe_temp_step(::Type{T}, env::SoilEnvironment, routing::AbstractTemperatureRouting) where {T<:Real}
    P = primal_float_type(T)
    h_base = P === Float32 ? P(_SOIL_DEFAULTS.fd_temp_step_f32) : (P === Float64 ? P(_SOIL_DEFAULTS.fd_temp_step_f64) : cbrt(eps(P)))
    t_r = primal_value(routed_temperature(routing, env))
    h_lim = t_r / P(4)
    if routing isa TopLayerFreezeGateRouting
        h_lim = min(h_lim, primal_value(env.t_top_soil) / P(4))
    end
    return T(min(h_base, h_lim))
end

"""
    pool_activation_energies(model::AbstractSoilBGCModel, env::SoilEnvironment;
        include_gate=...)

Return effective activation energies [kJ mol⁻¹] per compartment of `model` at `env`.

- For `DisorderedSoilModel` (loaded with `DisorderedKinetics`), `include_gate=false`
  (default) returns exact intrinsic node energies (`DKModel`) or the ungated routed
  Arrhenius tangent; `include_gate=true` adds the local routed thermal sensitivity of
  `temperature_gate` and `routing`.
- For [`CompartmentalCascade`](@ref), `include_gate=true` (default) evaluates the local
  Arrhenius tangent ``R T_{\\mathrm{r}}^2 \\partial \\ln k_j / \\partial T_{\\mathrm{r}}``
  (`R = 8.314462618e-3 kJ mol⁻¹ K⁻¹`) with respect to each pool's routed temperature
  (`SoilTempRouting`, `AirTempRouting`, `TopLayerFreezeGateRouting`); `include_gate=false`
  strips [`GatedTempScalar`](@ref), [`TopLayerFreezeGateRouting`](@ref) shutoff,
  [`CappedModifier`](@ref), and temperature-dependent moisture steps such as
  [`FreezeStepLinearMoisture`](@ref).
"""
function pool_activation_energies(
    model::CompartmentalCascade,
    env::SoilEnvironment;
    include_gate::Bool = true,
)
    require_same_precision(pool_activation_energies, model, env)
    ax = axes(model.base_rates, 1)
    T = _modifier_result_type(model, env)
    P = primal_float_type(T)
    r_kj = T(_srat(P, _SOIL_DEFAULTS.gas_constant_kj))
    out = similar(model.base_rates, T)
    @inbounds for j in ax
        mod_j = model.modifier isa AbstractRateModifier ? model.modifier : model.modifier[j]
        rout_j = _modifier_routing(mod_j)
        t_r = T(routed_temperature(rout_j, env))
        h = _safe_temp_step(T, env, rout_j)
        two_h = h + h
        rt2 = r_kj * t_r * t_r
        if !include_gate
            pair = _ungated_thermal_pair(mod_j, t_r + h, t_r - h)
            if pair !== nothing
                fp, fm = pair
                out[j] = (primal_value(fp) > 0 && primal_value(fm) > 0) ?
                    T(rt2 * (log(fp) - log(fm)) / two_h) : zero(T)
                continue
            end
        end
        env_p = _perturb_routed_env(env, rout_j, h)
        env_m = _perturb_routed_env(env, rout_j, -h)
        kp = model.base_rates[j] * environmental_modifier(mod_j, env_p)
        km = model.base_rates[j] * environmental_modifier(mod_j, env_m)
        if primal_value(kp) > 0 && primal_value(km) > 0
            out[j] = T(rt2 * (log(kp) - log(km)) / two_h)
        else
            fp, fm = _thermal_only_rate_pair(mod_j, env_p, env_m)
            if primal_value(fp) > 0 && primal_value(fm) > 0
                out[j] = T(rt2 * (log(fp) - log(fm)) / two_h)
            else
                out[j] = zero(T)
            end
        end
    end
    return out
end

@inline _pool_modifier(mod::AbstractRateModifier, env::SoilEnvironment, _) =
    environmental_modifier(mod, env)
@inline _pool_modifier(mods::AbstractVector{<:AbstractRateModifier}, env::SoilEnvironment, j) =
    environmental_modifier(mods[j], env)

"""
    compartmental_operator(model::CompartmentalCascade, env::SoilEnvironment)

Assemble the instantaneous ``n \\times n`` compartmental matrix
``\\mathbf{B}(\\mathrm{env}) = \\mathbf{A} \\, \\mathrm{diag}(\\mathbf{k} \\odot \\boldsymbol{\\xi}(\\mathrm{env}))`` [s⁻¹].
"""
function compartmental_operator(model::CompartmentalCascade, env::SoilEnvironment)
    require_same_precision(compartmental_operator, model, env)
    ax = axes(model.base_rates, 1)
    T = promote_type(eltype(model.transfer), _modifier_result_type(model, env))
    B = similar(model.transfer, T)
    @inbounds for j in ax
        kj = model.base_rates[j] * _pool_modifier(model.modifier, env, j)
        for i in ax
            B[i, j] = model.transfer[i, j] * kj
        end
    end
    return B
end

"""
    soil_respiration(model::CompartmentalCascade, pools::AbstractVector, env::SoilEnvironment)

Compute instantaneous heterotrophic respiration flux ``R_h = -\\mathbf{1}^\\top \\mathbf{B}(\\mathrm{env}) \\mathbf{C}``
[kgC m⁻² s⁻¹] from standing `pools` [kgC m⁻²].
"""
function soil_respiration(
    model::CompartmentalCascade,
    pools::AbstractVector{<:Real},
    env::SoilEnvironment,
)
    require_same_precision(soil_respiration, model, pools, env)
    ax = axes(model.base_rates, 1)
    axes(pools, 1) == ax || throw(DimensionMismatch("pools axis must match model.base_rates axis"))
    T = promote_type(eltype(model.transfer), _modifier_result_type(model, env), eltype(pools))
    rh = zero(T)
    @inbounds for j in ax
        kj = model.base_rates[j] * _pool_modifier(model.modifier, env, j)
        col_sum = zero(eltype(model.transfer))
        for i in ax
            col_sum += model.transfer[i, j]
        end
        resp_frac = primal_max(-col_sum, zero(col_sum))
        rh += resp_frac * kj * pools[j]
    end
    return rh
end

"""
    step_soil_carbon!(c_next, model::CompartmentalCascade, c_curr, env::SoilEnvironment,
        litter_flux, dt; depth_factor=one(dt)) -> (c_next, rh_flux)

Overwrite `c_next` with updated soil carbon pools [kgC m⁻²] after timestep `dt` [s]
under constant `litter_flux` [kgC m⁻² s⁻¹] and optional nonnegative decomposition multiplier
`depth_factor`, returning `(c_next, rh_flux)`.

Propagates the constant-input affine ODE ``\\mathrm{d}\\mathbf{c}/\\mathrm{d}t = \\mathbf{B}\\mathbf{c} + \\mathbf{u} I``
exactly via ``e^{\\mathbf{B}\\Delta t}\\mathbf{c}_0 + \\Delta t \\, \\varphi_1(\\mathbf{B}\\Delta t)(\\mathbf{u} I)``
(cancellation-free `-expm1` scalar updates on diagonal operators and scaling-and-squaring
exponential integration on coupled cascades). Safe when `c_next` aliases or overlaps
`c_curr`. Mass balance `sum(c_next) - sum(c_curr) == (litter_flux - rh_flux) * dt` holds
to machine precision.
"""
function step_soil_carbon!(
    c_next::AbstractVector{T},
    model::CompartmentalCascade,
    c_curr::AbstractVector{<:Real},
    env::SoilEnvironment,
    litter_flux::Real,
    dt::Real;
    depth_factor::Real = one(dt),
) where {T<:Real}
    require_same_precision(step_soil_carbon!, c_next, model, c_curr, env, litter_flux, dt, depth_factor)
    primal_value(dt) > 0 || throw(ArgumentError("dt must be positive"))
    primal_value(depth_factor) >= 0 || throw(ArgumentError("depth_factor must be nonnegative"))
    ax = axes(model.base_rates, 1)
    axes(c_next, 1) == ax && axes(c_curr, 1) == ax ||
        throw(DimensionMismatch("c_next and c_curr axes must match model.base_rates axis"))
    _arrays_may_alias(c_next, c_curr) && (c_curr = copy(c_curr))

    if is_diagonal_pool_model(model)
        rh_mass = zero(T)
        @inbounds for j in ax
            resp_frac = primal_max(-model.transfer[j, j], zero(eltype(model.transfer)))
            rate_j = resp_frac * model.base_rates[j] * _pool_modifier(model.modifier, env, j) * depth_factor
            f_j = decay_fraction(rate_j, dt)
            phi1_j, om_phi1_j = _phi1_and_complement(rate_j, dt)
            in_j = model.input_fractions[j] * litter_flux * dt
            c_j = c_curr[j]
            decayed_j = c_j * f_j
            c_next[j] = T(c_j - decayed_j + in_j * phi1_j)
            rh_mass = T(rh_mass + decayed_j + in_j * om_phi1_j)
        end
        return c_next, T(rh_mass / dt)
    end

    n = length(model.base_rates)
    B_mat = Matrix{T}(undef, n, n)
    r_resp = Vector{T}(undef, n)
    c0_vec = Vector{T}(undef, n)
    j_vec = Vector{T}(undef, n)
    for (cj, j) in enumerate(ax)
        kj = T(model.base_rates[j] * _pool_modifier(model.modifier, env, j) * depth_factor)
        @inbounds c0_vec[cj] = T(c_curr[j])
        @inbounds j_vec[cj] = T(model.input_fractions[j] * litter_flux)
        col_sum = zero(eltype(model.transfer))
        for (ci, i) in enumerate(ax)
            @inbounds aij = model.transfer[i, j]
            @inbounds B_mat[ci, cj] = T(aij) * kj
            col_sum += aij
        end
        @inbounds r_resp[cj] = T(primal_max(-col_sum, zero(col_sum))) * kj
    end
    c_out, rh_mass = _expm_step_state(B_mat, r_resp, c0_vec, j_vec, T(dt))
    for (ci, i) in enumerate(ax)
        @inbounds c_next[i] = c_out[ci]
    end
    return c_next, T(rh_mass / T(dt))
end

"""
    step_soil_carbon(model::CompartmentalCascade, c_curr, env::SoilEnvironment,
        litter_flux, dt; depth_factor=one(dt)) -> (c_next, rh_flux)

Non-mutating companion to [`step_soil_carbon!`](@ref) allocating a fresh pool vector
with the same axes as `c_curr`.
"""
function step_soil_carbon(
    model::CompartmentalCascade,
    c_curr::AbstractVector{<:Real},
    env::SoilEnvironment,
    litter_flux::Real,
    dt::Real;
    depth_factor::Real = one(dt),
)
    require_same_precision(step_soil_carbon, model, c_curr, env, litter_flux, dt, depth_factor)
    ax = axes(model.base_rates, 1)
    axes(c_curr, 1) == ax || throw(DimensionMismatch("c_curr axis must match model.base_rates axis"))
    T = promote_type(
        eltype(c_curr), eltype(model.transfer), eltype(model.input_fractions),
        _modifier_result_type(model, env), typeof(litter_flux), typeof(dt), typeof(depth_factor),
    )
    c_next = similar(c_curr, T)
    return step_soil_carbon!(c_next, model, c_curr, env, litter_flux, dt; depth_factor)
end

"""
    steady_state_carbon(model::CompartmentalCascade, env::SoilEnvironment, mean_litter_flux)

Solve continuous-time analytical equilibrium ``\\mathbf{C}^* = (-\\mathbf{B}(\\mathrm{env}))^{-1} (\\mathbf{u} \\, \\bar{I})``
[kgC m⁻²] under stationary environment `env` and `mean_litter_flux` [kgC m⁻² s⁻¹].
Throws `DomainError` when ``\\mathbf{B}(\\mathrm{env})`` is singular (for example, when a
freeze gate shuts off all decomposition or a cycle has no respiratory exit).
"""
function steady_state_carbon(
    model::CompartmentalCascade,
    env::SoilEnvironment,
    mean_litter_flux::Real,
)
    require_same_precision(steady_state_carbon, model, env, mean_litter_flux)
    B = _to_onebased_matrix(compartmental_operator(model, env))
    rhs = _to_onebased_vector(model.input_fractions) .* mean_litter_flux
    sol = _safe_linear_solve(
        .-B, rhs,
        "steady_state_carbon compartmental operator is singular; no unique finite equilibrium exists",
    )
    return _wrap_like_vector(model.input_fractions, sol)
end

"""
    periodic_steady_state_carbon(model::CompartmentalCascade,
        envs::AbstractVector{<:SoilEnvironment}, litter_fluxes::AbstractVector{<:Real}, dt)

Compute the exact discrete Floquet periodic steady-state initial pool vector
``(\\mathbf{I} - \\boldsymbol{\\Phi}_P)^{-1} \\mathbf{b}_P`` matching [`step_soil_carbon!`](@ref)
across one seasonal or multi-year forcing cycle `(envs, litter_fluxes)` with step `dt` [s].
Under constant forcing, matches [`steady_state_carbon`](@ref) to machine precision.
Throws `DomainError` when the cycle monodromy defect ``\\mathbf{I} - \\boldsymbol{\\Phi}_P``
is singular for nonzero input.
"""
function periodic_steady_state_carbon(
    model::CompartmentalCascade,
    envs::AbstractVector{<:SoilEnvironment},
    litter_fluxes::AbstractVector{<:Real},
    dt::Real,
)
    require_same_precision(periodic_steady_state_carbon, model, envs, litter_fluxes, dt)
    isempty(envs) && throw(ArgumentError("envs must be non-empty"))
    axes(envs) == axes(litter_fluxes) ||
        throw(DimensionMismatch("envs and litter_fluxes must share identical axes"))
    primal_value(dt) > 0 || throw(ArgumentError("dt must be positive"))
    n = npools(model)
    ax = axes(model.base_rates, 1)
    e0 = first(envs)
    T = promote_type(
        eltype(model.transfer), eltype(model.input_fractions),
        _modifier_result_type(model, e0), eltype(litter_fluxes), typeof(dt),
    )
    W = _work_scalar_type(T)
    u_vec = _to_onebased_vector(W, model.input_fractions)
    k_vec = _to_onebased_vector(W, model.base_rates)
    dt_w = W(dt)

    if is_diagonal_pool_model(model)
        resp_diag = Vector{W}(undef, n)
        for (cj, j) in enumerate(ax)
            @inbounds resp_diag[cj] = W(primal_max(-model.transfer[j, j], zero(eltype(model.transfer))))
        end
        cum_hazard = zeros(W, n)
        b_p = zeros(W, n)
        for t_idx in eachindex(envs, litter_fluxes)
            env_t = envs[t_idx]
            lit_w = W(litter_fluxes[t_idx])
            for (cj, j) in enumerate(ax)
                rate_j = resp_diag[cj] * k_vec[cj] * W(_pool_modifier(model.modifier, env_t, j))
                h_j = rate_j * dt_w
                @inbounds cum_hazard[cj] += h_j
                @inbounds b_p[cj] = exp(-h_j) * b_p[cj] + u_vec[cj] * lit_w * dt_w * _phi1_decay(rate_j, dt_w)
            end
        end
        sol_w = Vector{W}(undef, n)
        for cj in 1:n
            if iszero(primal_value(cum_hazard[cj]))
                is_exact_zero_scalar(b_p[cj]) ||
                    throw(DomainError(cum_hazard[cj], "periodic_steady_state_carbon pool $cj has zero cumulative decay with nonzero litter input"))
                sol_w[cj] = zero(W)
            else
                sol_w[cj] = b_p[cj] / (-expm1(-cum_hazard[cj]))
            end
        end
        sol = T === W ? sol_w : T.(sol_w)
        return _wrap_like_vector(model.input_fractions, sol)
    end

    A_mat = _to_onebased_matrix(W, model.transfer)
    D_cycle = zeros(W, n, n)
    b_p = zeros(W, n)
    B_step = Matrix{W}(undef, n, n)
    j_step = Vector{W}(undef, n)
    for t_idx in eachindex(envs, litter_fluxes)
        env_t = envs[t_idx]
        lit_w = W(litter_fluxes[t_idx])
        for (cj, j) in enumerate(ax)
            kj = k_vec[cj] * W(_pool_modifier(model.modifier, env_t, j))
            @inbounds j_step[cj] = u_vec[cj] * lit_w
            @inbounds for ci in 1:n
                B_step[ci, cj] = A_mat[ci, cj] * kj
            end
        end
        P_step, D_step, Psi_step = _expm_step_operators(B_step, dt_w)
        D_cycle = D_step .+ D_cycle .+ D_step * D_cycle
        b_p = P_step * b_p .+ Psi_step * j_step
    end
    sol_w = if all(is_exact_zero_scalar, b_p)
        zeros(W, n)
    else
        _safe_linear_solve(
            .-D_cycle, b_p,
            "periodic_steady_state_carbon monodromy defect is singular; no unique periodic equilibrium exists",
        )
    end
    sol = T === W ? sol_w : T.(sol_w)
    return _wrap_like_vector(model.input_fractions, sol)
end

"""
    steady_transit_time(model::CompartmentalCascade, env::SoilEnvironment; seconds_per_unit=one(env.t_soil))

Compute steady-state mean carbon transit time ``\\tau = \\mathbf{1}^\\top (-\\mathbf{B})^{-1} \\mathbf{u}``
divided by `seconds_per_unit` (default `1` gives seconds; pass `31557600.0` for years).
"""
function steady_transit_time(
    model::CompartmentalCascade,
    env::SoilEnvironment;
    seconds_per_unit::Real = one(env.t_soil),
)
    require_same_precision(steady_transit_time, model, env, seconds_per_unit)
    B = _to_onebased_matrix(compartmental_operator(model, env))
    u = _to_onebased_vector(model.input_fractions)
    z = _safe_linear_solve(.-B, u, "steady_transit_time compartmental operator is singular")
    return sum(z) / seconds_per_unit
end

"""
    steady_mean_age(model::CompartmentalCascade, env::SoilEnvironment; seconds_per_unit=one(env.t_soil))

Compute steady-state stock-weighted mean carbon age ``\\bar{a} = (\\mathbf{1}^\\top (-\\mathbf{B})^{-2} \\mathbf{u}) / (\\mathbf{1}^\\top (-\\mathbf{B})^{-1} \\mathbf{u})``
divided by `seconds_per_unit`.
"""
function steady_mean_age(
    model::CompartmentalCascade,
    env::SoilEnvironment;
    seconds_per_unit::Real = one(env.t_soil),
)
    require_same_precision(steady_mean_age, model, env, seconds_per_unit)
    B = _to_onebased_matrix(compartmental_operator(model, env))
    u = _to_onebased_vector(model.input_fractions)
    neg_B = .-B
    z1 = _safe_linear_solve(neg_B, u, "steady_mean_age compartmental operator is singular")
    z2 = _safe_linear_solve(neg_B, z1, "steady_mean_age compartmental operator is singular")
    return (sum(z2) / sum(z1)) / seconds_per_unit
end

"""
    steady_age_amplification(model::CompartmentalCascade, env::SoilEnvironment)

Compute the dimensionless age-to-transit-time ratio ``\\bar{a} / \\tau``. For any cascade
with a single shared environmental scalar ``\\xi(\\mathrm{env})``, ``\\bar{a}/\\tau`` is
strictly invariant to temperature and moisture.
"""
function steady_age_amplification(model::CompartmentalCascade, env::SoilEnvironment)
    require_same_precision(steady_age_amplification, model, env)
    B = _to_onebased_matrix(compartmental_operator(model, env))
    u = _to_onebased_vector(model.input_fractions)
    neg_B = .-B
    z1 = _safe_linear_solve(neg_B, u, "steady_age_amplification compartmental operator is singular")
    z2 = _safe_linear_solve(neg_B, z1, "steady_age_amplification compartmental operator is singular")
    return sum(z2) / (sum(z1) ^ 2)
end

"""
    steady_radiocarbon_modern(model::CompartmentalCascade, env::SoilEnvironment, lambda_decay)

Compute steady-state bulk radiocarbon fraction modern
``F^{14}\\mathrm{C} = (\\mathbf{1}^\\top (\\lambda \\mathbf{I} - \\mathbf{B})^{-1} \\mathbf{u}) / (\\mathbf{1}^\\top (-\\mathbf{B})^{-1} \\mathbf{u})``
for radioactive decay constant `lambda_decay` [s⁻¹].
"""
function steady_radiocarbon_modern(
    model::CompartmentalCascade,
    env::SoilEnvironment,
    lambda_decay::Real,
)
    require_same_precision(steady_radiocarbon_modern, model, env, lambda_decay)
    primal_value(lambda_decay) > 0 || throw(ArgumentError("lambda_decay must be positive [s⁻¹]"))
    B = _to_onebased_matrix(compartmental_operator(model, env))
    n = size(B, 1)
    u = _to_onebased_vector(model.input_fractions)
    z0 = _safe_linear_solve(.-B, u, "steady_radiocarbon_modern compartmental operator is singular")
    T_rad = promote_type(eltype(B), typeof(lambda_decay))
    z_rad = _safe_linear_solve(
        lambda_decay * Matrix{T_rad}(I, n, n) - B, u,
        "steady_radiocarbon_modern radiocarbon operator is singular",
    )
    return sum(z_rad) / sum(z0)
end

"""
    default_soil_params_path()

Return the filesystem path to the bundled `trendy_v15_soil_reference.toml` parameter file.
"""
default_soil_params_path() = joinpath(dirname(@__DIR__), "params", "trendy_v15_soil_reference.toml")

"""
    load_soil_reference_params(path=default_soil_params_path())

Parse a TOML dictionary of reference soil biogeochemistry parameters.
"""
load_soil_reference_params(path::AbstractString = default_soil_params_path()) = TOML.parsefile(path)

"""
    century_3pool_cascade(::Type{FT}; sand, clay, base_rates_yr, input_fractions,
        seconds_per_year, modifier) where {FT<:Real}

Construct the source-faithful 3-pool `CENTURY` (`active`, `slow`, `passive`) cascade from
`somdec.f` / `prelim.f` texture transfer rules (`sand`, `clay` fractions in `[0, 1]`).
"""
function century_3pool_cascade(
    ::Type{FT};
    sand::Real,
    clay::Real,
    base_rates_yr::AbstractVector{<:Real},
    input_fractions::AbstractVector{<:Real},
    seconds_per_year::Real,
    modifier::Union{AbstractRateModifier,AbstractVector{<:AbstractRateModifier}},
) where {FT<:Real}
    length(base_rates_yr) == 3 && length(input_fractions) == 3 ||
        throw(DimensionMismatch("century_3pool_cascade requires 3 pools"))
    s, c = FT(sand), FT(clay)
    P = primal_float_type(FT)
    cc = _SOIL_DEFAULTS.century_cascade
    eftext = FT(_srat(P, cc.eftext_c0)) + FT(_srat(P, cc.eftext_sand)) * s
    p1co2 = FT(_srat(P, cc.p1co2_c0)) + FT(_srat(P, cc.p1co2_sand)) * s
    fps1s3 = FT(_srat(P, cc.fps1s3_c0)) + FT(_srat(P, cc.fps1s3_clay)) * c
    fps1s2 = one(FT) - p1co2 - fps1s3
    fps2s3 = FT(_srat(P, cc.fps2s3_c0)) + FT(_srat(P, cc.fps2s3_clay)) * c
    fps2s1 = one(FT) - FT(_srat(P, cc.fps2s1_resp)) - fps2s3
    fps3s1 = FT(_srat(P, cc.fps3s1))

    A = FT[
        -1       fps2s1   fps3s1;
         fps1s2 -1        0;
         fps1s3  fps2s3  -1
    ]
    sec = FT(seconds_per_year)
    br = _to_onebased_vector(FT, base_rates_yr)
    k = FT[br[1] * eftext / sec, br[2] / sec, br[3] / sec]
    u = _to_onebased_vector(FT, input_fractions)
    return CompartmentalCascade(A, k, u, modifier, [:active, :slow, :passive])
end

"""
    rothc_4pool_cascade(::Type{FT}; clay_percent, dpm_rpm_ratio, base_rates_yr,
        seconds_per_year, modifier) where {FT<:Real}

Construct the 4-pool Coleman & Jenkinson (1996) / `JULES` RothC cascade (`dpm`, `rpm`,
`bio`, `hum`, `soilcarb_jls.F90:229-244, 373-378`) using the clay humification efficiency law
``x = 1.67 (1.85 + 1.60 \\exp(-0.0786 \\cdot \\mathrm{clay\\%}))``, retention
``r = (1 + x)^{-1}``, and gross shares ``b = 0.46 r`` (`bio`), ``h = 0.54 r`` (`hum`).

Self-recycling (`bio -> bio` and `hum -> hum`) is represented under the normalized
`A[j, j] == -1` contract by setting effective net exit rates ``k'_{\\mathrm{bio}} = (1 - b) k_{\\mathrm{bio}}``
and ``k'_{\\mathrm{hum}} = (1 - h) k_{\\mathrm{hum}}`` with rescaled off-diagonal transfers
``A_{\\mathrm{hum,bio}} = h / (1 - b)`` and ``A_{\\mathrm{bio,hum}} = b / (1 - h)``.
"""
function rothc_4pool_cascade(
    ::Type{FT};
    clay_percent::Real,
    dpm_rpm_ratio::Real,
    base_rates_yr::AbstractVector{<:Real},
    seconds_per_year::Real,
    modifier::Union{AbstractRateModifier,AbstractVector{<:AbstractRateModifier}},
) where {FT<:Real}
    length(base_rates_yr) == 4 || throw(DimensionMismatch("rothc_4pool_cascade requires 4 pools"))
    cp = FT(clay_percent)
    r = FT(dpm_rpm_ratio)
    0 <= primal_value(cp) <= 100 ||
        throw(ArgumentError("clay_percent must lie in [0, 100]"))
    primal_value(r) >= 0 || throw(ArgumentError("dpm_rpm_ratio must be nonnegative"))
    P = primal_float_type(FT)
    rc = _SOIL_DEFAULTS.rothc_cascade
    x = FT(_srat(P, rc.x_mult)) * (
        FT(_srat(P, rc.x_c0)) + FT(_srat(P, rc.x_amp)) * exp(FT(_srat(P, rc.x_clay_exp)) * cp)
    )
    ret = inv(one(FT) + x)
    f_bio = FT(_srat(P, rc.f_bio_share)) * ret
    f_hum = FT(_srat(P, rc.f_hum_share)) * ret
    one_m_bio = one(FT) - f_bio
    one_m_hum = one(FT) - f_hum

    A = FT[
        -1      0      0                  0;
         0     -1      0                  0;
         f_bio  f_bio -1                  f_bio / one_m_hum;
         f_hum  f_hum  f_hum / one_m_bio -1
    ]
    sec = FT(seconds_per_year)
    br = _to_onebased_vector(FT, base_rates_yr)
    k = FT[
        br[1] / sec,
        br[2] / sec,
        one_m_bio * br[3] / sec,
        one_m_hum * br[4] / sec,
    ]
    u_dpm = r / (one(FT) + r)
    u = FT[u_dpm, one(FT) - u_dpm, zero(FT), zero(FT)]
    return CompartmentalCascade(A, k, u, modifier, [:dpm, :rpm, :bio, :hum])
end

"""
    dalec_2pool_cascade(::Type{FT}; base_rates_yr, humification_fraction, input_fractions,
        seconds_per_year, modifier) where {FT<:Real}

Construct `CARDAMOM` `DALEC.029`'s 2-pool (`litter`, `som`) feed-forward cascade.
"""
function dalec_2pool_cascade(
    ::Type{FT};
    base_rates_yr::AbstractVector{<:Real},
    humification_fraction::Real,
    input_fractions::AbstractVector{<:Real},
    seconds_per_year::Real,
    modifier::Union{AbstractRateModifier,AbstractVector{<:AbstractRateModifier}},
) where {FT<:Real}
    length(base_rates_yr) == 2 && length(input_fractions) == 2 ||
        throw(DimensionMismatch("dalec_2pool_cascade requires 2 pools"))
    h = FT(humification_fraction)
    A = FT[-1 0; h -1]
    sec = FT(seconds_per_year)
    br = _to_onebased_vector(FT, base_rates_yr)
    k = FT[br[1] / sec, br[2] / sec]
    u = _to_onebased_vector(FT, input_fractions)
    return CompartmentalCascade(A, k, u, modifier, [:litter, :som])
end
