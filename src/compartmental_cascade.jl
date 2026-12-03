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
        end
        PFT = primal_float_type(FT)
        tol = sqrt(eps(PFT))
        u_sum = zero(PFT)
        for j in ax
            primal_value(base_rates[j]) > 0 ||
                throw(ArgumentError("base_rates[$j] must be strictly positive"))
            uj = primal_value(input_fractions[j])
            uj >= 0 || throw(ArgumentError("input_fractions[$j] must be nonnegative"))
            u_sum += uj
            col_sum = zero(PFT)
            for i in ax
                aij = primal_value(transfer[i, j])
                if i == j
                    abs(aij + one(PFT)) <= tol ||
                        throw(ArgumentError("diagonal transfer[$j, $j] must equal -1"))
                else
                    aij >= -tol ||
                        throw(ArgumentError("off-diagonal transfer[$i, $j] must be nonnegative"))
                end
                col_sum += aij
            end
            col_sum <= tol ||
                throw(ArgumentError("column $j of transfer has positive sum ($col_sum), violating mass conservation"))
        end
        abs(u_sum - one(PFT)) <= tol ||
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
        iszero(primal_value(model.transfer[i, j])) || return false
    end
    return true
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

"""
    pool_activation_energies(model::AbstractSoilBGCModel, env::SoilEnvironment)

Return effective activation energies [kJ mol⁻¹] per compartment of `model` at `env`, using
exact node energies for `DisorderedKinetics.DKModel` and local Arrhenius tangent
``R T^2 \\partial \\ln k_j / \\partial T`` (`R = 8.314462618e-3 kJ mol⁻¹ K⁻¹`) otherwise.
"""
function pool_activation_energies(model::CompartmentalCascade, env::SoilEnvironment)
    require_same_precision(pool_activation_energies, model, env)
    ax = axes(model.base_rates, 1)
    j0 = first(ax)
    sample = model.base_rates[j0] * _pool_modifier(model.modifier, env, j0)
    T = typeof(sample)
    P = primal_float_type(T)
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
    r_kj = T(P(8314462618) / P(1000000000000))
    rt2 = r_kj * t_s * t_s
    out = similar(model.base_rates, T)
    two_h = h + h
    @inbounds for j in ax
        kp = model.base_rates[j] * _pool_modifier(model.modifier, env_p, j)
        km = model.base_rates[j] * _pool_modifier(model.modifier, env_m, j)
        if primal_value(kp) > 0 && primal_value(km) > 0
            out[j] = rt2 * (log(kp) - log(km)) / two_h
        else
            mod_j = model.modifier isa AbstractRateModifier ? model.modifier : model.modifier[j]
            fp, fm = _thermal_only_rate_pair(mod_j, env_p, env_m)
            if primal_value(fp) > 0 && primal_value(fm) > 0
                out[j] = rt2 * (log(fp) - log(fm)) / two_h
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
    j0 = first(ax)
    sample = model.transfer[j0, j0] * model.base_rates[j0] * _pool_modifier(model.modifier, env, j0)
    T = typeof(sample)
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
    j0 = first(ax)
    sample = model.transfer[j0, j0] * model.base_rates[j0] * _pool_modifier(model.modifier, env, j0) * pools[j0]
    rh = zero(typeof(sample))
    @inbounds for j in ax
        kj = model.base_rates[j] * _pool_modifier(model.modifier, env, j)
        col_sum = zero(eltype(model.transfer))
        for i in ax
            col_sum += model.transfer[i, j]
        end
        rh += (-col_sum) * kj * pools[j]
    end
    return rh
end

"""
    step_soil_carbon!(c_next, model::CompartmentalCascade, c_curr, env::SoilEnvironment,
        litter_flux, dt; depth_factor=one(dt)) -> (c_next, rh_flux)

Overwrite `c_next` with updated soil carbon pools [kgC m⁻²] after timestep `dt` [s]
under `litter_flux` [kgC m⁻² s⁻¹] and optional nonnegative decomposition multiplier
`depth_factor`, returning `(c_next, rh_flux)`.

Per-pool decay uses `decay_fraction(k_j * xi_j * depth_factor, dt)` (`-expm1`) so passive
pools with `k * dt ≪ 1` suffer zero subtractive cancellation in `Float32` and mass balance
`sum(c_next) - sum(c_curr) == (litter_flux - rh_flux) * dt` holds to machine precision.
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
    rh_mass = zero(T)
    @inbounds for i in ax
        c_next[i] = T(c_curr[i] + model.input_fractions[i] * litter_flux * dt)
    end
    @inbounds for j in ax
        rate_j = model.base_rates[j] * _pool_modifier(model.modifier, env, j) * depth_factor
        decayed_j = c_curr[j] * decay_fraction(rate_j, dt)
        col_sum = zero(eltype(model.transfer))
        for i in ax
            aij = model.transfer[i, j]
            c_next[i] = T(c_next[i] + aij * decayed_j)
            col_sum += aij
        end
        rh_mass = T(rh_mass + (-col_sum) * decayed_j)
    end
    return c_next, T(rh_mass / dt)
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
    j0 = first(ax)
    xi0 = _pool_modifier(model.modifier, env, j0)
    T = typeof(c_curr[j0] + model.input_fractions[j0] * litter_flux * dt + model.base_rates[j0] * xi0 * depth_factor)
    c_next = similar(c_curr, T)
    return step_soil_carbon!(c_next, model, c_curr, env, litter_flux, dt; depth_factor)
end

"""
    steady_state_carbon(model::CompartmentalCascade, env::SoilEnvironment, mean_litter_flux)

Solve continuous-time analytical equilibrium ``\\mathbf{C}^* = (-\\mathbf{B}(\\mathrm{env}))^{-1} (\\mathbf{u} \\, \\bar{I})``
[kgC m⁻²] under stationary environment `env` and `mean_litter_flux` [kgC m⁻² s⁻¹].
"""
function steady_state_carbon(
    model::CompartmentalCascade,
    env::SoilEnvironment,
    mean_litter_flux::Real,
)
    require_same_precision(steady_state_carbon, model, env, mean_litter_flux)
    B = Matrix(compartmental_operator(model, env))
    rhs = collect(model.input_fractions .* mean_litter_flux)
    sol = (-B) \ rhs
    out = similar(model.input_fractions, eltype(sol))
    copyto!(out, sol)
    return out
end

"""
    periodic_steady_state_carbon(model::CompartmentalCascade,
        envs::AbstractVector{<:SoilEnvironment}, litter_fluxes::AbstractVector{<:Real}, dt)

Compute the exact discrete Floquet periodic steady-state initial pool vector
``(\\mathbf{I} - \\boldsymbol{\\Phi}_P)^{-1} \\mathbf{b}_P`` across one seasonal or multi-year
forcing cycle `(envs, litter_fluxes)` with step `dt` [s].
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
    j0 = first(ax)
    e0 = first(envs)
    l0 = first(litter_fluxes)
    T = typeof(model.base_rates[j0] * _pool_modifier(model.modifier, e0, j0) * dt + model.input_fractions[j0] * l0 * dt)
    Phi = Matrix{T}(I, n, n)
    b_p = zeros(T, n)
    M_step = Matrix{T}(undef, n, n)
    u_vec = T[model.input_fractions[i] for i in ax]
    A_mat = T[model.transfer[i, j] for i in ax, j in ax]
    k_vec = T[model.base_rates[j] for j in ax]
    pidx = collect(ax)
    for t_idx in eachindex(envs, litter_fluxes)
        env_t = envs[t_idx]
        lit_t = litter_fluxes[t_idx]
        fill!(M_step, zero(T))
        @inbounds for j in 1:n
            xi_j = _pool_modifier(model.modifier, env_t, pidx[j])
            f_j = decay_fraction(k_vec[j] * xi_j, dt)
            M_step[j, j] += one(T)
            for i in 1:n
                M_step[i, j] += A_mat[i, j] * f_j
            end
        end
        Phi = M_step * Phi
        b_p = M_step * b_p .+ u_vec .* (lit_t * dt)
    end
    sol = (Matrix{T}(I, n, n) - Phi) \ b_p
    out = similar(model.input_fractions, eltype(sol))
    copyto!(out, sol)
    return out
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
    B = Matrix(compartmental_operator(model, env))
    u = collect(model.input_fractions)
    z = (-B) \ u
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
    B = Matrix(compartmental_operator(model, env))
    u = collect(model.input_fractions)
    z1 = (-B) \ u
    z2 = (-B) \ z1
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
    B = Matrix(compartmental_operator(model, env))
    u = collect(model.input_fractions)
    z1 = (-B) \ u
    z2 = (-B) \ z1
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
    B = Matrix(compartmental_operator(model, env))
    n = size(B, 1)
    u = collect(model.input_fractions)
    z0 = (-B) \ u
    z_rad = (lambda_decay * Matrix{eltype(B)}(I, n, n) - B) \ u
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
    eftext = FT(0.25) + FT(0.75) * s
    p1co2 = FT(0.17) + FT(0.68) * s
    fps1s3 = FT(0.003) + FT(0.032) * c
    fps1s2 = one(FT) - p1co2 - fps1s3
    fps2s3 = FT(0.003) + FT(0.009) * c
    fps2s1 = one(FT) - FT(0.55) - fps2s3
    fps3s1 = FT(0.45)

    A = FT[
        -1       fps2s1   fps3s1;
         fps1s2 -1        0;
         fps1s3  fps2s3  -1
    ]
    sec = FT(seconds_per_year)
    k = FT[FT(base_rates_yr[1]) * eftext / sec, FT(base_rates_yr[2]) / sec, FT(base_rates_yr[3]) / sec]
    u = FT[FT(input_fractions[1]), FT(input_fractions[2]), FT(input_fractions[3])]
    return CompartmentalCascade(A, k, u, modifier, [:active, :slow, :passive])
end

"""
    rothc_4pool_cascade(::Type{FT}; clay_percent, dpm_rpm_ratio, base_rates_yr,
        seconds_per_year, modifier) where {FT<:Real}

Construct the 4-pool Coleman & Jenkinson (1996) / `JULES` RothC cascade (`dpm`, `rpm`,
`bio`, `hum`) using the clay humification efficiency law
``x = 1.67 (1.85 + 1.60 \\exp(-0.0786 \\cdot \\mathrm{clay\\%}))``.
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
    x = FT(1.67) * (FT(1.85) + FT(1.60) * exp(FT(-0.0786) * cp))
    ret = inv(one(FT) + x)
    f_bio = FT(0.46) * ret
    f_hum = FT(0.54) * ret

    A = FT[
        -1      0      0      0;
         0     -1      0      0;
         f_bio  f_bio -1      f_bio;
         f_hum  f_hum  f_hum -1
    ]
    sec = FT(seconds_per_year)
    k = FT[FT(base_rates_yr[i]) / sec for i in 1:4]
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
    k = FT[FT(base_rates_yr[1]) / sec, FT(base_rates_yr[2]) / sec]
    u = FT[FT(input_fractions[1]), FT(input_fractions[2])]
    return CompartmentalCascade(A, k, u, modifier, [:litter, :som])
end
