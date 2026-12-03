"""
    VerticalSoilColumn(; base, dz, diffusivity, advection=zero(eltype(dz)),
        input_weights=nothing, input_efolding=nothing, mix_mask=nothing,
        depth_efolding=nothing)

Couple `length(dz)` soil layers, each holding a multi-compartment [`AbstractSoilBGCModel`](@ref)
`base` (such as [`CompartmentalCascade`](@ref) or [`DisorderedSoilModel`](@ref)) in areal
carbon units [kgC m⁻²], through conservative finite-volume Fickian bioturbation/cryoturbation
(`diffusivity` [m² s⁻¹]), optional first-order upwind advection (`advection` [m s⁻¹],
positive downward) with zero-flux top and bottom boundaries, and optional Koven et al.
(2013) empirical depth suppression ``r_z(z) = \\exp(-z / z_\\tau)`` (`depth_efolding` [m]).

Every column of [`vertical_transport_matrix`](@ref) sums to exact zero (`sum(V; dims=1) == 0`),
and all off-diagonal entries remain nonnegative for arbitrary cell Péclet numbers.
State matrices have shape `(npools(base), nlayers)` with column `l` holding layer `l`.
"""
struct VerticalSoilColumn{
    FT<:Real,
    M<:AbstractSoilBGCModel,
} <: AbstractSoilBGCModel
    base::M
    dz::Vector{FT}
    zc::Vector{FT}
    input_weights::Vector{FT}
    diffusivity::Vector{FT}
    advection::Vector{FT}
    mix_mask::Vector{Bool}
    depth_efolding::FT
end

function VerticalSoilColumn(;
    base::AbstractSoilBGCModel,
    dz::AbstractVector{<:Real},
    diffusivity::Union{Real,AbstractVector{<:Real}},
    advection::Union{Real,AbstractVector{<:Real}} = zero(eltype(dz)),
    input_weights::Union{Nothing,AbstractVector{<:Real}} = nothing,
    input_efolding::Union{Nothing,Real} = nothing,
    mix_mask::Union{Nothing,AbstractVector{Bool}} = nothing,
    depth_efolding::Union{Nothing,Real} = nothing,
)
    FT_base = model_scalar_type(base)
    base_probe = zero(FT_base)
    require_same_precision(VerticalSoilColumn, base_probe, dz, diffusivity, advection)
    input_weights !== nothing && require_same_precision(VerticalSoilColumn, base_probe, input_weights)
    input_efolding !== nothing && require_same_precision(VerticalSoilColumn, base_probe, input_efolding)
    depth_efolding !== nothing && require_same_precision(VerticalSoilColumn, base_probe, depth_efolding)

    FT_iw = input_weights === nothing ? FT_base : eltype(input_weights)
    FT_ief = input_efolding === nothing ? FT_base : typeof(input_efolding)
    FT_def = depth_efolding === nothing ? FT_base : typeof(depth_efolding)
    FT = promote_type(FT_base, eltype(dz), eltype(diffusivity), eltype(advection), FT_iw, FT_ief, FT_def)
    is_continuous_scalar(FT) ||
        throw(MethodError(VerticalSoilColumn, (base, dz, diffusivity, advection)))

    nl = length(dz)
    nl >= 1 || throw(ArgumentError("VerticalSoilColumn requires at least 1 soil layer"))
    dz_vec = FT[dz[i] for i in eachindex(dz)]
    all(x -> primal_value(x) > 0, dz_vec) ||
        throw(ArgumentError("all layer thicknesses dz must be positive [m]"))
    zi = cumsum(dz_vec)
    half = inv(one(FT) + one(FT))
    zc_vec = FT[zi[l] - half * dz_vec[l] for l in 1:nl]

    d_vec = if diffusivity isa Real
        primal_value(diffusivity) >= 0 || throw(ArgumentError("diffusivity must be nonnegative [m² s⁻¹]"))
        fill(FT(diffusivity), max(nl - 1, 0))
    else
        length(diffusivity) == nl - 1 ||
            throw(DimensionMismatch("interfacial diffusivity vector must have length $(nl - 1)"))
        dv = FT[diffusivity[i] for i in eachindex(diffusivity)]
        all(x -> primal_value(x) >= 0, dv) ||
            throw(ArgumentError("all interfacial diffusivities must be nonnegative"))
        dv
    end

    v_vec = if advection isa Real
        fill(FT(advection), max(nl - 1, 0))
    else
        length(advection) == nl - 1 ||
            throw(DimensionMismatch("interfacial advection vector must have length $(nl - 1)"))
        FT[advection[i] for i in eachindex(advection)]
    end

    w_vec = if input_weights !== nothing
        length(input_weights) == nl ||
            throw(DimensionMismatch("input_weights must have length $nl"))
        wv = FT[input_weights[i] for i in eachindex(input_weights)]
        all(x -> primal_value(x) >= 0, wv) ||
            throw(ArgumentError("input_weights must be nonnegative"))
        s = sum(wv)
        primal_value(s) > 0 || throw(ArgumentError("input_weights sum must be positive"))
        wv ./ s
    elseif input_efolding !== nothing
        primal_value(input_efolding) > 0 ||
            throw(ArgumentError("input_efolding must be positive [m]"))
        ef = FT(input_efolding)
        wv = Vector{FT}(undef, nl)
        for l in 1:nl
            z_top = l == 1 ? zero(FT) : zi[l - 1]
            wv[l] = exp(-z_top / ef) - exp(-zi[l] / ef)
        end
        wv ./ sum(wv)
    else
        throw(ArgumentError("provide either input_weights or input_efolding"))
    end

    z_tau = if depth_efolding === nothing
        FT(primal_float_type(FT)(Inf))
    else
        primal_value(depth_efolding) > 0 ||
            throw(ArgumentError("depth_efolding must be positive [m]"))
        FT(depth_efolding)
    end

    nb = npools(base)
    mask = mix_mask === nothing ? fill(true, nb) : collect(mix_mask)
    length(mask) == nb ||
        throw(DimensionMismatch("mix_mask must have length $nb"))

    return VerticalSoilColumn{FT,typeof(base)}(
        base, dz_vec, zc_vec, w_vec, d_vec, v_vec, mask, z_tau,
    )
end

@inline model_scalar_type(::VerticalSoilColumn{FT}) where {FT} = FT

"""
    nlayers(col::VerticalSoilColumn)

Return the number of vertical soil layers in `col`.
"""
@inline nlayers(col::VerticalSoilColumn) = length(col.dz)

@inline _layer_depth_scale(col::VerticalSoilColumn, ::Type{T}, l::Int) where {T<:Real} =
    isinf(primal_value(col.depth_efolding)) ? one(T) : exp(-T(col.zc[l]) / T(col.depth_efolding))

"""
    layer_depth_factors(col::VerticalSoilColumn)

Return the `nlayers(col)` vector of Koven depth-suppression factors
``r_z(z_l) = \\exp(-z_l / z_\\tau)`` (`1` in every layer when `depth_efolding` is `Inf`).
"""
function layer_depth_factors(col::VerticalSoilColumn{FT}) where {FT}
    nl = nlayers(col)
    return FT[_layer_depth_scale(col, FT, l) for l in 1:nl]
end

"""
    surface_and_root_input_weights(dz::AbstractVector{<:Real};
        root_fraction=..., root_efolding=...)

Compute normalized per-layer carbon input weights combining an aboveground surface-flux
fraction `1 - root_fraction` entering the top layer with an exponentially decaying root
input `exp(-z / root_efolding)` integrated over each layer (Jacobs, Geyman, & Frankenberg
2026 PNAS). Preserves custom axes on `dz`.
"""
function surface_and_root_input_weights(
    dz::AbstractVector{<:Real};
    root_fraction::Real = oftype(primal_value(first(dz)), 1) / oftype(primal_value(first(dz)), 4),
    root_efolding::Real = oftype(primal_value(first(dz)), 1) / oftype(primal_value(first(dz)), 4),
)
    require_same_precision(surface_and_root_input_weights, dz, root_fraction, root_efolding)
    isempty(dz) && throw(ArgumentError("dz must be non-empty"))
    all(x -> primal_value(x) > 0, dz) || throw(ArgumentError("all layer thicknesses dz must be positive [m]"))
    0 <= primal_value(root_fraction) <= 1 ||
        throw(ArgumentError("root_fraction must lie in [0, 1]"))
    primal_value(root_efolding) > 0 ||
        throw(ArgumentError("root_efolding must be positive [m]"))

    T = promote_type(eltype(dz), typeof(root_fraction), typeof(root_efolding))
    rf = T(root_fraction)
    ef = T(root_efolding)
    root_w = similar(dz, T)
    z_top = zero(T)
    root_sum = zero(T)
    for i in eachindex(dz)
        z_bot = z_top + T(dz[i])
        rw = exp(-z_top / ef) - exp(-z_bot / ef)
        root_w[i] = rw
        root_sum += rw
        z_top = z_bot
    end
    out = similar(dz, T)
    i_first = firstindex(dz)
    for i in eachindex(dz)
        surf_i = i == i_first ? (one(T) - rf) : zero(T)
        out[i] = surf_i + rf * (root_w[i] / root_sum)
    end
    s_tot = sum(out)
    for i in eachindex(out)
        out[i] = out[i] / s_tot
    end
    return out
end

"""
    column_peclet_numbers(col::VerticalSoilColumn; advection_scale=one(eltype(col.dz)))

Compute the `nlayers(col) - 1` interfacial cell Péclet numbers
``|s_v v_l| (z_{l+1} - z_l) / D_l`` across interior layer interfaces.
"""
function column_peclet_numbers(
    col::VerticalSoilColumn{FT};
    advection_scale::Real = one(FT),
) where {FT}
    require_same_precision(column_peclet_numbers, zero(FT), advection_scale)
    nl = nlayers(col)
    T = promote_type(FT, typeof(advection_scale))
    P = primal_float_type(T)
    out = Vector{T}(undef, max(nl - 1, 0))
    @inbounds for l in 1:(nl - 1)
        v_abs = abs(T(advection_scale) * T(col.advection[l]))
        d_l = T(col.diffusivity[l])
        dz_gap = T(col.zc[l + 1] - col.zc[l])
        if iszero(primal_value(d_l))
            out[l] = iszero(primal_value(v_abs)) ? zero(T) : T(P(Inf))
        else
            out[l] = (v_abs * dz_gap) / d_l
        end
    end
    return out
end

"""
    vertical_transport_matrix(col::VerticalSoilColumn; advection_scale=one(eltype(col.dz)))

Assemble the ``(n_p n_l) \\times (n_p n_l)`` conservative vertical mixing and upwind
advection matrix ``\\mathbf{V}`` [s⁻¹] in layer-major ordering `(pool, layer)`.
"""
function vertical_transport_matrix(
    col::VerticalSoilColumn{FT};
    advection_scale::Real = one(FT),
) where {FT}
    require_same_precision(vertical_transport_matrix, zero(FT), advection_scale)
    nb = npools(col.base)
    nl = nlayers(col)
    T = promote_type(FT, typeof(advection_scale))
    V = zeros(T, nb * nl, nb * nl)
    s_v = T(advection_scale)
    @inbounds for l in 1:(nl - 1)
        dz_gap = T(col.zc[l + 1] - col.zc[l])
        g = T(col.diffusivity[l]) / dz_gap
        v_face = s_v * T(col.advection[l])
        v_down = primal_max(v_face, zero(T))
        v_up = primal_max(-v_face, zero(T))
        r_down = (g + v_down) / T(col.dz[l])
        r_up = (g + v_up) / T(col.dz[l + 1])
        for p in 1:nb
            col.mix_mask[p] || continue
            i_l = (l - 1) * nb + p
            i_lp1 = l * nb + p
            V[i_l, i_l] -= r_down
            V[i_lp1, i_l] += r_down
            V[i_lp1, i_lp1] -= r_up
            V[i_l, i_lp1] += r_up
        end
    end
    return V
end

"""
    column_operator(col::VerticalSoilColumn, layer_envs::AbstractVector{<:SoilEnvironment};
        advection_scale=one(eltype(col.dz)))

Assemble the full ``(n_p n_l) \\times (n_p n_l)`` coupled decomposition-plus-transport
matrix ``\\mathrm{blockdiag}(r_z(z_1)\\mathbf{B}_1, \\dots, r_z(z_{n_l})\\mathbf{B}_{n_l}) + \\mathbf{V}`` [s⁻¹].
"""
function column_operator(
    col::VerticalSoilColumn{FT},
    layer_envs::AbstractVector{<:SoilEnvironment};
    advection_scale::Real = one(FT),
) where {FT}
    require_same_precision(column_operator, zero(FT), layer_envs, advection_scale)
    nl = nlayers(col)
    length(layer_envs) == nl ||
        throw(DimensionMismatch("layer_envs must have length $nl"))
    nb = npools(col.base)
    B1 = compartmental_operator(col.base, first(layer_envs))
    V = vertical_transport_matrix(col; advection_scale)
    T = promote_type(eltype(B1), eltype(V))
    M = T.(V)
    env_idx = collect(eachindex(layer_envs))
    @inbounds for l in 1:nl
        rz_l = _layer_depth_scale(col, T, l)
        Bl = compartmental_operator(col.base, layer_envs[env_idx[l]])
        offset = (l - 1) * nb
        if Bl isa Diagonal
            d = Bl.diag
            d_idx = collect(eachindex(d))
            for p in 1:nb
                M[offset + p, offset + p] += rz_l * d[d_idx[p]]
            end
        else
            b_ax1 = collect(axes(Bl, 1))
            b_ax2 = collect(axes(Bl, 2))
            for j in 1:nb, i in 1:nb
                M[offset + i, offset + j] += rz_l * Bl[b_ax1[i], b_ax2[j]]
            end
        end
    end
    return M
end

"""
    layer_respirations(col::VerticalSoilColumn, c_mat::AbstractMatrix{<:Real},
        layer_envs::AbstractVector{<:SoilEnvironment})

Compute per-layer instantaneous heterotrophic respiration fluxes [kgC m⁻² s⁻¹] across
`c_mat` (`(npools, nlayers)` [kgC m⁻²]), preserving the layer axis `axes(c_mat, 2)`.
"""
function layer_respirations(
    col::VerticalSoilColumn{FT},
    c_mat::AbstractMatrix{<:Real},
    layer_envs::AbstractVector{<:SoilEnvironment},
) where {FT}
    require_same_precision(layer_respirations, zero(FT), c_mat, layer_envs)
    nb = npools(col.base)
    nl = nlayers(col)
    size(c_mat) == (nb, nl) ||
        throw(DimensionMismatch("c_mat must have size ($nb, $nl)"))
    length(layer_envs) == nl ||
        throw(DimensionMismatch("layer_envs must have length $nl"))

    u_ref = pool_input_fractions(col.base)
    r_idx = collect(axes(c_mat, 1))
    c_idx = collect(axes(c_mat, 2))
    u_idx = collect(eachindex(u_ref))
    env_idx = collect(eachindex(layer_envs))

    buf1 = similar(u_ref, eltype(c_mat))
    @inbounds for p in 1:nb
        buf1[u_idx[p]] = c_mat[r_idx[p], c_idx[1]]
    end
    r1 = soil_respiration(col.base, buf1, layer_envs[env_idx[1]])
    T = promote_type(FT, typeof(r1))
    out = similar(c_mat, T, (axes(c_mat, 2),))
    out[c_idx[1]] = _layer_depth_scale(col, T, 1) * T(r1)
    for l in 2:nl
        @inbounds for p in 1:nb
            buf1[u_idx[p]] = c_mat[r_idx[p], c_idx[l]]
        end
        rl = soil_respiration(col.base, buf1, layer_envs[env_idx[l]])
        out[c_idx[l]] = _layer_depth_scale(col, T, l) * T(rl)
    end
    return out
end

"""
    soil_respiration(col::VerticalSoilColumn, c_mat::AbstractMatrix{<:Real},
        layer_envs::AbstractVector{<:SoilEnvironment})

Compute column-integrated instantaneous heterotrophic respiration [kgC m⁻² s⁻¹] across
all layers of `col`.
"""
function soil_respiration(
    col::VerticalSoilColumn{FT},
    c_mat::AbstractMatrix{<:Real},
    layer_envs::AbstractVector{<:SoilEnvironment},
) where {FT}
    require_same_precision(soil_respiration, zero(FT), c_mat, layer_envs)
    return sum(layer_respirations(col, c_mat, layer_envs))
end

function _build_pool_tridiagonal!(
    dl::Vector{T},
    d::Vector{T},
    du::Vector{T},
    col::VerticalSoilColumn,
    k_layer::AbstractVector{T},
    p::Int,
    s_v::T,
) where {T<:Real}
    nl = nlayers(col)
    @inbounds for l in 1:nl
        d[l] = k_layer[l]
    end
    if nl > 1
        if col.mix_mask[p]
            @inbounds for l in 1:(nl - 1)
                dz_gap = T(col.zc[l + 1] - col.zc[l])
                g = T(col.diffusivity[l]) / dz_gap
                v_face = s_v * T(col.advection[l])
                v_down = primal_max(v_face, zero(T))
                v_up = primal_max(-v_face, zero(T))
                r_down = (g + v_down) / T(col.dz[l])
                r_up = (g + v_up) / T(col.dz[l + 1])
                d[l] += r_down
                dl[l] = -r_down
                d[l + 1] += r_up
                du[l] = -r_up
            end
        else
            fill!(dl, zero(T))
            fill!(du, zero(T))
        end
    end
    return Tridiagonal(dl, d, du)
end

"""
    steady_state_column(col::VerticalSoilColumn, layer_envs::AbstractVector{<:SoilEnvironment},
        total_litter_flux::Real; advection_scale=one(eltype(col.dz)))

Solve equilibrium layer carbon matrix `(npools, nlayers)` [kgC m⁻²] for `col` under
stationary `layer_envs` and column-integrated `total_litter_flux` [kgC m⁻² s⁻¹].
Uses decoupled `O(n_p n_l)` tridiagonal solves when `is_diagonal_pool_model(col.base)`.
"""
function steady_state_column(
    col::VerticalSoilColumn{FT},
    layer_envs::AbstractVector{<:SoilEnvironment},
    total_litter_flux::Real;
    advection_scale::Real = one(FT),
) where {FT}
    require_same_precision(steady_state_column, zero(FT), layer_envs, total_litter_flux, advection_scale)
    nl = nlayers(col)
    length(layer_envs) == nl ||
        throw(DimensionMismatch("layer_envs must have length $nl"))
    nb = npools(col.base)
    u_raw = pool_input_fractions(col.base)
    u_base = [u_raw[i] for i in eachindex(u_raw)]

    if is_diagonal_pool_model(col.base)
        B1 = compartmental_operator(col.base, first(layer_envs))
        T = promote_type(FT, eltype(B1), typeof(total_litter_flux), typeof(advection_scale))
        k_mat = Matrix{T}(undef, nb, nl)
        env_idx = collect(eachindex(layer_envs))
        for l in 1:nl
            rz_l = _layer_depth_scale(col, T, l)
            Bl = compartmental_operator(col.base, layer_envs[env_idx[l]])
            if Bl isa Diagonal
                d_vec = Bl.diag
                d_idx = collect(eachindex(d_vec))
                @inbounds for p in 1:nb
                    k_mat[p, l] = -rz_l * T(d_vec[d_idx[p]])
                end
            else
                ax = collect(axes(Bl, 1))
                @inbounds for p in 1:nb
                    k_mat[p, l] = -rz_l * T(Bl[ax[p], ax[p]])
                end
            end
        end
        out = Matrix{T}(undef, nb, nl)
        s_v = T(advection_scale)
        dl = Vector{T}(undef, max(nl - 1, 0))
        d = Vector{T}(undef, nl)
        du = Vector{T}(undef, max(nl - 1, 0))
        rhs_p = Vector{T}(undef, nl)
        k_l = Vector{T}(undef, nl)
        for p in 1:nb
            @inbounds for l in 1:nl
                k_l[l] = k_mat[p, l]
                rhs_p[l] = T(total_litter_flux) * T(col.input_weights[l]) * T(u_base[p])
            end
            sol_p = if all(x -> iszero(primal_value(x)), rhs_p)
                zeros(T, nl)
            elseif nl == 1
                T[rhs_p[1] / k_l[1]]
            else
                _build_pool_tridiagonal!(dl, d, du, col, k_l, p, s_v) \ rhs_p
            end
            @inbounds for l in 1:nl
                out[p, l] = sol_p[l]
            end
        end
        return out
    end

    M = column_operator(col, layer_envs; advection_scale)
    T = promote_type(eltype(M), typeof(total_litter_flux))
    rhs = Vector{T}(undef, nb * nl)
    @inbounds for l in 1:nl, p in 1:nb
        rhs[(l - 1) * nb + p] = T(total_litter_flux) * T(col.input_weights[l]) * T(u_base[p])
    end
    all(x -> iszero(primal_value(x)), rhs) && return zeros(T, nb, nl)
    sol = (-M) \ rhs
    return reshape(sol, nb, nl)
end

"""
    step_soil_column!(c_next::AbstractMatrix, col::VerticalSoilColumn, c_curr::AbstractMatrix,
        layer_envs::AbstractVector{<:SoilEnvironment}, total_litter_flux::Real, dt::Real;
        advection_scale=one(eltype(col.dz))) -> (c_next, rh_total)

Advance areal carbon matrix `c_curr` (`(npools, nlayers)` [kgC m⁻²]) over `dt` [s]
using operator splitting: exact per-layer decomposition followed by unconditionally
stable backward-Euler tridiagonal vertical transport, returning `(c_next, rh_total)`.
"""
function step_soil_column!(
    c_next::AbstractMatrix{T},
    col::VerticalSoilColumn{FT},
    c_curr::AbstractMatrix{<:Real},
    layer_envs::AbstractVector{<:SoilEnvironment},
    total_litter_flux::Real,
    dt::Real;
    advection_scale::Real = one(FT),
) where {T<:Real,FT}
    require_same_precision(step_soil_column!, c_next, zero(FT), c_curr, layer_envs, total_litter_flux, dt, advection_scale)
    primal_value(dt) > 0 || throw(ArgumentError("dt must be positive"))
    nb = npools(col.base)
    nl = nlayers(col)
    size(c_next) == (nb, nl) && size(c_curr) == (nb, nl) ||
        throw(DimensionMismatch("c_next and c_curr must have size ($nb, $nl)"))
    length(layer_envs) == nl ||
        throw(DimensionMismatch("layer_envs must have length $nl"))

    rh_total = zero(T)
    env_idx = collect(eachindex(layer_envs))
    r_ax = axes(c_next, 1)
    c_ax = axes(c_next, 2)
    cr_ax = axes(c_curr, 1)
    cc_ax = axes(c_curr, 2)
    u_ref = pool_input_fractions(col.base)
    tmp_curr = similar(u_ref, T)
    tmp_next = similar(u_ref, T)
    r_idx = collect(r_ax)
    c_idx = collect(c_ax)
    cr_idx = collect(cr_ax)
    cc_idx = collect(cc_ax)
    b_idx = collect(eachindex(u_ref))

    for l in 1:nl
        @inbounds for p in 1:nb
            tmp_curr[b_idx[p]] = T(c_curr[cr_idx[p], cc_idx[l]])
        end
        lit_l = total_litter_flux * col.input_weights[l]
        rz_l = _layer_depth_scale(col, T, l)
        _, rh_l = step_soil_carbon!(
            tmp_next, col.base, tmp_curr, layer_envs[env_idx[l]], lit_l, dt;
            depth_factor = rz_l,
        )
        rh_total = T(rh_total + rh_l)
        @inbounds for p in 1:nb
            c_next[r_idx[p], c_idx[l]] = tmp_next[b_idx[p]]
        end
    end

    if nl > 1
        dl = Vector{T}(undef, nl - 1)
        d = Vector{T}(undef, nl)
        du = Vector{T}(undef, nl - 1)
        rhs = Vector{T}(undef, nl)
        s_v = T(advection_scale)
        for p in 1:nb
            col.mix_mask[p] || continue
            fill!(d, one(T))
            @inbounds for l in 1:(nl - 1)
                dz_gap = T(col.zc[l + 1] - col.zc[l])
                g = T(col.diffusivity[l]) / dz_gap
                v_face = s_v * T(col.advection[l])
                v_down = primal_max(v_face, zero(T))
                v_up = primal_max(-v_face, zero(T))
                r_down = T((g + v_down) / T(col.dz[l]) * dt)
                r_up = T((g + v_up) / T(col.dz[l + 1]) * dt)
                d[l] += r_down
                dl[l] = -r_down
                d[l + 1] += r_up
                du[l] = -r_up
            end
            @inbounds for l in 1:nl
                rhs[l] = c_next[r_idx[p], c_idx[l]]
            end
            sol_p = Tridiagonal(dl, d, du) \ rhs
            @inbounds for l in 1:nl
                c_next[r_idx[p], c_idx[l]] = sol_p[l]
            end
        end
    end

    return c_next, rh_total
end

"""
    step_soil_column(col::VerticalSoilColumn, c_curr::AbstractMatrix,
        layer_envs::AbstractVector{<:SoilEnvironment}, total_litter_flux::Real, dt::Real;
        advection_scale=one(eltype(col.dz))) -> (c_next, rh_total)

Non-mutating companion to [`step_soil_column!`](@ref) preserving the axes of `c_curr`.
"""
function step_soil_column(
    col::VerticalSoilColumn{FT},
    c_curr::AbstractMatrix{<:Real},
    layer_envs::AbstractVector{<:SoilEnvironment},
    total_litter_flux::Real,
    dt::Real;
    advection_scale::Real = one(FT),
) where {FT}
    require_same_precision(step_soil_column, zero(FT), c_curr, layer_envs, total_litter_flux, dt, advection_scale)
    B1 = compartmental_operator(col.base, first(layer_envs))
    T = promote_type(model_scalar_type(col), eltype(B1), eltype(c_curr), typeof(total_litter_flux), typeof(dt), typeof(advection_scale))
    c_next = similar(c_curr, T)
    return step_soil_column!(c_next, col, c_curr, layer_envs, total_litter_flux, dt; advection_scale)
end

@inline function _phi1_decay(k::Real, dt::Real)
    x = k * dt
    T = typeof(x)
    P = primal_float_type(T)
    if abs(primal_value(x)) <= cbrt(eps(P))
        c1 = inv(T(P(2)))
        c2 = inv(T(P(6)))
        c3 = inv(T(P(24)))
        return one(T) - x * (c1 - x * (c2 - x * c3))
    end
    return decay_fraction(k, dt) / x
end

function _expm_integral_action(
    B::AbstractMatrix{T},
    w::AbstractVector{T},
    dt::T,
) where {T<:Real}
    n = size(B, 1)
    P = primal_float_type(T)
    norm1 = zero(P)
    @inbounds for j in 1:n
        cs = zero(P)
        for i in 1:n
            cs += abs(primal_value(B[i, j]) * primal_value(dt))
        end
        cs > norm1 && (norm1 = cs)
    end
    s = norm1 <= P(1) / P(2) ? 0 : max(0, ceil(Int, log2(norm1 * P(2))))
    scale = inv(P(2) ^ s)
    h = dt * T(scale)
    A = B .* h
    b = w .* h

    n_terms = P === Float32 ? 12 : (P === Float64 ? 18 : 36)
    P_mat = Matrix{T}(I, n, n)
    A_pow = Matrix{T}(I, n, n)
    d_vec = copy(b)
    ab_pow = copy(b)
    for k in 1:n_terms
        A_pow = (A_pow * A) ./ T(P(k))
        P_mat .+= A_pow
        ab_pow = (A * ab_pow) ./ T(P(k + 1))
        d_vec .+= ab_pow
    end

    for _ in 1:s
        d_vec = d_vec .+ P_mat * d_vec
        P_mat = P_mat * P_mat
    end
    return d_vec
end

"""
    exact_step_soil_column(col::VerticalSoilColumn, c_curr::AbstractMatrix,
        layer_envs::AbstractVector{<:SoilEnvironment}, total_litter_flux::Real, dt::Real;
        advection_scale=one(eltype(col.dz))) -> (c_next, rh_mean_flux)

Propagate the coupled continuous-time column ODE
``\\mathrm{d}\\mathbf{c}/\\mathrm{d}t = \\mathbf{B}\\mathbf{c} + \\mathbf{j}`` exactly over
arbitrary `dt` [s] (`1 s` to `10⁵ yr`) without operator-splitting error via scaling-and-squaring
evaluation of ``\\Delta\\mathbf{c} = \\int_0^{\\Delta t} e^{\\mathbf{B}\\tau}(\\mathbf{B}\\mathbf{c}_0 + \\mathbf{j})\\,\\mathrm{d}\\tau``
(Jacobs, Geyman, & Frankenberg 2026 PNAS, Eq. 12). Exploits `n_p` independent `n_l × n_l`
blocks when `is_diagonal_pool_model(col.base)`.
"""
function exact_step_soil_column(
    col::VerticalSoilColumn{FT},
    c_curr::AbstractMatrix{<:Real},
    layer_envs::AbstractVector{<:SoilEnvironment},
    total_litter_flux::Real,
    dt::Real;
    advection_scale::Real = one(FT),
) where {FT}
    require_same_precision(exact_step_soil_column, zero(FT), c_curr, layer_envs, total_litter_flux, dt, advection_scale)
    primal_value(dt) > 0 || throw(ArgumentError("dt must be positive"))
    nb = npools(col.base)
    nl = nlayers(col)
    size(c_curr) == (nb, nl) ||
        throw(DimensionMismatch("c_curr must have size ($nb, $nl)"))
    length(layer_envs) == nl ||
        throw(DimensionMismatch("layer_envs must have length $nl"))

    B1 = compartmental_operator(col.base, first(layer_envs))
    T = promote_type(FT, eltype(B1), eltype(c_curr), typeof(total_litter_flux), typeof(dt), typeof(advection_scale))
    c_next = similar(c_curr, T)
    r_idx = collect(axes(c_curr, 1))
    c_idx = collect(axes(c_curr, 2))
    nr_idx = collect(axes(c_next, 1))
    nc_idx = collect(axes(c_next, 2))

    u_raw = pool_input_fractions(col.base)
    u_base = T[u_raw[i] for i in eachindex(u_raw)]
    dt_t = T(dt)
    lit_t = T(total_litter_flux)
    s_v = T(advection_scale)
    dc_total = zero(T)

    if is_diagonal_pool_model(col.base)
        k_mat = Matrix{T}(undef, nb, nl)
        env_idx = collect(eachindex(layer_envs))
        for l in 1:nl
            rz_l = _layer_depth_scale(col, T, l)
            Bl = compartmental_operator(col.base, layer_envs[env_idx[l]])
            if Bl isa Diagonal
                dv = Bl.diag
                d_idx = collect(eachindex(dv))
                @inbounds for p in 1:nb
                    k_mat[p, l] = -rz_l * T(dv[d_idx[p]])
                end
            else
                ax = collect(axes(Bl, 1))
                @inbounds for p in 1:nb
                    k_mat[p, l] = -rz_l * T(Bl[ax[p], ax[p]])
                end
            end
        end
        dl = Vector{T}(undef, max(nl - 1, 0))
        d = Vector{T}(undef, nl)
        du = Vector{T}(undef, max(nl - 1, 0))
        k_l = Vector{T}(undef, nl)
        c0_p = Vector{T}(undef, nl)
        j_p = Vector{T}(undef, nl)
        for p in 1:nb
            @inbounds for l in 1:nl
                k_l[l] = k_mat[p, l]
                c0_p[l] = T(c_curr[r_idx[p], c_idx[l]])
                j_p[l] = lit_t * T(col.input_weights[l]) * u_base[p]
            end
            if nl == 1
                dc_1 = (j_p[1] - k_l[1] * c0_p[1]) * dt_t * _phi1_decay(k_l[1], dt_t)
                c_next[nr_idx[p], nc_idx[1]] = c0_p[1] + dc_1
                dc_total += dc_1
            else
                neg_Bp = Matrix(_build_pool_tridiagonal!(dl, d, du, col, k_l, p, s_v))
                Bp = .-neg_Bp
                w_p = Bp * c0_p .+ j_p
                dc_p = _expm_integral_action(Bp, w_p, dt_t)
                @inbounds for l in 1:nl
                    c_next[nr_idx[p], nc_idx[l]] = c0_p[l] + dc_p[l]
                    dc_total += dc_p[l]
                end
            end
        end
        rh_mean = lit_t - dc_total / dt_t
        return c_next, rh_mean
    end

    M = T.(column_operator(col, layer_envs; advection_scale))
    c0_vec = Vector{T}(undef, nb * nl)
    j_vec = Vector{T}(undef, nb * nl)
    @inbounds for l in 1:nl, p in 1:nb
        idx = (l - 1) * nb + p
        c0_vec[idx] = T(c_curr[r_idx[p], c_idx[l]])
        j_vec[idx] = lit_t * T(col.input_weights[l]) * u_base[p]
    end
    w_vec = M * c0_vec .+ j_vec
    dc_vec = _expm_integral_action(M, w_vec, dt_t)
    @inbounds for l in 1:nl, p in 1:nb
        idx = (l - 1) * nb + p
        c_next[nr_idx[p], nc_idx[l]] = c0_vec[idx] + dc_vec[idx]
        dc_total += dc_vec[idx]
    end
    rh_mean = lit_t - dc_total / dt_t
    return c_next, rh_mean
end

"""
    periodic_steady_state_column(col::VerticalSoilColumn,
        layer_envs_cycle::AbstractMatrix{<:SoilEnvironment},
        litter_fluxes::AbstractVector{<:Real},
        dts::Union{Real,AbstractVector{<:Real}};
        advection_scales=nothing)

Compute the discrete Floquet periodic steady-state initial carbon matrix `(npools, nlayers)`
[kgC m⁻²] of [`step_soil_column!`](@ref) over one forcing cycle `(layer_envs_cycle, litter_fluxes, dts)`,
where `size(layer_envs_cycle) == (nlayers(col), length(litter_fluxes))`.
When `is_diagonal_pool_model(col.base)`, all `npools` monodromy blocks are assembled
simultaneously in `nlayers(col)` cycle sweeps (`O(n_p n_l^2)` instead of `O(n_p^2 n_l^2)`).
"""
function periodic_steady_state_column(
    col::VerticalSoilColumn{FT},
    layer_envs_cycle::AbstractMatrix{<:SoilEnvironment},
    litter_fluxes::AbstractVector{<:Real},
    dts::Union{Real,AbstractVector{<:Real}};
    advection_scales::Union{Nothing,AbstractVector{<:Real}} = nothing,
) where {FT}
    require_same_precision(periodic_steady_state_column, zero(FT), layer_envs_cycle, litter_fluxes, dts)
    advection_scales !== nothing && require_same_precision(periodic_steady_state_column, zero(FT), advection_scales)

    nl = nlayers(col)
    n_steps = length(litter_fluxes)
    n_steps >= 1 || throw(ArgumentError("litter_fluxes must be non-empty"))
    size(layer_envs_cycle) == (nl, n_steps) ||
        throw(DimensionMismatch("layer_envs_cycle must have size ($nl, $n_steps)"))
    if dts isa Real
        primal_value(dts) > 0 || throw(ArgumentError("dts must be positive"))
    else
        length(dts) == n_steps || throw(DimensionMismatch("dts must have length $n_steps"))
        all(x -> primal_value(x) > 0, dts) || throw(ArgumentError("all dts must be positive"))
    end
    if advection_scales !== nothing
        length(advection_scales) == n_steps ||
            throw(DimensionMismatch("advection_scales must have length $n_steps"))
    end

    nb = npools(col.base)
    r_ax = collect(axes(layer_envs_cycle, 1))
    c_ax = collect(axes(layer_envs_cycle, 2))
    lit_idx = collect(eachindex(litter_fluxes))
    dt_idx = dts isa Real ? Int[] : collect(eachindex(dts))
    adv_idx = advection_scales === nothing ? Int[] : collect(eachindex(advection_scales))

    env_first = [layer_envs_cycle[r_ax[l], c_ax[1]] for l in 1:nl]
    B1 = compartmental_operator(col.base, first(env_first))
    dt1 = dts isa Real ? dts : dts[dt_idx[1]]
    adv1 = advection_scales === nothing ? one(FT) : advection_scales[adv_idx[1]]
    T = promote_type(FT, eltype(B1), eltype(litter_fluxes), typeof(dt1), typeof(adv1))

    env_step = Vector{eltype(layer_envs_cycle)}(undef, nl)
    b_p = zeros(T, nb, nl)
    buf = Matrix{T}(undef, nb, nl)
    for k in 1:n_steps
        @inbounds for l in 1:nl
            env_step[l] = layer_envs_cycle[r_ax[l], c_ax[k]]
        end
        dt_k = dts isa Real ? T(dts) : T(dts[dt_idx[k]])
        sv_k = advection_scales === nothing ? one(T) : T(advection_scales[adv_idx[k]])
        step_soil_column!(buf, col, b_p, env_step, litter_fluxes[lit_idx[k]], dt_k; advection_scale = sv_k)
        copyto!(b_p, buf)
    end
    all(x -> iszero(primal_value(x)), b_p) && return b_p

    if is_diagonal_pool_model(col.base)
        phi_blocks = Array{T,3}(undef, nb, nl, nl)
        probe = zeros(T, nb, nl)
        for j in 1:nl
            fill!(probe, zero(T))
            @inbounds for p in 1:nb
                probe[p, j] = one(T)
            end
            for k in 1:n_steps
                @inbounds for l in 1:nl
                    env_step[l] = layer_envs_cycle[r_ax[l], c_ax[k]]
                end
                dt_k = dts isa Real ? T(dts) : T(dts[dt_idx[k]])
                sv_k = advection_scales === nothing ? one(T) : T(advection_scales[adv_idx[k]])
                step_soil_column!(buf, col, probe, env_step, zero(T), dt_k; advection_scale = sv_k)
                copyto!(probe, buf)
            end
            @inbounds for i in 1:nl, p in 1:nb
                phi_blocks[p, i, j] = probe[p, i]
            end
        end
        out = Matrix{T}(undef, nb, nl)
        eye_nl = Matrix{T}(I, nl, nl)
        phi_p = Matrix{T}(undef, nl, nl)
        rhs_p = Vector{T}(undef, nl)
        for p in 1:nb
            @inbounds for j in 1:nl, i in 1:nl
                phi_p[i, j] = phi_blocks[p, i, j]
            end
            @inbounds for i in 1:nl
                rhs_p[i] = b_p[p, i]
            end
            sol_p = (eye_nl - phi_p) \ rhs_p
            @inbounds for i in 1:nl
                out[p, i] = sol_p[i]
            end
        end
        return out
    end

    n_tot = nb * nl
    Phi = Matrix{T}(undef, n_tot, n_tot)
    probe = zeros(T, nb, nl)
    for l_src in 1:nl, p_src in 1:nb
        col_j = (l_src - 1) * nb + p_src
        fill!(probe, zero(T))
        probe[p_src, l_src] = one(T)
        for k in 1:n_steps
            @inbounds for l in 1:nl
                env_step[l] = layer_envs_cycle[r_ax[l], c_ax[k]]
            end
            dt_k = dts isa Real ? T(dts) : T(dts[dt_idx[k]])
            sv_k = advection_scales === nothing ? one(T) : T(advection_scales[adv_idx[k]])
            step_soil_column!(buf, col, probe, env_step, zero(T), dt_k; advection_scale = sv_k)
            copyto!(probe, buf)
        end
        @inbounds for l_dst in 1:nl, p_dst in 1:nb
            Phi[(l_dst - 1) * nb + p_dst, col_j] = probe[p_dst, l_dst]
        end
    end
    sol = (Matrix{T}(I, n_tot, n_tot) - Phi) \ vec(b_p)
    return reshape(sol, nb, nl)
end

function _interval_overlap_weights(dz::Vector{FT}, z_lo::T, z_hi::T) where {FT,T}
    nl = length(dz)
    w = Vector{T}(undef, nl)
    z_top = zero(T)
    @inbounds for l in 1:nl
        dz_l = T(dz[l])
        z_bot = z_top + dz_l
        ov = primal_max(zero(T), primal_min(z_bot, z_hi) - primal_max(z_top, z_lo))
        w[l] = ov / dz_l
        z_top = z_bot
    end
    return w
end

"""
    column_profile_diagnostics(col::VerticalSoilColumn, layer_envs_or_cycle,
        mean_litter_flux::Real; dts=nothing, advection_scales=nothing,
        lambda_decay=..., seconds_per_unit=one(eltype(col.dz)))

Compute steady-state 1D vertical profiles and column-integrated carbon, respiration,
mean-age, radiocarbon (`Δ¹⁴C` of both bulk stock and respired `CO₂`), and surviving
activation-energy (`Ē_a`) diagnostics for `col` under stationary `layer_envs::AbstractVector`
or cycle-averaged `layer_envs_cycle::AbstractMatrix` (`(nlayers, nsteps)`, matching Jacobs,
Geyman, & Frankenberg 2026 PNAS Eq. 13).
"""
function column_profile_diagnostics(
    col::VerticalSoilColumn{FT},
    layer_envs::AbstractVector{<:SoilEnvironment},
    mean_litter_flux::Real;
    advection_scale::Real = one(FT),
    lambda_decay::Real = (oftype(primal_value(FT(1)), 12096809) / oftype(primal_value(FT(1)), 100000000000)) /
                         oftype(primal_value(FT(1)), 31557600),
    seconds_per_unit::Real = one(FT),
) where {FT}
    nl = nlayers(col)
    length(layer_envs) == nl ||
        throw(DimensionMismatch("layer_envs must have length $nl"))
    mat_envs = reshape([layer_envs[i] for i in eachindex(layer_envs)], nl, 1)
    return column_profile_diagnostics(
        col, mat_envs, mean_litter_flux;
        dts = [one(FT)],
        advection_scales = [advection_scale],
        lambda_decay = lambda_decay,
        seconds_per_unit = seconds_per_unit,
    )
end

function column_profile_diagnostics(
    col::VerticalSoilColumn{FT},
    layer_envs_cycle::AbstractMatrix{<:SoilEnvironment},
    mean_litter_flux::Real;
    dts::Union{Nothing,AbstractVector{<:Real}} = nothing,
    advection_scales::Union{Nothing,AbstractVector{<:Real}} = nothing,
    lambda_decay::Real = (oftype(primal_value(FT(1)), 12096809) / oftype(primal_value(FT(1)), 100000000000)) /
                         oftype(primal_value(FT(1)), 31557600),
    seconds_per_unit::Real = one(FT),
) where {FT}
    require_same_precision(column_profile_diagnostics, zero(FT), layer_envs_cycle, mean_litter_flux, lambda_decay, seconds_per_unit)
    dts !== nothing && require_same_precision(column_profile_diagnostics, zero(FT), dts)
    advection_scales !== nothing && require_same_precision(column_profile_diagnostics, zero(FT), advection_scales)
    primal_value(lambda_decay) > 0 || throw(ArgumentError("lambda_decay must be positive [s⁻¹]"))
    primal_value(seconds_per_unit) > 0 || throw(ArgumentError("seconds_per_unit must be positive"))
    primal_value(mean_litter_flux) >= 0 || throw(ArgumentError("mean_litter_flux must be nonnegative"))

    nl = nlayers(col)
    n_steps = size(layer_envs_cycle, 2)
    size(layer_envs_cycle, 1) == nl && n_steps >= 1 ||
        throw(DimensionMismatch("layer_envs_cycle must have size ($nl, n_steps >= 1)"))

    r_ax = collect(axes(layer_envs_cycle, 1))
    c_ax = collect(axes(layer_envs_cycle, 2))
    B_probe = compartmental_operator(col.base, layer_envs_cycle[r_ax[1], c_ax[1]])
    dt_el = dts === nothing ? FT : eltype(dts)
    adv_el = advection_scales === nothing ? FT : eltype(advection_scales)
    T = promote_type(FT, eltype(B_probe), typeof(mean_litter_flux), typeof(lambda_decay), typeof(seconds_per_unit), dt_el, adv_el)
    P = primal_float_type(T)

    w_time = if dts === nothing
        fill(inv(T(P(n_steps))), n_steps)
    else
        length(dts) == n_steps || throw(DimensionMismatch("dts must have length $n_steps"))
        all(x -> primal_value(x) > 0, dts) || throw(ArgumentError("all dts must be positive"))
        dt_v = T[dts[i] for i in eachindex(dts)]
        dt_v ./ sum(dt_v)
    end

    s_adv_bar = if advection_scales === nothing
        one(T)
    else
        length(advection_scales) == n_steps ||
            throw(DimensionMismatch("advection_scales must have length $n_steps"))
        adv_idx = collect(eachindex(advection_scales))
        sum(w_time[k] * T(advection_scales[adv_idx[k]]) for k in 1:n_steps)
    end

    nb = npools(col.base)
    u_raw = pool_input_fractions(col.base)
    u_base = T[u_raw[i] for i in eachindex(u_raw)]
    lam_t = T(lambda_decay)
    spu_t = T(seconds_per_unit)
    lit_t = T(mean_litter_flux)

    ea_num_mat = zeros(T, nb, nl)
    ea_unw_mat = zeros(T, nb, nl)
    k_wsum_mat = zeros(T, nb, nl)
    z1_mat = Matrix{T}(undef, nb, nl)
    z2_mat = Matrix{T}(undef, nb, nl)
    zrad_mat = Matrix{T}(undef, nb, nl)
    r_resp_mat = zeros(T, nb, nl)

    if is_diagonal_pool_model(col.base)
        for k in 1:n_steps
            wk = w_time[k]
            for l in 1:nl
                rz_l = _layer_depth_scale(col, T, l)
                env_lk = layer_envs_cycle[r_ax[l], c_ax[k]]
                ea_lk = pool_activation_energies(col.base, env_lk)
                ea_idx = collect(eachindex(ea_lk))
                Bl = compartmental_operator(col.base, env_lk)
                if Bl isa Diagonal
                    dv = Bl.diag
                    d_idx = collect(eachindex(dv))
                    @inbounds for p in 1:nb
                        k_pl = -rz_l * T(dv[d_idx[p]])
                        wk_k = wk * k_pl
                        ea_p = T(ea_lk[ea_idx[p]])
                        r_resp_mat[p, l] += wk_k
                        k_wsum_mat[p, l] += wk_k
                        ea_num_mat[p, l] += wk_k * ea_p
                        ea_unw_mat[p, l] += wk * ea_p
                    end
                else
                    ax = collect(axes(Bl, 1))
                    @inbounds for p in 1:nb
                        k_pl = -rz_l * T(Bl[ax[p], ax[p]])
                        wk_k = wk * k_pl
                        ea_p = T(ea_lk[ea_idx[p]])
                        r_resp_mat[p, l] += wk_k
                        k_wsum_mat[p, l] += wk_k
                        ea_num_mat[p, l] += wk_k * ea_p
                        ea_unw_mat[p, l] += wk * ea_p
                    end
                end
            end
        end
        dl = Vector{T}(undef, max(nl - 1, 0))
        d = Vector{T}(undef, nl)
        du = Vector{T}(undef, max(nl - 1, 0))
        k_l = Vector{T}(undef, nl)
        kl_rad = Vector{T}(undef, nl)
        u_p = Vector{T}(undef, nl)
        for p in 1:nb
            @inbounds for l in 1:nl
                k_l[l] = r_resp_mat[p, l]
                kl_rad[l] = k_l[l] + lam_t
                u_p[l] = T(col.input_weights[l]) * u_base[p]
            end
            if all(x -> iszero(primal_value(x)), u_p)
                z1_p = zeros(T, nl)
                z2_p = zeros(T, nl)
                zr_p = zeros(T, nl)
            elseif nl == 1
                z1_p = T[u_p[1] / k_l[1]]
                z2_p = T[z1_p[1] / k_l[1]]
                zr_p = T[u_p[1] / kl_rad[1]]
            else
                tri_0 = _build_pool_tridiagonal!(dl, d, du, col, k_l, p, s_adv_bar)
                z1_p = tri_0 \ u_p
                z2_p = tri_0 \ z1_p
                tri_r = _build_pool_tridiagonal!(dl, d, du, col, kl_rad, p, s_adv_bar)
                zr_p = tri_r \ u_p
            end
            @inbounds for l in 1:nl
                z1_mat[p, l] = z1_p[l]
                z2_mat[p, l] = z2_p[l]
                zrad_mat[p, l] = zr_p[l]
            end
        end
    else
        n_tot = nb * nl
        M_bar = T.(vertical_transport_matrix(col; advection_scale = s_adv_bar))
        for k in 1:n_steps
            wk = w_time[k]
            for l in 1:nl
                rz_l = _layer_depth_scale(col, T, l)
                env_lk = layer_envs_cycle[r_ax[l], c_ax[k]]
                ea_lk = pool_activation_energies(col.base, env_lk)
                ea_idx = collect(eachindex(ea_lk))
                Bl = compartmental_operator(col.base, env_lk)
                b_ax1 = collect(axes(Bl, 1))
                b_ax2 = collect(axes(Bl, 2))
                offset = (l - 1) * nb
                @inbounds for j in 1:nb
                    k_diag = -rz_l * T(Bl[b_ax1[j], b_ax2[j]])
                    wk_k = wk * k_diag
                    ea_j = T(ea_lk[ea_idx[j]])
                    k_wsum_mat[j, l] += wk_k
                    ea_num_mat[j, l] += wk_k * ea_j
                    ea_unw_mat[j, l] += wk * ea_j
                    col_sum = zero(T)
                    for i in 1:nb
                        val = wk * rz_l * T(Bl[b_ax1[i], b_ax2[j]])
                        M_bar[offset + i, offset + j] += val
                        col_sum += val
                    end
                    r_resp_mat[j, l] += -col_sum
                end
            end
        end
        u_col = Vector{T}(undef, n_tot)
        @inbounds for l in 1:nl, p in 1:nb
            u_col[(l - 1) * nb + p] = T(col.input_weights[l]) * u_base[p]
        end
        neg_M = .-M_bar
        z1_v = neg_M \ u_col
        z2_v = neg_M \ z1_v
        zr_v = (lam_t * Matrix{T}(I, n_tot, n_tot) - M_bar) \ u_col
        z1_mat .= reshape(z1_v, nb, nl)
        z2_mat .= reshape(z2_v, nb, nl)
        zrad_mat .= reshape(zr_v, nb, nl)
    end

    ea_bar = Matrix{T}(undef, nb, nl)
    @inbounds for l in 1:nl, p in 1:nb
        ea_bar[p, l] = primal_value(k_wsum_mat[p, l]) > 0 ?
            (ea_num_mat[p, l] / k_wsum_mat[p, l]) : ea_unw_mat[p, l]
    end

    stock_matrix = lit_t .* z1_mat
    z1_layer = vec(sum(z1_mat; dims = 1))
    z2_layer = vec(sum(z2_mat; dims = 1))
    zr_layer = vec(sum(zrad_mat; dims = 1))
    resp_unit_layer = vec(sum(r_resp_mat .* z1_mat; dims = 1))
    resp_age_unit_layer = vec(sum(r_resp_mat .* z2_mat; dims = 1))
    resp_rad_unit_layer = vec(sum(r_resp_mat .* zrad_mat; dims = 1))
    ea_stock_num = vec(sum(ea_bar .* z1_mat; dims = 1))
    ea_resp_num = vec(sum(ea_bar .* r_resp_mat .* z1_mat; dims = 1))

    layer_stock = lit_t .* z1_layer
    soc_density = T[layer_stock[l] / T(col.dz[l]) for l in 1:nl]
    layer_respiration = (lit_t * spu_t) .* resp_unit_layer
    specific_respiration = T[
        primal_value(z1_layer[l]) > 0 ? (resp_unit_layer[l] / z1_layer[l]) * spu_t : zero(T)
        for l in 1:nl
    ]
    bulk_f14c = T[
        primal_value(z1_layer[l]) > 0 ? zr_layer[l] / z1_layer[l] : one(T)
        for l in 1:nl
    ]
    respired_f14c = T[
        primal_value(resp_unit_layer[l]) > 0 ? resp_rad_unit_layer[l] / resp_unit_layer[l] : one(T)
        for l in 1:nl
    ]
    thousand = T(P(1000))
    bulk_delta14c = T[thousand * (bulk_f14c[l] - one(T)) for l in 1:nl]
    respired_delta14c = T[thousand * (respired_f14c[l] - one(T)) for l in 1:nl]

    layer_mean_age = T[
        primal_value(z1_layer[l]) > 0 ? (z2_layer[l] / z1_layer[l]) / spu_t : zero(T)
        for l in 1:nl
    ]
    layer_respired_age = T[
        primal_value(resp_unit_layer[l]) > 0 ? (resp_age_unit_layer[l] / resp_unit_layer[l]) / spu_t : zero(T)
        for l in 1:nl
    ]
    mean_ea_stock = T[
        primal_value(z1_layer[l]) > 0 ? ea_stock_num[l] / z1_layer[l] : zero(T)
        for l in 1:nl
    ]
    mean_ea_respired = T[
        primal_value(resp_unit_layer[l]) > 0 ? ea_resp_num[l] / resp_unit_layer[l] : zero(T)
        for l in 1:nl
    ]

    s1_tot = sum(z1_layer)
    s2_tot = sum(z2_layer)
    sr_tot = sum(zr_layer)
    resp_tot_unit = sum(resp_unit_layer)
    resp_rad_tot = sum(resp_rad_unit_layer)

    z_max = sum(T.(col.dz))
    w_top1m = _interval_overlap_weights(col.dz, zero(T), one(T))
    w_sub1m = _interval_overlap_weights(col.dz, one(T), primal_max(one(T), z_max))

    total_stock = lit_t * s1_tot
    top1m_stock = sum(layer_stock[l] * w_top1m[l] for l in 1:nl)
    sub1m_stock = sum(layer_stock[l] * w_sub1m[l] for l in 1:nl)

    transit_time = s1_tot / spu_t
    mean_age = primal_value(s1_tot) > 0 ? (s2_tot / s1_tot) / spu_t : zero(T)
    age_amplification = primal_value(s1_tot) > 0 ? s2_tot / (s1_tot * s1_tot) : one(T)
    bulk_f14c_tot = primal_value(s1_tot) > 0 ? sr_tot / s1_tot : one(T)
    resp_f14c_tot = primal_value(resp_tot_unit) > 0 ? resp_rad_tot / resp_tot_unit : one(T)

    return (;
        stock_matrix,
        layer_stock,
        soc_density,
        layer_respiration,
        specific_respiration,
        bulk_f14c,
        bulk_delta14c,
        respired_f14c,
        respired_delta14c,
        layer_mean_age,
        layer_respired_age,
        mean_ea_stock,
        mean_ea_respired,
        total_stock,
        top1m_stock,
        sub1m_stock,
        transit_time,
        mean_age,
        age_amplification,
        bulk_delta14c_total = thousand * (bulk_f14c_tot - one(T)),
        respired_delta14c_total = thousand * (resp_f14c_tot - one(T)),
    )
end
