"""
    VerticalSoilColumn(; base, dz, diffusivity, advection=zero(eltype(dz)),
        input_weights=nothing, input_efolding=nothing, mix_mask=nothing,
        depth_efolding=nothing, bottom_boundary=:closed, bottom_advection=nothing)

Couple `length(dz)` soil layers, each holding a multi-compartment [`AbstractSoilBGCModel`](@ref)
`base` (such as [`CompartmentalCascade`](@ref) or [`DisorderedSoilModel`](@ref)) in areal
carbon units [kgC m⁻²], through finite-volume Fickian bioturbation/cryoturbation
(`diffusivity` [m² s⁻¹]), optional first-order upwind advection (`advection` [m s⁻¹],
positive downward), a zero-flux top boundary, a configurable `bottom_boundary`, and optional
Koven et al. (2013) empirical depth suppression ``r_z(z) = \\exp(-z / z_\\tau)``
(`depth_efolding` [m]).

# Bottom boundary conditions
- `:closed` (default, matching `DisorderedKinetics.jl`): zero total flux at `z_max`, so
  every column of [`vertical_transport_matrix`](@ref) sums to exact zero (`sum(V; dims=1) == 0`).
- `:free_drainage`: zero diffusive gradient at `z_max` with downward upwind advective
  leaching ``-\\max(s_v v_{\\mathrm{bot}}, 0) / \\Delta z_{n_l}`` on the bottom layer for
  mixed pools (`mix_mask[p] == true`), where `v_bot` defaults to scalar `advection` or the
  deepest interior interface velocity (`0` for a 1-layer column with empty vector `advection`)
  unless overridden by `bottom_advection`.

All off-diagonal entries of [`vertical_transport_matrix`](@ref) remain nonnegative for
arbitrary cell Péclet numbers. State matrices have shape `(npools(base), nlayers)` with
column `l` holding layer `l`.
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
    bottom_boundary::Symbol
    bottom_advection::FT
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
    bottom_boundary::Symbol = :closed,
    bottom_advection::Union{Nothing,Real} = nothing,
)
    bottom_boundary in (:closed, :free_drainage) ||
        throw(ArgumentError("bottom_boundary must be :closed or :free_drainage, got :$bottom_boundary"))
    FT_base = model_scalar_type(base)
    base_probe = zero(FT_base)
    require_same_precision(VerticalSoilColumn, base_probe, dz, diffusivity, advection)
    input_weights !== nothing && require_same_precision(VerticalSoilColumn, base_probe, input_weights)
    input_efolding !== nothing && require_same_precision(VerticalSoilColumn, base_probe, input_efolding)
    depth_efolding !== nothing && require_same_precision(VerticalSoilColumn, base_probe, depth_efolding)
    bottom_advection !== nothing && require_same_precision(VerticalSoilColumn, base_probe, bottom_advection)

    FT_iw = input_weights === nothing ? FT_base : eltype(input_weights)
    FT_ief = input_efolding === nothing ? FT_base : typeof(input_efolding)
    FT_def = depth_efolding === nothing ? FT_base : typeof(depth_efolding)
    FT_ba = bottom_advection === nothing ? FT_base : typeof(bottom_advection)
    FT = promote_type(FT_base, eltype(dz), eltype(diffusivity), eltype(advection), FT_iw, FT_ief, FT_def, FT_ba)
    is_continuous_scalar(FT) ||
        throw(MethodError(VerticalSoilColumn, (base, dz, diffusivity, advection)))

    nl = length(dz)
    nl >= 1 || throw(ArgumentError("VerticalSoilColumn requires at least 1 soil layer"))
    dz_vec = _to_onebased_vector(FT, dz)
    all(x -> is_finite_scalar(x) && primal_value(x) > 0, dz_vec) ||
        throw(ArgumentError("all layer thicknesses dz must be finite and positive [m]"))
    zi = cumsum(dz_vec)
    half = inv(one(FT) + one(FT))
    zc_vec = FT[zi[l] - half * dz_vec[l] for l in 1:nl]

    d_vec = if diffusivity isa Real
        is_finite_scalar(diffusivity) && primal_value(diffusivity) >= 0 ||
            throw(ArgumentError("diffusivity must be finite and nonnegative [m² s⁻¹]"))
        fill(FT(diffusivity), max(nl - 1, 0))
    else
        length(diffusivity) == nl - 1 ||
            throw(DimensionMismatch("interfacial diffusivity vector must have length $(nl - 1)"))
        dv = _to_onebased_vector(FT, diffusivity)
        all(x -> is_finite_scalar(x) && primal_value(x) >= 0, dv) ||
            throw(ArgumentError("all interfacial diffusivities must be finite and nonnegative"))
        dv
    end

    v_vec = if advection isa Real
        is_finite_scalar(advection) || throw(ArgumentError("advection must be finite [m s⁻¹]"))
        fill(FT(advection), max(nl - 1, 0))
    else
        length(advection) == nl - 1 ||
            throw(DimensionMismatch("interfacial advection vector must have length $(nl - 1)"))
        vv = _to_onebased_vector(FT, advection)
        all(is_finite_scalar, vv) || throw(ArgumentError("all interfacial advection velocities must be finite"))
        vv
    end

    v_bot = if bottom_advection !== nothing
        is_finite_scalar(bottom_advection) || throw(ArgumentError("bottom_advection must be finite [m s⁻¹]"))
        FT(bottom_advection)
    elseif advection isa Real
        FT(advection)
    else
        nl > 1 ? v_vec[nl - 1] : zero(FT)
    end

    w_vec = if input_weights !== nothing
        length(input_weights) == nl ||
            throw(DimensionMismatch("input_weights must have length $nl"))
        wv = _to_onebased_vector(FT, input_weights)
        all(x -> is_finite_scalar(x) && primal_value(x) >= 0, wv) ||
            throw(ArgumentError("input_weights must be finite and nonnegative"))
        s = sum(wv)
        primal_value(s) > 0 || throw(ArgumentError("input_weights sum must be positive"))
        wv ./ s
    elseif input_efolding !== nothing
        is_finite_scalar(input_efolding) && primal_value(input_efolding) > 0 ||
            throw(ArgumentError("input_efolding must be finite and positive [m]"))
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
        is_finite_scalar(depth_efolding) && primal_value(depth_efolding) > 0 ||
            throw(ArgumentError("depth_efolding must be finite and positive [m]"))
        FT(depth_efolding)
    end

    nb = npools(base)
    mask = mix_mask === nothing ? fill(true, nb) : _to_onebased_vector(Bool, mix_mask)
    length(mask) == nb ||
        throw(DimensionMismatch("mix_mask must have length $nb"))

    return VerticalSoilColumn{FT,typeof(base)}(
        base, dz_vec, zc_vec, w_vec, d_vec, v_vec, mask, z_tau, bottom_boundary, v_bot,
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

@inline function _split_signed(x::T) where {T<:Real}
    return primal_value(x) >= zero(primal_value(x)) ? (x, zero(T)) : (zero(T), -x)
end

@inline function _face_upwind_rates(
    col::VerticalSoilColumn,
    ::Type{T},
    l::Int,
    s_pos::T,
    s_neg::T,
) where {T<:Real}
    @inbounds begin
        dz_gap = T(col.zc[l + 1] - col.zc[l])
        g = T(col.diffusivity[l]) / dz_gap
        v_l_pos, v_l_neg = _split_signed(T(col.advection[l]))
        v_down = s_pos * v_l_pos + s_neg * v_l_neg
        v_up = s_neg * v_l_pos + s_pos * v_l_neg
        return (g + v_down) / T(col.dz[l]), (g + v_up) / T(col.dz[l + 1])
    end
end

@inline function _bottom_leach_rate(
    col::VerticalSoilColumn,
    ::Type{T},
    s_pos::T,
    s_neg::T,
) where {T<:Real}
    col.bottom_boundary === :free_drainage || return zero(T)
    v_b_pos, v_b_neg = _split_signed(T(col.bottom_advection))
    v_b_down = s_pos * v_b_pos + s_neg * v_b_neg
    return v_b_down / T(col.dz[nlayers(col)])
end

function _vertical_transport_matrix_split(
    col::VerticalSoilColumn,
    ::Type{T},
    s_pos::T,
    s_neg::T,
) where {T<:Real}
    nb = npools(col.base)
    nl = nlayers(col)
    V = zeros(T, nb * nl, nb * nl)
    @inbounds for l in 1:(nl - 1)
        r_down, r_up = _face_upwind_rates(col, T, l, s_pos, s_neg)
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
    r_leach = _bottom_leach_rate(col, T, s_pos, s_neg)
    if col.bottom_boundary === :free_drainage
        off_bot = (nl - 1) * nb
        @inbounds for p in 1:nb
            col.mix_mask[p] || continue
            V[off_bot + p, off_bot + p] -= r_leach
        end
    end
    return V
end

"""
    vertical_transport_matrix(col::VerticalSoilColumn; advection_scale=one(eltype(col.dz)))

Assemble the ``(n_p n_l) \\times (n_p n_l)`` vertical mixing and upwind advection matrix
``\\mathbf{V}`` [s⁻¹] in layer-major ordering `(pool, layer)`. Columns sum to zero when
`col.bottom_boundary === :closed` and to `-max(advection_scale * bottom_advection, 0) / dz[end]`
on bottom-layer mixed pools when `col.bottom_boundary === :free_drainage`.
"""
function vertical_transport_matrix(
    col::VerticalSoilColumn{FT};
    advection_scale::Real = one(FT),
) where {FT}
    require_same_precision(vertical_transport_matrix, zero(FT), advection_scale)
    T = promote_type(FT, typeof(advection_scale))
    s_pos, s_neg = _split_signed(T(advection_scale))
    return _vertical_transport_matrix_split(col, T, s_pos, s_neg)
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
    s_pos::T,
    s_neg::T,
) where {T<:Real}
    nl = nlayers(col)
    @inbounds for l in 1:nl
        d[l] = k_layer[l]
    end
    if nl > 1
        if col.mix_mask[p]
            @inbounds for l in 1:(nl - 1)
                r_down, r_up = _face_upwind_rates(col, T, l, s_pos, s_neg)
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
    if col.bottom_boundary === :free_drainage && col.mix_mask[p]
        @inbounds d[nl] += _bottom_leach_rate(col, T, s_pos, s_neg)
    end
    return Tridiagonal(dl, d, du)
end

@inline function _build_pool_tridiagonal!(
    dl::Vector{T},
    d::Vector{T},
    du::Vector{T},
    col::VerticalSoilColumn,
    k_layer::AbstractVector{T},
    p::Int,
    s_v::T,
) where {T<:Real}
    s_pos, s_neg = _split_signed(s_v)
    return _build_pool_tridiagonal!(dl, d, du, col, k_layer, p, s_pos, s_neg)
end

function _apply_pool_transport_inv!(
    mat::AbstractMatrix{W},
    col::VerticalSoilColumn,
    dt_w::W,
    s_pos::W,
    s_neg::W,
) where {W<:Real}
    nb = npools(col.base)
    nl = nlayers(col)
    ncols = size(mat, 2)
    r_leach = _bottom_leach_rate(col, W, s_pos, s_neg) * dt_w
    if nl == 1
        col.bottom_boundary === :free_drainage || return mat
        inv_a = inv(one(W) + r_leach)
        @inbounds for p in 1:nb
            col.mix_mask[p] || continue
            for c in 1:ncols
                mat[p, c] *= inv_a
            end
        end
        return mat
    end
    dl = Vector{W}(undef, nl - 1)
    d = ones(W, nl)
    du = Vector{W}(undef, nl - 1)
    @inbounds for l in 1:(nl - 1)
        r_down, r_up = _face_upwind_rates(col, W, l, s_pos, s_neg)
        rd = r_down * dt_w
        ru = r_up * dt_w
        d[l] += rd
        dl[l] = -rd
        d[l + 1] += ru
        du[l] = -ru
    end
    if col.bottom_boundary === :free_drainage
        @inbounds d[nl] += r_leach
    end
    tri = Tridiagonal(dl, d, du)
    rhs = Vector{W}(undef, nl)
    for p in 1:nb
        col.mix_mask[p] || continue
        for c in 1:ncols
            @inbounds for l in 1:nl
                rhs[l] = mat[(l - 1) * nb + p, c]
            end
            sol = _safe_linear_solve(tri, rhs, "backward-Euler vertical transport matrix is singular")
            @inbounds for l in 1:nl
                mat[(l - 1) * nb + p, c] = sol[l]
            end
        end
    end
    return mat
end

function _apply_pool_transport_inv!(
    vec_state::AbstractVector{W},
    col::VerticalSoilColumn,
    dt_w::W,
    s_pos::W,
    s_neg::W,
) where {W<:Real}
    _apply_pool_transport_inv!(reshape(vec_state, :, 1), col, dt_w, s_pos, s_neg)
    return vec_state
end

"""
    steady_state_column(col::VerticalSoilColumn, layer_envs::AbstractVector{<:SoilEnvironment},
        total_litter_flux::Real; advection_scale=one(eltype(col.dz)))

Solve equilibrium layer carbon matrix `(npools, nlayers)` [kgC m⁻²] for `col` under
stationary `layer_envs` and column-integrated `total_litter_flux` [kgC m⁻² s⁻¹].
Uses decoupled `O(n_p n_l)` tridiagonal solves when `is_diagonal_pool_model(col.base)`.
Throws `DomainError` when the column operator is singular for nonzero litter input.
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
    u_base = _to_onebased_vector(pool_input_fractions(col.base))

    if is_diagonal_pool_model(col.base)
        B1 = compartmental_operator(col.base, first(layer_envs))
        T = promote_type(FT, eltype(B1), typeof(total_litter_flux), typeof(advection_scale))
        W = _work_scalar_type(T)
        k_mat = Matrix{W}(undef, nb, nl)
        env_idx = collect(eachindex(layer_envs))
        for l in 1:nl
            rz_l = _layer_depth_scale(col, W, l)
            Bl = compartmental_operator(col.base, layer_envs[env_idx[l]])
            if Bl isa Diagonal
                d_vec = Bl.diag
                d_idx = collect(eachindex(d_vec))
                @inbounds for p in 1:nb
                    k_mat[p, l] = -rz_l * W(d_vec[d_idx[p]])
                end
            else
                ax = collect(axes(Bl, 1))
                @inbounds for p in 1:nb
                    k_mat[p, l] = -rz_l * W(Bl[ax[p], ax[p]])
                end
            end
        end
        out = Matrix{T}(undef, nb, nl)
        s_pos, s_neg = _split_signed(W(advection_scale))
        r_leach = _bottom_leach_rate(col, W, s_pos, s_neg)
        dl = Vector{W}(undef, max(nl - 1, 0))
        d = Vector{W}(undef, nl)
        du = Vector{W}(undef, max(nl - 1, 0))
        rhs_p = Vector{W}(undef, nl)
        k_l = Vector{W}(undef, nl)
        for p in 1:nb
            @inbounds for l in 1:nl
                k_l[l] = k_mat[p, l]
                rhs_p[l] = W(total_litter_flux) * W(col.input_weights[l]) * W(u_base[p])
            end
            sol_p = if all(is_exact_zero_scalar, rhs_p)
                zeros(W, nl)
            elseif nl == 1
                k_eff = k_l[1] + (col.mix_mask[p] ? r_leach : zero(W))
                primal_value(k_eff) > 0 ||
                    throw(DomainError(k_eff, "steady_state_column operator is singular for pool $p"))
                W[rhs_p[1] / k_eff]
            else
                tri = _build_pool_tridiagonal!(dl, d, du, col, k_l, p, s_pos, s_neg)
                _safe_linear_solve(tri, rhs_p, "steady_state_column operator is singular for pool $p")
            end
            @inbounds for l in 1:nl
                out[p, l] = T(sol_p[l])
            end
        end
        return out
    end

    M = column_operator(col, layer_envs; advection_scale)
    T = promote_type(eltype(M), typeof(total_litter_flux))
    W = _work_scalar_type(T)
    rhs = Vector{W}(undef, nb * nl)
    @inbounds for l in 1:nl, p in 1:nb
        rhs[(l - 1) * nb + p] = W(total_litter_flux) * W(col.input_weights[l]) * W(u_base[p])
    end
    all(is_exact_zero_scalar, rhs) && return zeros(T, nb, nl)
    neg_M = W === eltype(M) ? (.-M) : .-W.(M)
    sol_w = _safe_linear_solve(
        neg_M, rhs,
        "steady_state_column operator is singular; no unique finite equilibrium exists",
    )
    sol = T === W ? sol_w : T.(sol_w)
    return reshape(sol, nb, nl)
end

"""
    step_soil_column!(c_next::AbstractMatrix, col::VerticalSoilColumn, c_curr::AbstractMatrix,
        layer_envs::AbstractVector{<:SoilEnvironment}, total_litter_flux::Real, dt::Real;
        advection_scale=one(eltype(col.dz))) -> (c_next, rh_total)

Advance areal carbon matrix `c_curr` (`(npools, nlayers)` [kgC m⁻²]) over `dt` [s]
using operator splitting: exact per-layer exponential-integrator decomposition and litter
input (`step_soil_carbon!`) followed by unconditionally stable backward-Euler tridiagonal
vertical transport (including downward advective leaching when `bottom_boundary === :free_drainage`),
returning `(c_next, rh_total)`. Safe when `c_next` aliases or overlaps `c_curr`.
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
    _arrays_may_alias(c_next, c_curr) && (c_curr = copy(c_curr))

    rh_total = zero(T)
    env_idx = collect(eachindex(layer_envs))
    r_idx = collect(axes(c_next, 1))
    c_idx = collect(axes(c_next, 2))
    cr_idx = collect(axes(c_curr, 1))
    cc_idx = collect(axes(c_curr, 2))
    u_ref = pool_input_fractions(col.base)
    tmp_curr = similar(u_ref, T)
    tmp_next = similar(u_ref, T)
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

    s_pos, s_neg = _split_signed(T(advection_scale))
    r_leach_dt = _bottom_leach_rate(col, T, s_pos, s_neg) * T(dt)

    if nl > 1
        dl = Vector{T}(undef, nl - 1)
        d = ones(T, nl)
        du = Vector{T}(undef, nl - 1)
        @inbounds for l in 1:(nl - 1)
            r_down, r_up = _face_upwind_rates(col, T, l, s_pos, s_neg)
            rd = T(r_down * T(dt))
            ru = T(r_up * T(dt))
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
    elseif col.bottom_boundary === :free_drainage
        inv_a = inv(one(T) + r_leach_dt)
        @inbounds for p in 1:nb
            col.mix_mask[p] || continue
            c_next[r_idx[p], c_idx[1]] *= inv_a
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

function _expm_integral_action(B::AbstractMatrix{<:Real}, w::AbstractVector{<:Real}, dt::Real)
    T = promote_type(eltype(B), eltype(w), typeof(dt))
    z = zeros(T, length(w))
    out, _ = expm_affine_step(B, z, z, w, dt)
    return out
end

"""
    exact_step_soil_column(col::VerticalSoilColumn, c_curr::AbstractMatrix,
        layer_envs::AbstractVector{<:SoilEnvironment}, total_litter_flux::Real, dt::Real;
        advection_scale=one(eltype(col.dz))) -> (c_next, rh_mean_flux)

Propagate the coupled continuous-time column ODE
``\\mathrm{d}\\mathbf{c}/\\mathrm{d}t = \\mathbf{B}\\mathbf{c} + \\mathbf{j}`` exactly over
arbitrary `dt` [s] (`1 s` to `10⁵ yr`) without operator-splitting error via scaling-and-squaring
exponential integration (Jacobs, Geyman, & Frankenberg 2026 PNAS, Eq. 12). Returns the true
time-averaged respiratory flux `rh_mean_flux` (excluding bottom advective leaching when
`col.bottom_boundary === :free_drainage`, which applies zero diffusive gradient and zero
advective inflow under upward flow `advection_scale * bottom_advection < 0`; compute mean
leaching as `total_litter_flux - rh_mean_flux - (sum(c_next) - sum(c_curr)) / dt`).
Exploits `n_p` independent `n_l × n_l` blocks when `is_diagonal_pool_model(col.base)`.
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

    u_base = _to_onebased_vector(T, pool_input_fractions(col.base))
    dt_t = T(dt)
    lit_t = T(total_litter_flux)
    s_pos, s_neg = _split_signed(T(advection_scale))
    r_leach = _bottom_leach_rate(col, T, s_pos, s_neg)
    env_idx = collect(eachindex(layer_envs))
    rh_mass_total = zero(T)

    if is_diagonal_pool_model(col.base)
        k_mat = Matrix{T}(undef, nb, nl)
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
            if nl == 1 && (col.bottom_boundary === :closed || !col.mix_mask[p])
                f_1 = decay_fraction(k_l[1], dt_t)
                phi1_1, om_phi1_1 = _phi1_and_complement(k_l[1], dt_t)
                dec_1 = c0_p[1] * f_1
                in_1 = j_p[1] * dt_t
                c_next[nr_idx[p], nc_idx[1]] = c0_p[1] - dec_1 + in_1 * phi1_1
                rh_mass_total += dec_1 + in_1 * om_phi1_1
            elseif nl == 1
                k_tot = k_l[1] + r_leach
                c_out, rh_m = _expm_step_state(reshape(T[-k_tot], 1, 1), T[k_l[1]], T[c0_p[1]], T[j_p[1]], dt_t)
                c_next[nr_idx[p], nc_idx[1]] = c_out[1]
                rh_mass_total += rh_m
            else
                neg_Bp = Matrix(_build_pool_tridiagonal!(dl, d, du, col, k_l, p, s_pos, s_neg))
                Bp = .-neg_Bp
                c_out, rh_m = _expm_step_state(Bp, k_l, c0_p, j_p, dt_t)
                @inbounds for l in 1:nl
                    c_next[nr_idx[p], nc_idx[l]] = c_out[l]
                end
                rh_mass_total += rh_m
            end
        end
        return c_next, rh_mass_total / dt_t
    end

    M = _vertical_transport_matrix_split(col, T, s_pos, s_neg)
    r_resp_col = Vector{T}(undef, nb * nl)
    c0_vec = Vector{T}(undef, nb * nl)
    j_vec = Vector{T}(undef, nb * nl)
    for l in 1:nl
        rz_l = _layer_depth_scale(col, T, l)
        Bl = compartmental_operator(col.base, layer_envs[env_idx[l]])
        b_ax1 = collect(axes(Bl, 1))
        b_ax2 = collect(axes(Bl, 2))
        offset = (l - 1) * nb
        @inbounds for j in 1:nb
            idx = offset + j
            c0_vec[idx] = T(c_curr[r_idx[j], c_idx[l]])
            j_vec[idx] = lit_t * T(col.input_weights[l]) * u_base[j]
            col_sum = zero(T)
            for i in 1:nb
                val = rz_l * T(Bl[b_ax1[i], b_ax2[j]])
                M[offset + i, idx] += val
                col_sum += val
            end
            r_resp_col[idx] = primal_max(-col_sum, zero(T))
        end
    end
    c_out, rh_mass = _expm_step_state(M, r_resp_col, c0_vec, j_vec, dt_t)
    @inbounds for l in 1:nl, p in 1:nb
        c_next[nr_idx[p], nc_idx[l]] = c_out[(l - 1) * nb + p]
    end
    return c_next, rh_mass / dt_t
end

"""
    periodic_steady_state_column(col::VerticalSoilColumn,
        layer_envs_cycle::AbstractMatrix{<:SoilEnvironment},
        litter_fluxes::AbstractVector{<:Real},
        dts::Union{Real,AbstractVector{<:Real}};
        advection_scales=nothing, method=:split)

Compute the Floquet periodic steady-state initial carbon matrix `(npools, nlayers)`
[kgC m⁻²] over one forcing cycle `(layer_envs_cycle, litter_fluxes, dts)`, where
`size(layer_envs_cycle) == (nlayers(col), length(litter_fluxes))`.

# Integration methods
- `method = :split` (default): exact discrete fixed point of the operator-split stepper
  [`step_soil_column!`](@ref) (exact exponential per-layer reaction/input followed by
  backward-Euler vertical transport).
- `method = :exact`: continuous-time Floquet fixed point composing the coupled exponential
  propagators of [`exact_step_soil_column`](@ref) without transport-splitting error.

Transition defects ``\\mathbf{D}_P = \\boldsymbol{\\Phi}_P - \\mathbf{I}`` are accumulated
directly without subtracting from ``\\mathbf{I}``, and `Float32` inputs are accumulated and
solved internally in `Float64` before converting back to `Float32` so ultra-slow pools remain
strictly positive. When `is_diagonal_pool_model(col.base)`, pools decouple into `n_p`
independent `n_l × n_l` blocks.
"""
function periodic_steady_state_column(
    col::VerticalSoilColumn{FT},
    layer_envs_cycle::AbstractMatrix{<:SoilEnvironment},
    litter_fluxes::AbstractVector{<:Real},
    dts::Union{Real,AbstractVector{<:Real}};
    advection_scales::Union{Nothing,AbstractVector{<:Real}} = nothing,
    method::Symbol = :split,
) where {FT}
    method in (:split, :exact) ||
        throw(ArgumentError("method must be :split or :exact, got :$method"))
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

    B1 = compartmental_operator(col.base, layer_envs_cycle[r_ax[1], c_ax[1]])
    dt1 = dts isa Real ? dts : dts[dt_idx[1]]
    adv1 = advection_scales === nothing ? one(FT) : advection_scales[adv_idx[1]]
    T = promote_type(FT, eltype(B1), eltype(litter_fluxes), typeof(dt1), typeof(adv1))
    W = _work_scalar_type(T)
    u_base = _to_onebased_vector(W, pool_input_fractions(col.base))
    w_in = W[W(col.input_weights[l]) for l in 1:nl]
    rz_vec = W[_layer_depth_scale(col, W, l) for l in 1:nl]
    dt_vec = W[dts isa Real ? W(dts) : W(dts[dt_idx[k]]) for k in 1:n_steps]
    lit_vec = W[W(litter_fluxes[lit_idx[k]]) for k in 1:n_steps]
    s_pos_vec = Vector{W}(undef, n_steps)
    s_neg_vec = Vector{W}(undef, n_steps)
    @inbounds for k in 1:n_steps
        sv_k = advection_scales === nothing ? one(W) : W(advection_scales[adv_idx[k]])
        s_pos_vec[k], s_neg_vec[k] = _split_signed(sv_k)
    end

    if is_diagonal_pool_model(col.base)
        k_arr = Array{W,3}(undef, nb, nl, n_steps)
        for k in 1:n_steps, l in 1:nl
            rz_l = rz_vec[l]
            Bl = compartmental_operator(col.base, layer_envs_cycle[r_ax[l], c_ax[k]])
            if Bl isa Diagonal
                dv = Bl.diag
                d_idx = collect(eachindex(dv))
                @inbounds for p in 1:nb
                    k_arr[p, l, k] = -rz_l * W(dv[d_idx[p]])
                end
            else
                ax = collect(axes(Bl, 1))
                @inbounds for p in 1:nb
                    k_arr[p, l, k] = -rz_l * W(Bl[ax[p], ax[p]])
                end
            end
        end

        out = Matrix{T}(undef, nb, nl)
        dl = Vector{W}(undef, max(nl - 1, 0))
        d = Vector{W}(undef, nl)
        du = Vector{W}(undef, max(nl - 1, 0))
        k_l = Vector{W}(undef, nl)
        j_l = Vector{W}(undef, nl)

        for p in 1:nb
            is_uncoupled_layers = !col.mix_mask[p] || (nl == 1 && col.bottom_boundary === :closed)
            if is_uncoupled_layers
                for l in 1:nl
                    cum_h = zero(W)
                    b_pl = zero(W)
                    @inbounds for k in 1:n_steps
                        k_val = k_arr[p, l, k]
                        dt_k = dt_vec[k]
                        h_k = k_val * dt_k
                        cum_h += h_k
                        j_val = lit_vec[k] * w_in[l] * u_base[p]
                        b_pl = exp(-h_k) * b_pl + j_val * dt_k * _phi1_decay(k_val, dt_k)
                    end
                    sol_pl = if iszero(primal_value(cum_h))
                        is_exact_zero_scalar(b_pl) ||
                            throw(DomainError(cum_h, "periodic_steady_state_column pool $p layer $l has zero decay with nonzero input"))
                        zero(W)
                    else
                        b_pl / (-expm1(-cum_h))
                    end
                    @inbounds out[p, l] = T(sol_pl)
                end
                continue
            end

            if nl == 1 && method === :exact
                cum_h = zero(W)
                b_p1 = zero(W)
                @inbounds for k in 1:n_steps
                    dt_k = dt_vec[k]
                    k_tot = k_arr[p, 1, k] + _bottom_leach_rate(col, W, s_pos_vec[k], s_neg_vec[k])
                    h_k = k_tot * dt_k
                    cum_h += h_k
                    j_val = lit_vec[k] * w_in[1] * u_base[p]
                    b_p1 = exp(-h_k) * b_p1 + j_val * dt_k * _phi1_decay(k_tot, dt_k)
                end
                sol_p1 = if iszero(primal_value(cum_h))
                    is_exact_zero_scalar(b_p1) ||
                        throw(DomainError(cum_h, "periodic_steady_state_column pool $p has zero loss with nonzero input"))
                    zero(W)
                else
                    b_p1 / (-expm1(-cum_h))
                end
                @inbounds out[p, 1] = T(sol_p1)
                continue
            end

            D_cyc = zeros(W, nl, nl)
            b_vec = zeros(W, nl)
            if method === :split
                R_mat = Matrix{W}(undef, nl, nl)
                D_k = Matrix{W}(undef, nl, nl)
                rhs_col = Vector{W}(undef, nl)
                for k in 1:n_steps
                    dt_k = dt_vec[k]
                    sp_k = s_pos_vec[k]
                    sn_k = s_neg_vec[k]
                    r_leach_dt = _bottom_leach_rate(col, W, sp_k, sn_k) * dt_k
                    if nl == 1
                        k_val = k_arr[p, 1, k]
                        d_r = expm1(-k_val * dt_k)
                        m_r = exp(-k_val * dt_k)
                        j_r = lit_vec[k] * w_in[1] * u_base[p] * dt_k * _phi1_decay(k_val, dt_k)
                        inv_a = inv(one(W) + r_leach_dt)
                        dk11 = (d_r - r_leach_dt) * inv_a
                        D_cyc[1, 1] = dk11 + D_cyc[1, 1] + dk11 * D_cyc[1, 1]
                        b_vec[1] = (m_r * b_vec[1] + j_r) * inv_a
                        continue
                    end
                    fill!(R_mat, zero(W))
                    fill!(d, one(W))
                    @inbounds for l in 1:nl
                        k_val = k_arr[p, l, k]
                        R_mat[l, l] = expm1(-k_val * dt_k)
                        j_r = lit_vec[k] * w_in[l] * u_base[p] * dt_k * _phi1_decay(k_val, dt_k)
                        b_vec[l] = exp(-k_val * dt_k) * b_vec[l] + j_r
                    end
                    @inbounds for l in 1:(nl - 1)
                        r_down, r_up = _face_upwind_rates(col, W, l, sp_k, sn_k)
                        rd = r_down * dt_k
                        ru = r_up * dt_k
                        d[l] += rd
                        dl[l] = -rd
                        d[l + 1] += ru
                        du[l] = -ru
                        R_mat[l, l] -= rd
                        R_mat[l + 1, l] += rd
                        R_mat[l + 1, l + 1] -= ru
                        R_mat[l, l + 1] += ru
                    end
                    if col.bottom_boundary === :free_drainage
                        @inbounds d[nl] += r_leach_dt
                        @inbounds R_mat[nl, nl] -= r_leach_dt
                    end
                    tri = Tridiagonal(dl, d, du)
                    for c in 1:nl
                        @inbounds for l in 1:nl
                            rhs_col[l] = R_mat[l, c]
                        end
                        sol_c = _safe_linear_solve(tri, rhs_col, "backward-Euler vertical transport matrix is singular")
                        @inbounds for l in 1:nl
                            D_k[l, c] = sol_c[l]
                        end
                    end
                    b_vec = _safe_linear_solve(tri, b_vec, "backward-Euler vertical transport matrix is singular")
                    D_cyc = D_k .+ D_cyc .+ D_k * D_cyc
                end
            else
                for k in 1:n_steps
                    dt_k = dt_vec[k]
                    @inbounds for l in 1:nl
                        k_l[l] = k_arr[p, l, k]
                        j_l[l] = lit_vec[k] * w_in[l] * u_base[p]
                    end
                    Bp = .-Matrix(_build_pool_tridiagonal!(dl, d, du, col, k_l, p, s_pos_vec[k], s_neg_vec[k]))
                    P_k, D_k, Psi_k = _expm_step_operators(Bp, dt_k)
                    D_cyc = D_k .+ D_cyc .+ D_k * D_cyc
                    b_vec = P_k * b_vec .+ Psi_k * j_l
                end
            end

            sol_p = if all(is_exact_zero_scalar, b_vec)
                zeros(W, nl)
            else
                _safe_linear_solve(
                    .-D_cyc, b_vec,
                    "periodic_steady_state_column monodromy defect is singular for pool $p",
                )
            end
            @inbounds for l in 1:nl
                out[p, l] = T(sol_p[l])
            end
        end
        return out
    end

    n_tot = nb * nl
    D_cyc = zeros(W, n_tot, n_tot)
    b_vec = zeros(W, n_tot)
    j_tot = Vector{W}(undef, n_tot)
    for k in 1:n_steps
        dt_k = dt_vec[k]
        sp_k = s_pos_vec[k]
        sn_k = s_neg_vec[k]
        if method === :split
            R_mat = _vertical_transport_matrix_split(col, W, sp_k, sn_k) .* dt_k
            b_next = Vector{W}(undef, n_tot)
            for l in 1:nl
                rz_l = rz_vec[l]
                Bl = _to_onebased_matrix(W, compartmental_operator(col.base, layer_envs_cycle[r_ax[l], c_ax[k]]))
                Bl .*= rz_l
                P_l, D_l, Psi_l = _expm_step_operators(Bl, dt_k)
                off = (l - 1) * nb
                @inbounds for j in 1:nb, i in 1:nb
                    R_mat[off + i, off + j] += D_l[i, j]
                end
                b_slice = W[b_vec[off + i] for i in 1:nb]
                j_slice = W[lit_vec[k] * w_in[l] * u_base[i] for i in 1:nb]
                bl_out = P_l * b_slice .+ Psi_l * j_slice
                @inbounds for i in 1:nb
                    b_next[off + i] = bl_out[i]
                end
            end
            _apply_pool_transport_inv!(R_mat, col, dt_k, sp_k, sn_k)
            _apply_pool_transport_inv!(b_next, col, dt_k, sp_k, sn_k)
            D_cyc = R_mat .+ D_cyc .+ R_mat * D_cyc
            b_vec = b_next
        else
            M_k = _vertical_transport_matrix_split(col, W, sp_k, sn_k)
            for l in 1:nl
                rz_l = rz_vec[l]
                Bl = _to_onebased_matrix(W, compartmental_operator(col.base, layer_envs_cycle[r_ax[l], c_ax[k]]))
                off = (l - 1) * nb
                @inbounds for j in 1:nb
                    j_tot[off + j] = lit_vec[k] * w_in[l] * u_base[j]
                    for i in 1:nb
                        M_k[off + i, off + j] += rz_l * Bl[i, j]
                    end
                end
            end
            P_k, D_k, Psi_k = _expm_step_operators(M_k, dt_k)
            D_cyc = D_k .+ D_cyc .+ D_k * D_cyc
            b_vec = P_k * b_vec .+ Psi_k * j_tot
        end
    end
    sol_w = if all(is_exact_zero_scalar, b_vec)
        zeros(W, n_tot)
    else
        _safe_linear_solve(
            .-D_cyc, b_vec,
            "periodic_steady_state_column monodromy defect is singular; no unique periodic equilibrium exists",
        )
    end
    sol = T === W ? sol_w : T.(sol_w)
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
        lambda_decay=..., seconds_per_unit=one(eltype(col.dz)), include_gate=nothing)

Compute steady-state 1D vertical profiles and column-integrated carbon, respiration,
mean-age, radiocarbon (`Δ¹⁴C` of both bulk stock and respired `CO₂`), surviving
activation-energy (`Ē_a`), validity masks (`has_stock`, `has_respiration`), and
`bottom_leaching` diagnostics for `col` under stationary `layer_envs::AbstractVector` or
cycle-averaged `layer_envs_cycle::AbstractMatrix` (`(nlayers, nsteps)`, matching Jacobs,
Geyman, & Frankenberg 2026 PNAS Eq. 13).

For cycle-averaged advection, downward (`max(v, 0)`) and upward (`max(-v, 0)`) upwind donor
rates are averaged separately so seasonally reversing velocities preserve net exchange.
Under `bottom_boundary === :free_drainage`, upward bottom velocity incurs zero inflow from
below `z_max`, and `transit_time = total_stock / mean_litter_flux` reports the total-exit
(respiration plus leaching) mean transit time. Radiocarbon `Δ¹⁴C` assumes constant pre-bomb
atmospheric `F_atm = 1` with default `lambda_decay = 0.00012096809 / 31557600 s⁻¹`
(`≈ ln(2) / 5730 yr`). Boolean masks `has_stock` and `has_respiration` record unit-input
structural reachability; unreachable layers report `NaN` for stock- or respiration-normalized
ratios (`F¹⁴C`, `Δ¹⁴C`, ages, `Ē_a`). Passing `include_gate = nothing` uses each base model's
default (`true` for [`CompartmentalCascade`](@ref), `false` for [`DisorderedSoilModel`](@ref));
pass an explicit `Bool` when comparing effective activation energies across model families.
"""
function column_profile_diagnostics(
    col::VerticalSoilColumn{FT},
    layer_envs::AbstractVector{<:SoilEnvironment},
    mean_litter_flux::Real;
    advection_scale::Real = one(FT),
    lambda_decay::Real = (oftype(primal_value(FT(1)), 12096809) / oftype(primal_value(FT(1)), 100000000000)) /
                         oftype(primal_value(FT(1)), 31557600),
    seconds_per_unit::Real = one(FT),
    include_gate::Union{Nothing,Bool} = nothing,
) where {FT}
    nl = nlayers(col)
    length(layer_envs) == nl ||
        throw(DimensionMismatch("layer_envs must have length $nl"))
    mat_envs = reshape(_to_onebased_vector(layer_envs), nl, 1)
    return column_profile_diagnostics(
        col, mat_envs, mean_litter_flux;
        dts = [one(FT)],
        advection_scales = [advection_scale],
        lambda_decay = lambda_decay,
        seconds_per_unit = seconds_per_unit,
        include_gate = include_gate,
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
    include_gate::Union{Nothing,Bool} = nothing,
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
    W = _work_scalar_type(T)

    w_time = if dts === nothing
        fill(inv(W(primal_float_type(W)(n_steps))), n_steps)
    else
        length(dts) == n_steps || throw(DimensionMismatch("dts must have length $n_steps"))
        all(x -> primal_value(x) > 0, dts) || throw(ArgumentError("all dts must be positive"))
        dt_v = _to_onebased_vector(W, dts)
        dt_v ./ sum(dt_v)
    end

    s_pos_bar, s_neg_bar = if advection_scales === nothing
        one(W), zero(W)
    else
        length(advection_scales) == n_steps ||
            throw(DimensionMismatch("advection_scales must have length $n_steps"))
        adv_idx = collect(eachindex(advection_scales))
        sp = zero(W)
        sn = zero(W)
        @inbounds for k in 1:n_steps
            sv_k = W(advection_scales[adv_idx[k]])
            sp_k, sn_k = _split_signed(sv_k)
            sp += w_time[k] * sp_k
            sn += w_time[k] * sn_k
        end
        sp, sn
    end

    nb = npools(col.base)
    u_base = _to_onebased_vector(W, pool_input_fractions(col.base))
    lam_w = W(lambda_decay)
    spu_t = T(seconds_per_unit)
    lit_t = T(mean_litter_flux)

    ea_num_mat = zeros(W, nb, nl)
    ea_unw_mat = zeros(W, nb, nl)
    k_wsum_mat = zeros(W, nb, nl)
    z1_mat_w = Matrix{W}(undef, nb, nl)
    z2_mat_w = Matrix{W}(undef, nb, nl)
    zrad_mat_w = Matrix{W}(undef, nb, nl)
    r_resp_mat_w = zeros(W, nb, nl)

    eval_ea(e_lk) = include_gate === nothing ?
        pool_activation_energies(col.base, e_lk) :
        pool_activation_energies(col.base, e_lk; include_gate = include_gate)

    if is_diagonal_pool_model(col.base)
        for k in 1:n_steps
            wk = w_time[k]
            for l in 1:nl
                rz_l = _layer_depth_scale(col, W, l)
                env_lk = layer_envs_cycle[r_ax[l], c_ax[k]]
                ea_lk = eval_ea(env_lk)
                ea_idx = collect(eachindex(ea_lk))
                Bl = compartmental_operator(col.base, env_lk)
                if Bl isa Diagonal
                    dv = Bl.diag
                    d_idx = collect(eachindex(dv))
                    @inbounds for p in 1:nb
                        k_pl = -rz_l * W(dv[d_idx[p]])
                        wk_k = wk * k_pl
                        ea_p = W(ea_lk[ea_idx[p]])
                        r_resp_mat_w[p, l] += wk_k
                        k_wsum_mat[p, l] += wk_k
                        ea_num_mat[p, l] += wk_k * ea_p
                        ea_unw_mat[p, l] += wk * ea_p
                    end
                else
                    ax = collect(axes(Bl, 1))
                    @inbounds for p in 1:nb
                        k_pl = -rz_l * W(Bl[ax[p], ax[p]])
                        wk_k = wk * k_pl
                        ea_p = W(ea_lk[ea_idx[p]])
                        r_resp_mat_w[p, l] += wk_k
                        k_wsum_mat[p, l] += wk_k
                        ea_num_mat[p, l] += wk_k * ea_p
                        ea_unw_mat[p, l] += wk * ea_p
                    end
                end
            end
        end
        r_leach_w = _bottom_leach_rate(col, W, s_pos_bar, s_neg_bar)
        dl = Vector{W}(undef, max(nl - 1, 0))
        d = Vector{W}(undef, nl)
        du = Vector{W}(undef, max(nl - 1, 0))
        k_l = Vector{W}(undef, nl)
        kl_rad = Vector{W}(undef, nl)
        u_p = Vector{W}(undef, nl)
        for p in 1:nb
            @inbounds for l in 1:nl
                k_l[l] = r_resp_mat_w[p, l]
                kl_rad[l] = k_l[l] + lam_w
                u_p[l] = W(col.input_weights[l]) * u_base[p]
            end
            if all(is_exact_zero_scalar, u_p)
                z1_p = zeros(W, nl)
                z2_p = zeros(W, nl)
                zr_p = zeros(W, nl)
            elseif nl == 1
                k_eff = k_l[1] + (col.mix_mask[p] ? r_leach_w : zero(W))
                primal_value(k_eff) > 0 ||
                    throw(DomainError(k_eff, "column_profile_diagnostics operator is singular for pool $p"))
                z1_p = W[u_p[1] / k_eff]
                z2_p = W[z1_p[1] / k_eff]
                zr_p = W[u_p[1] / (k_eff + lam_w)]
            else
                tri_0 = _build_pool_tridiagonal!(dl, d, du, col, k_l, p, s_pos_bar, s_neg_bar)
                z1_p = _safe_linear_solve(tri_0, u_p, "column_profile_diagnostics operator is singular for pool $p")
                z2_p = _safe_linear_solve(tri_0, z1_p, "column_profile_diagnostics operator is singular for pool $p")
                tri_r = _build_pool_tridiagonal!(dl, d, du, col, kl_rad, p, s_pos_bar, s_neg_bar)
                zr_p = _safe_linear_solve(tri_r, u_p, "column_profile_diagnostics radiocarbon operator is singular for pool $p")
            end
            @inbounds for l in 1:nl
                z1_mat_w[p, l] = z1_p[l]
                z2_mat_w[p, l] = z2_p[l]
                zrad_mat_w[p, l] = zr_p[l]
            end
        end
    else
        n_tot = nb * nl
        M_bar = _vertical_transport_matrix_split(col, W, s_pos_bar, s_neg_bar)
        for k in 1:n_steps
            wk = w_time[k]
            for l in 1:nl
                rz_l = _layer_depth_scale(col, W, l)
                env_lk = layer_envs_cycle[r_ax[l], c_ax[k]]
                ea_lk = eval_ea(env_lk)
                ea_idx = collect(eachindex(ea_lk))
                Bl = compartmental_operator(col.base, env_lk)
                b_ax1 = collect(axes(Bl, 1))
                b_ax2 = collect(axes(Bl, 2))
                offset = (l - 1) * nb
                @inbounds for j in 1:nb
                    k_diag = -rz_l * W(Bl[b_ax1[j], b_ax2[j]])
                    wk_k = wk * k_diag
                    ea_j = W(ea_lk[ea_idx[j]])
                    k_wsum_mat[j, l] += wk_k
                    ea_num_mat[j, l] += wk_k * ea_j
                    ea_unw_mat[j, l] += wk * ea_j
                    col_sum = zero(W)
                    for i in 1:nb
                        val = wk * rz_l * W(Bl[b_ax1[i], b_ax2[j]])
                        M_bar[offset + i, offset + j] += val
                        col_sum += val
                    end
                    r_resp_mat_w[j, l] += primal_max(-col_sum, zero(W))
                end
            end
        end
        u_col = Vector{W}(undef, n_tot)
        @inbounds for l in 1:nl, p in 1:nb
            u_col[(l - 1) * nb + p] = W(col.input_weights[l]) * u_base[p]
        end
        neg_M = .-M_bar
        z1_v = _safe_linear_solve(neg_M, u_col, "column_profile_diagnostics operator is singular")
        z2_v = _safe_linear_solve(neg_M, z1_v, "column_profile_diagnostics operator is singular")
        zr_v = _safe_linear_solve(
            lam_w * Matrix{W}(I, n_tot, n_tot) - M_bar, u_col,
            "column_profile_diagnostics radiocarbon operator is singular",
        )
        z1_mat_w .= reshape(z1_v, nb, nl)
        z2_mat_w .= reshape(z2_v, nb, nl)
        zrad_mat_w .= reshape(zr_v, nb, nl)
    end

    z1_mat = T === W ? z1_mat_w : T.(z1_mat_w)
    z2_mat = T === W ? z2_mat_w : T.(z2_mat_w)
    zrad_mat = T === W ? zrad_mat_w : T.(zrad_mat_w)
    r_resp_mat = T === W ? r_resp_mat_w : T.(r_resp_mat_w)

    ea_bar = Matrix{T}(undef, nb, nl)
    @inbounds for l in 1:nl, p in 1:nb
        ea_bar[p, l] = T(primal_value(k_wsum_mat[p, l]) > 0 ?
            (ea_num_mat[p, l] / k_wsum_mat[p, l]) : ea_unw_mat[p, l])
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

    has_stock = Bool[primal_value(z1_layer[l]) > 0 for l in 1:nl]
    has_respiration = Bool[primal_value(resp_unit_layer[l]) > 0 for l in 1:nl]
    nan_t = T(P(NaN))

    layer_stock = lit_t .* z1_layer
    soc_density = T[layer_stock[l] / T(col.dz[l]) for l in 1:nl]
    layer_respiration = (lit_t * spu_t) .* resp_unit_layer
    specific_respiration = T[
        has_stock[l] ? (resp_unit_layer[l] / z1_layer[l]) * spu_t : nan_t
        for l in 1:nl
    ]
    bulk_f14c = T[
        has_stock[l] ? zr_layer[l] / z1_layer[l] : nan_t
        for l in 1:nl
    ]
    respired_f14c = T[
        has_respiration[l] ? resp_rad_unit_layer[l] / resp_unit_layer[l] : nan_t
        for l in 1:nl
    ]
    thousand = T(_srat(P, _SOIL_DEFAULTS.permil_scale))
    bulk_delta14c = T[has_stock[l] ? thousand * (bulk_f14c[l] - one(T)) : nan_t for l in 1:nl]
    respired_delta14c = T[has_respiration[l] ? thousand * (respired_f14c[l] - one(T)) : nan_t for l in 1:nl]

    layer_mean_age = T[
        has_stock[l] ? (z2_layer[l] / z1_layer[l]) / spu_t : nan_t
        for l in 1:nl
    ]
    layer_respired_age = T[
        has_respiration[l] ? (resp_age_unit_layer[l] / resp_unit_layer[l]) / spu_t : nan_t
        for l in 1:nl
    ]
    mean_ea_stock = T[
        has_stock[l] ? ea_stock_num[l] / z1_layer[l] : nan_t
        for l in 1:nl
    ]
    mean_ea_respired = T[
        has_respiration[l] ? ea_resp_num[l] / resp_unit_layer[l] : nan_t
        for l in 1:nl
    ]

    r_leach_t = T(_bottom_leach_rate(col, W, s_pos_bar, s_neg_bar))
    leach_unit = zero(T)
    if col.bottom_boundary === :free_drainage
        @inbounds for p in 1:nb
            col.mix_mask[p] || continue
            leach_unit += r_leach_t * z1_mat[p, nl]
        end
    end
    bottom_leaching = (lit_t * spu_t) * leach_unit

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

    has_tot_stock = primal_value(s1_tot) > 0
    has_tot_resp = primal_value(resp_tot_unit) > 0
    transit_time = s1_tot / spu_t
    mean_age = has_tot_stock ? (s2_tot / s1_tot) / spu_t : nan_t
    age_amplification = has_tot_stock ? s2_tot / (s1_tot * s1_tot) : nan_t
    bulk_f14c_tot = has_tot_stock ? sr_tot / s1_tot : nan_t
    resp_f14c_tot = has_tot_resp ? resp_rad_tot / resp_tot_unit : nan_t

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
        has_stock,
        has_respiration,
        bottom_leaching,
        total_stock,
        top1m_stock,
        sub1m_stock,
        transit_time,
        mean_age,
        age_amplification,
        bulk_delta14c_total = has_tot_stock ? thousand * (bulk_f14c_tot - one(T)) : nan_t,
        respired_delta14c_total = has_tot_resp ? thousand * (resp_f14c_tot - one(T)) : nan_t,
    )
end
