"""
    VerticalSoilColumn(; base, dz, diffusivity, advection=zero(eltype(dz)),
        input_weights=nothing, input_efolding=nothing, mix_mask=nothing)

Couple `length(dz)` soil layers, each holding an ``n``-pool [`CompartmentalCascade`](@ref)
`base` in areal carbon units [kgC m⁻²], through conservative finite-volume Fickian
bioturbation/cryoturbation (`diffusivity` [m² s⁻¹]) and optional first-order upwind
advection (`advection` [m s⁻¹]) with zero-flux top and bottom boundaries.

Every column of [`vertical_transport_matrix`](@ref) sums to exact zero (`sum(V; dims=1) == 0`),
and all off-diagonal entries remain nonnegative for arbitrary cell Péclet numbers.
State matrices have shape `(npools(base), nlayers)` with column `l` holding layer `l`.
"""
struct VerticalSoilColumn{
    FT<:Real,
    M<:CompartmentalCascade{FT},
} <: AbstractSoilBGCModel
    base::M
    dz::Vector{FT}
    zc::Vector{FT}
    input_weights::Vector{FT}
    diffusivity::Vector{FT}
    advection::Vector{FT}
    mix_mask::Vector{Bool}
end

function VerticalSoilColumn(;
    base::CompartmentalCascade{FT},
    dz::AbstractVector{<:Real},
    diffusivity::Union{Real,AbstractVector{<:Real}},
    advection::Union{Real,AbstractVector{<:Real}} = zero(FT),
    input_weights::Union{Nothing,AbstractVector{<:Real}} = nothing,
    input_efolding::Union{Nothing,Real} = nothing,
    mix_mask::Union{Nothing,AbstractVector{Bool}} = nothing,
) where {FT<:Real}
    require_same_precision(VerticalSoilColumn, base, dz, diffusivity, advection)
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
        require_same_precision(VerticalSoilColumn, base, input_efolding)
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

    nb = npools(base)
    mask = mix_mask === nothing ? fill(true, nb) : collect(mix_mask)
    length(mask) == nb ||
        throw(DimensionMismatch("mix_mask must have length $nb"))

    return VerticalSoilColumn{FT,typeof(base)}(base, dz_vec, zc_vec, w_vec, d_vec, v_vec, mask)
end

"""
    nlayers(col::VerticalSoilColumn)

Return the number of vertical soil layers in `col`.
"""
@inline nlayers(col::VerticalSoilColumn) = length(col.dz)

"""
    vertical_transport_matrix(col::VerticalSoilColumn)

Assemble the ``(n_p n_l) \\times (n_p n_l)`` conservative vertical mixing and upwind
advection matrix ``\\mathbf{V}`` [s⁻¹] in layer-major ordering `(pool, layer)`.
"""
function vertical_transport_matrix(col::VerticalSoilColumn{FT}) where {FT}
    nb = npools(col.base)
    nl = nlayers(col)
    V = zeros(FT, nb * nl, nb * nl)
    @inbounds for l in 1:(nl - 1)
        dz_gap = col.zc[l + 1] - col.zc[l]
        g = col.diffusivity[l] / dz_gap
        v_face = col.advection[l]
        v_down = primal_max(v_face, zero(FT))
        v_up = primal_max(-v_face, zero(FT))
        r_down = (g + v_down) / col.dz[l]
        r_up = (g + v_up) / col.dz[l + 1]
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
    column_operator(col::VerticalSoilColumn, layer_envs::AbstractVector{<:SoilEnvironment})

Assemble the full ``(n_p n_l) \\times (n_p n_l)`` coupled decomposition-plus-transport
matrix ``\\mathrm{blockdiag}(\\mathbf{B}_1, \\dots, \\mathbf{B}_{n_l}) + \\mathbf{V}`` [s⁻¹].
"""
function column_operator(
    col::VerticalSoilColumn,
    layer_envs::AbstractVector{<:SoilEnvironment},
)
    require_same_precision(column_operator, col, layer_envs)
    nl = nlayers(col)
    length(layer_envs) == nl ||
        throw(DimensionMismatch("layer_envs must have length $nl"))
    nb = npools(col.base)
    B1 = compartmental_operator(col.base, first(layer_envs))
    V = vertical_transport_matrix(col)
    T = promote_type(eltype(B1), eltype(V))
    M = T.(V)
    env_idx = collect(eachindex(layer_envs))
    @inbounds for l in 1:nl
        Bl = Matrix(compartmental_operator(col.base, layer_envs[env_idx[l]]))
        offset = (l - 1) * nb
        for j in 1:nb, i in 1:nb
            M[offset + i, offset + j] += Bl[i, j]
        end
    end
    return M
end

"""
    steady_state_column(col::VerticalSoilColumn, layer_envs::AbstractVector{<:SoilEnvironment},
        total_litter_flux::Real)

Solve equilibrium layer carbon matrix `(npools, nlayers)` [kgC m⁻²] for `col` under
stationary `layer_envs` and column-integrated `total_litter_flux` [kgC m⁻² s⁻¹].
"""
function steady_state_column(
    col::VerticalSoilColumn,
    layer_envs::AbstractVector{<:SoilEnvironment},
    total_litter_flux::Real,
)
    require_same_precision(steady_state_column, col, layer_envs, total_litter_flux)
    M = column_operator(col, layer_envs)
    nb = npools(col.base)
    nl = nlayers(col)
    u_base = collect(col.base.input_fractions)
    rhs = Vector{eltype(M)}(undef, nb * nl)
    @inbounds for l in 1:nl, p in 1:nb
        rhs[(l - 1) * nb + p] = total_litter_flux * col.input_weights[l] * u_base[p]
    end
    sol = (-M) \ rhs
    return reshape(sol, nb, nl)
end

"""
    step_soil_column!(c_next::AbstractMatrix, col::VerticalSoilColumn, c_curr::AbstractMatrix,
        layer_envs::AbstractVector{<:SoilEnvironment}, total_litter_flux::Real, dt::Real)

Advance areal carbon matrix `c_curr` (`(npools, nlayers)` [kgC m⁻²]) over `dt` [s]
using operator splitting: exact per-layer decomposition followed by unconditionally
stable backward-Euler tridiagonal vertical transport, returning `(c_next, rh_total)`.
"""
function step_soil_column!(
    c_next::AbstractMatrix{T},
    col::VerticalSoilColumn,
    c_curr::AbstractMatrix{<:Real},
    layer_envs::AbstractVector{<:SoilEnvironment},
    total_litter_flux::Real,
    dt::Real,
) where {T<:Real}
    require_same_precision(step_soil_column!, c_next, col, c_curr, layer_envs, total_litter_flux, dt)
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
    b_ax = axes(col.base.base_rates, 1)
    tmp_curr = similar(col.base.base_rates, T)
    tmp_next = similar(col.base.base_rates, T)
    r_idx = collect(r_ax)
    c_idx = collect(c_ax)
    b_idx = collect(b_ax)

    for l in 1:nl
        @inbounds for p in 1:nb
            tmp_curr[b_idx[p]] = T(c_curr[r_idx[p], c_idx[l]])
        end
        lit_l = total_litter_flux * col.input_weights[l]
        _, rh_l = step_soil_carbon!(tmp_next, col.base, tmp_curr, layer_envs[env_idx[l]], lit_l, dt)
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
        for p in 1:nb
            col.mix_mask[p] || continue
            fill!(d, one(T))
            @inbounds for l in 1:(nl - 1)
                dz_gap = col.zc[l + 1] - col.zc[l]
                g = col.diffusivity[l] / dz_gap
                v_face = col.advection[l]
                v_down = primal_max(v_face, zero(T))
                v_up = primal_max(-v_face, zero(T))
                r_down = T((g + v_down) / col.dz[l] * dt)
                r_up = T((g + v_up) / col.dz[l + 1] * dt)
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
