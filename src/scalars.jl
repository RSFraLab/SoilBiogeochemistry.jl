const UnsupportedDiscreteScalar = Union{Bool, Integer, Rational, AbstractIrrational}

"""
    primal_float_type(::Type{T}) where {T<:Real}

Return the underlying floating-point precision type (`Float32`, `Float64`, `BigFloat`)
carried by continuous scalar or dual-number type `T`.
"""
@inline primal_float_type(::Type{T}) where {T<:AbstractFloat} = T
@inline function primal_float_type(::Type{T}) where {T<:Real}
    if fieldcount(T) > 0 && fieldtype(T, 1) <: Real && fieldtype(T, 1) !== T
        return primal_float_type(fieldtype(T, 1))
    end
    return T
end

"""
    primal_value(x::Real)

Extract the floating-point primal value of continuous scalar `x` (identity on
`AbstractFloat`, value part on dual numbers).
"""
@inline primal_value(x::AbstractFloat) = x
@inline function primal_value(x::T) where {T<:Real}
    if is_continuous_scalar(T) && fieldcount(T) > 0 && fieldtype(T, 1) <: Real && fieldtype(T, 1) !== T
        return primal_value(getfield(x, 1))
    end
    throw(MethodError(primal_value, (x,)))
end

@inline is_continuous_scalar(::Type{T}) where {T<:Real} =
    !(T <: UnsupportedDiscreteScalar) && !(primal_float_type(T) <: UnsupportedDiscreteScalar)

@inline _component_finite(x::AbstractFloat) = isfinite(x)
@inline _component_finite(x::Real) = is_finite_scalar(x)
@inline _component_finite(x::Tuple) = all(_component_finite, x)
@inline _component_finite(x::AbstractArray) = all(_component_finite, x)
@inline _component_finite(::Union{Type,Symbol,Module}) = true
@inline _component_finite(x) =
    isstructtype(typeof(x)) && !ismutabletype(typeof(x)) && fieldcount(typeof(x)) > 0 ?
        _fields_finite(x) : true

@generated function _fields_finite(x::T) where {T}
    nf = fieldcount(T)
    nf == 0 && return :(true)
    checks = [:(!isdefined(x, $i) || _component_finite(getfield(x, $i))) for i in 1:nf]
    return Expr(:&&, checks...)
end

"""
    is_finite_scalar(x::Real) -> Bool

Return `true` when continuous scalar `x` has finite primal value and finite derivative
components across arbitrarily nested dual numbers.
"""
@inline is_finite_scalar(x::AbstractFloat) = isfinite(x)
@inline function is_finite_scalar(x::T) where {T<:Real}
    is_continuous_scalar(T) || return isfinite(x)
    if isstructtype(T) && fieldcount(T) > 0
        return _fields_finite(x)
    end
    return isfinite(x)
end

@inline _component_zero(x::AbstractFloat) = iszero(x)
@inline _component_zero(x::Real) = is_exact_zero_scalar(x)
@inline _component_zero(x::Tuple) = all(_component_zero, x)
@inline _component_zero(x::AbstractArray) = all(_component_zero, x)
@inline _component_zero(::Union{Type,Symbol,Module}) = true
@inline _component_zero(x) =
    isstructtype(typeof(x)) && !ismutabletype(typeof(x)) && fieldcount(typeof(x)) > 0 ?
        _fields_zero(x) : true

@generated function _fields_zero(x::T) where {T}
    nf = fieldcount(T)
    nf == 0 && return :(true)
    checks = [:(!isdefined(x, $i) || _component_zero(getfield(x, $i))) for i in 1:nf]
    return Expr(:&&, checks...)
end

"""
    is_exact_zero_scalar(x::Real) -> Bool

Return `true` when `x` is identically zero in its primal value and in every nested
derivative component, preventing primal-zero shortcuts from discarding active tangents.
"""
@inline is_exact_zero_scalar(x::AbstractFloat) = iszero(x)
@inline function is_exact_zero_scalar(x::T) where {T<:Real}
    is_continuous_scalar(T) || return iszero(x)
    if isstructtype(T) && fieldcount(T) > 0
        return _fields_zero(x)
    end
    return iszero(x)
end

function runtime_precision_type(x)
    T = typeof(x)
    T <: AbstractFloat && return T
    T <: Real && return is_continuous_scalar(T) ? primal_float_type(T) : Nothing
    if x isa AbstractArray
        E = eltype(T)
        if isconcretetype(E)
            return precision_type(E)
        end
        P = Nothing
        for item in x
            P = combined_precision(P, runtime_precision_type(item))
            P === Missing && return Missing
        end
        return P
    end
    isstructtype(T) || return Nothing
    P = Nothing
    for i in 1:fieldcount(T)
        isdefined(x, i) || continue
        P = combined_precision(P, runtime_precision_type(getfield(x, i)))
        P === Missing && return Missing
    end
    return P
end

@inline compatible_scalar(::Type{A}, ::Type{B}) where {A<:AbstractFloat,B<:AbstractFloat} = A === B
@inline compatible_scalar(::Type{A}, ::Type{B}) where {A<:Real,B<:Real} =
    is_continuous_scalar(A) && is_continuous_scalar(B) &&
    primal_float_type(A) === primal_float_type(B)

@inline compatible_scalars(x::Real) = is_continuous_scalar(typeof(x))
@inline compatible_scalars(x::Real, y::Real) = compatible_scalar(typeof(x), typeof(y))
@inline compatible_scalars(x::Real, y::Real, z::Real, rest::Real...) =
    compatible_scalar(typeof(x), typeof(y)) && compatible_scalars(y, z, rest...)

@inline function promote_compatible(ctor, x::Real, rest::Real...)
    compatible_scalars(x, rest...) || throw(MethodError(ctor, (x, rest...)))
    return promote(x, rest...)
end

@inline scalar_type(ctor, x::Real...) = typeof(first(promote_compatible(ctor, x...)))

@inline function _work_scalar_type(::Type{T}) where {T<:Real}
    primal_float_type(T) === Float32 || return T
    W = promote_type(T, Float64)
    return isconcretetype(W) ? W : T
end

@inline function continuous_fields(::Type{FT}, S, fields::Tuple) where {FT<:Real}
    is_continuous_scalar(FT) || throw(MethodError(S, fields))
    for x in fields
        if x isa UnsupportedDiscreteScalar
            throw(MethodError(S, fields))
        elseif x isa Real
            compatible_scalar(FT, typeof(x)) || throw(MethodError(S, fields))
            is_finite_scalar(x) || throw(ArgumentError("$S parameters must be finite"))
        end
    end
    return fields
end

function precision_type(::Type{T}) where {T}
    T <: AbstractFloat && return T
    T <: Real && return is_continuous_scalar(T) ? primal_float_type(T) : Nothing
    T <: AbstractArray && return precision_type(eltype(T))
    (isconcretetype(T) && isstructtype(T)) || return Nothing
    P = Nothing
    for F in fieldtypes(T)
        P = combined_precision(P, precision_type(F))
    end
    return P
end

combined_precision(::Type{A}, ::Type{B}) where {A,B} =
    A === Nothing ? B : B === Nothing ? A : A === B ? A : Missing

@generated function same_precision(args...)
    P = Nothing
    for T in args
        P = combined_precision(P, precision_type(T))
    end
    return P !== Missing
end

"""
    require_same_precision(f, args...)

Verify at compile time that all continuous scalars reachable inside `args` share one
underlying floating-point precision (`Float32`, `Float64`, `BigFloat`), throwing
`MethodError(f, args)` otherwise.
"""
@inline function require_same_precision(f, args...)
    same_precision(args...) || throw(MethodError(f, args))
    return nothing
end

@inline function primal_max(a::Real, b::Real)
    T = promote_type(typeof(a), typeof(b))
    return primal_value(a) >= primal_value(b) ? T(a) : T(b)
end
@inline function primal_min(a::Real, b::Real)
    T = promote_type(typeof(a), typeof(b))
    return primal_value(a) <= primal_value(b) ? T(a) : T(b)
end
@inline primal_clamp(x, lo, hi) = primal_min(primal_max(x, lo), hi)

"""
    decay_fraction(rate, dt)

Compute the discrete exponential decay fraction ``1 - \\exp(-\\mathrm{rate} \\, \\Delta t)``
via `-expm1(-rate * dt)` so slow pools (`rate * dt ≪ 1`) retain full floating-point
significand precision in `Float32`, `Float64`, and dual-number arithmetic.
"""
@inline function decay_fraction(rate::Real, dt::Real)
    require_same_precision(decay_fraction, rate, dt)
    x = rate * dt
    return -expm1(-x)
end

function _to_onebased_vector(v::AbstractVector{T}) where {T}
    out = Vector{T}(undef, length(v))
    for (k, i) in enumerate(eachindex(v))
        @inbounds out[k] = v[i]
    end
    return out
end

function _to_onebased_vector(::Type{T}, v::AbstractVector) where {T}
    out = Vector{T}(undef, length(v))
    for (k, i) in enumerate(eachindex(v))
        @inbounds out[k] = T(v[i])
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

function _wrap_like_vector(template::AbstractVector, sol::AbstractVector{S}) where {S}
    out = similar(template, S)
    for (k, i) in enumerate(eachindex(out))
        @inbounds out[i] = sol[k]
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

@inline function _root_array(a::AbstractArray)
    p = parent(a)
    while p !== a
        a = p
        p = parent(a)
    end
    return a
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

@inline _srat(::Type{P}, r::Rational{<:Integer}) where {P<:Real} =
    primal_float_type(P)(numerator(r)) / primal_float_type(P)(denominator(r))

function _toml_dec_rat(x::Real)
    s = lowercase(string(Float64(x)))
    parts_e = split(s, 'e')
    mant = parts_e[1]
    exp10 = length(parts_e) == 2 ? parse(Int, parts_e[2]) : 0
    parts_d = split(mant, '.')
    ip = parts_d[1]
    fp = length(parts_d) == 2 ? parts_d[2] : ""
    num = parse(Int128, ip * fp)
    k = length(fp) - exp10
    if k >= 0
        return num // (Int128(10) ^ k)
    end
    return (num * (Int128(10) ^ (-k))) // Int128(1)
end

const _SOIL_DEFAULTS = let raw = TOML.parsefile(
        joinpath(dirname(@__DIR__), "params", "trendy_v15_soil_reference.toml"),
    )
    cst = raw["constants"]
    num = raw["numerical"]
    sdg = raw["temperature"]["sdgvm_eot"]
    pfg = raw["temperature"]["pnas_freezing_gate"]
    cen_w = raw["moisture"]["century_wfps"]
    dbell = raw["moisture"]["climaland_diffusive_bell"]
    cen_c = raw["cascades"]["century_3pool_source"]
    rot_c = raw["cascades"]["rothc_4pool"]
    dk_can = raw["disordered_kinetics"]["pnas_2026"]
    dk_ill = raw["disordered_kinetics"]["pnas_2026_illustration"]
    dk_cru = raw["disordered_kinetics"]["pnas_2026_cru_global_fit"]
    dk_blo = raw["disordered_kinetics"]["pnas_2026_blodgett_cru_fit"]
    dk_xi = raw["disordered_kinetics"]["xi_curves"]
    ndef = raw["nitrogen"]["defaults"]
    nenv = raw["nitrogen"]["env_scalars"]
    nnum = raw["nitrogen"]["numerical"]
    (
        seconds_per_year = _toml_dec_rat(cst["seconds_per_year"]),
        seconds_per_year_f64 = Float64(cst["seconds_per_year"]),
        gas_constant_kj = _toml_dec_rat(cst["gas_constant_kj"]),
        freezing_point = _toml_dec_rat(cst["freezing_point"]),
        freezing_point_f64 = Float64(cst["freezing_point"]),
        permil_scale = _toml_dec_rat(cst["permil_scale"]),
        cm2_to_m2 = _toml_dec_rat(cst["cm2_to_m2"]),
        mm_to_m = _toml_dec_rat(cst["mm_to_m"]),
        q10_decade_k = _toml_dec_rat(cst["q10_decade_k"]),
        phi1_taylor_cutoff = _toml_dec_rat(num["phi1_taylor_cutoff"]),
        expm_norm_half = _toml_dec_rat(num["expm_norm_half"]),
        fd_temp_step_f32 = Float32(num["fd_temp_step_f32"]),
        fd_temp_step_f64 = Float64(num["fd_temp_step_f64"]),
        uniform_rel_tol_f32 = Float32(num["uniform_rel_tol_f32"]),
        uniform_rel_tol_f64 = Float64(num["uniform_rel_tol_f64"]),
        uniform_floor_f32 = Float32(num["uniform_floor_f32"]),
        uniform_floor_f64 = Float64(num["uniform_floor_f64"]),
        probe_temps_k = Tuple(_toml_dec_rat(v) for v in num["probe_temps_k"]),
        sdgvm = (
            t_freeze_f64 = Float64(sdg["t_freeze"]),
            tc_max = _toml_dec_rat(sdg["tc_max"]),
            knot_1 = _toml_dec_rat(sdg["knot_1"]),
            knot_2 = _toml_dec_rat(sdg["knot_2"]),
            knot_3 = _toml_dec_rat(sdg["knot_3"]),
            knot_4 = _toml_dec_rat(sdg["knot_4"]),
            c0_seg1 = _toml_dec_rat(sdg["c0_seg1"]),
            slope_seg1 = _toml_dec_rat(sdg["slope_seg1"]),
            c0_seg2 = _toml_dec_rat(sdg["c0_seg2"]),
            slope_seg2 = _toml_dec_rat(sdg["slope_seg2"]),
            c0_seg3 = _toml_dec_rat(sdg["c0_seg3"]),
            slope_seg3 = _toml_dec_rat(sdg["slope_seg3"]),
            c0_seg4 = _toml_dec_rat(sdg["c0_seg4"]),
            slope_seg4 = _toml_dec_rat(sdg["slope_seg4"]),
            c0_seg5 = _toml_dec_rat(sdg["c0_seg5"]),
            slope_seg5 = Int128(round(Int, sdg["slope_seg5_num"])) // Int128(round(Int, sdg["slope_seg5_den"])),
        ),
        pnas_gate = (
            t_freeze = _toml_dec_rat(pfg["t_freeze"]),
            t_full = _toml_dec_rat(pfg["t_full"]),
            floor_log = _toml_dec_rat(pfg["floor_log"]),
        ),
        century_wfps = (
            w_opt_pct_f64 = Float64(cen_w["w_opt_pct"]),
            gauss_denom_f64 = Float64(cen_w["gauss_denom"]),
            quad_a2_f64 = Float64(cen_w["quad_a2"]),
            quad_a1_f64 = Float64(cen_w["quad_a1"]),
            quad_a0_f64 = Float64(cen_w["quad_a0"]),
        ),
        diffusive_bell = (
            theta_half_f64 = Float64(dbell["theta_half"]),
            d_oa = _toml_dec_rat(dbell["d_oa"]),
            o2_air_fraction = _toml_dec_rat(dbell["o2_air_fraction"]),
            porosity_exponent = Int128(4) // Int128(3),
            km_o2 = _toml_dec_rat(dbell["km_o2"]),
        ),
        century_cascade = (
            eftext_c0 = _toml_dec_rat(cen_c["eftext_c0"]),
            eftext_sand = _toml_dec_rat(cen_c["eftext_sand"]),
            p1co2_c0 = _toml_dec_rat(cen_c["p1co2_c0"]),
            p1co2_sand = _toml_dec_rat(cen_c["p1co2_sand"]),
            fps1s3_c0 = _toml_dec_rat(cen_c["fps1s3_c0"]),
            fps1s3_clay = _toml_dec_rat(cen_c["fps1s3_clay"]),
            fps2s3_c0 = _toml_dec_rat(cen_c["fps2s3_c0"]),
            fps2s3_clay = _toml_dec_rat(cen_c["fps2s3_clay"]),
            fps2s1_resp = _toml_dec_rat(cen_c["fps2s1_resp"]),
            fps3s1 = _toml_dec_rat(cen_c["fps3s1"]),
        ),
        rothc_cascade = (
            x_mult = _toml_dec_rat(rot_c["x_mult"]),
            x_c0 = _toml_dec_rat(rot_c["x_c0"]),
            x_amp = _toml_dec_rat(rot_c["x_amp"]),
            x_clay_exp = _toml_dec_rat(rot_c["x_clay_exp"]),
            f_bio_share = _toml_dec_rat(rot_c["f_bio_share"]),
            f_hum_share = _toml_dec_rat(rot_c["f_hum_share"]),
        ),
        pnas = (
            default_top_dz = _toml_dec_rat(dk_can["default_top_dz_m"]),
            default_bot_dz = _toml_dec_rat(dk_can["default_bot_dz_m"]),
            canonical = (
                mu_ea = _toml_dec_rat(dk_can["mu_ea_kj_mol"]),
                sigma_ea = _toml_dec_rat(dk_can["sigma_ea_kj_mol"]),
                tau_ref = _toml_dec_rat(dk_can["tau_ref_yr"]),
                t_ref = _toml_dec_rat(dk_can["t_ref_k"]),
                d_cm2_yr = _toml_dec_rat(dk_can["d_cm2_yr"]),
                v_mm_yr = _toml_dec_rat(dk_can["v_ref_mm_yr"]),
                root_fraction = _toml_dec_rat(dk_can["root_fraction"]),
                root_efolding = _toml_dec_rat(dk_can["root_efolding_m"]),
            ),
            illustration = (
                mu_ea = _toml_dec_rat(dk_ill["mu_ea_kj_mol"]),
                sigma_ea = _toml_dec_rat(dk_ill["sigma_ea_kj_mol"]),
                tau_ref = _toml_dec_rat(dk_ill["tau_ref_yr"]),
                t_ref = _toml_dec_rat(dk_ill["t_ref_k"]),
                d_cm2_yr = _toml_dec_rat(dk_can["d_cm2_yr"]),
                v_mm_yr = _toml_dec_rat(dk_can["v_ref_mm_yr"]),
                root_fraction = _toml_dec_rat(dk_can["root_fraction"]),
                root_efolding = _toml_dec_rat(dk_can["root_efolding_m"]),
            ),
            cru_global_fit = (
                mu_ea = _toml_dec_rat(dk_cru["mu_ea_kj_mol"]),
                sigma_ea = _toml_dec_rat(dk_cru["sigma_ea_kj_mol"]),
                tau_ref = _toml_dec_rat(dk_cru["tau_ref_yr"]),
                t_ref = _toml_dec_rat(dk_cru["t_ref_k"]),
                d_cm2_yr = _toml_dec_rat(dk_cru["d_cm2_yr"]),
                v_mm_yr = _toml_dec_rat(dk_cru["v_ref_mm_yr"]),
                root_fraction = _toml_dec_rat(dk_cru["root_fraction"]),
                root_efolding = _toml_dec_rat(dk_cru["root_efolding_m"]),
            ),
            blodgett_cru_fit = (
                mu_ea = _toml_dec_rat(dk_blo["mu_ea_kj_mol"]),
                sigma_ea = _toml_dec_rat(dk_blo["sigma_ea_kj_mol"]),
                tau_ref = _toml_dec_rat(dk_blo["tau_ref_yr"]),
                t_ref = _toml_dec_rat(dk_blo["t_ref_k"]),
                d_cm2_yr = _toml_dec_rat(dk_blo["d_cm2_yr"]),
                v_mm_yr = _toml_dec_rat(dk_blo["v_mm_yr"]),
                root_fraction = _toml_dec_rat(dk_blo["root_fraction"]),
                root_efolding = _toml_dec_rat(dk_blo["root_efolding_m"]),
            ),
            xi = (
                catanf_c1 = _toml_dec_rat(dk_xi["catanf_c1"]),
                catanf_c2 = _toml_dec_rat(dk_xi["catanf_c2"]),
                catanf_c3 = _toml_dec_rat(dk_xi["catanf_c3"]),
                catanf_c4 = _toml_dec_rat(dk_xi["catanf_c4"]),
                catanf_floor_scale = _toml_dec_rat(dk_xi["catanf_floor_scale"]),
                catanf_floor_tc = _toml_dec_rat(dk_xi["catanf_floor_tc"]),
                rothc_min_tc = _toml_dec_rat(dk_xi["rothc_min_tc"]),
                rothc_num = _toml_dec_rat(dk_xi["rothc_num"]),
                rothc_exp_num = _toml_dec_rat(dk_xi["rothc_exp_num"]),
                rothc_tc_shift = _toml_dec_rat(dk_xi["rothc_tc_shift"]),
            ),
        ),
        nitrogen = (
            cn_litter_default = _toml_dec_rat(ndef["cn_litter_default"]),
            immob_km_kg_m2 = _toml_dec_rat(ndef["immob_km_kg_m2"]),
            plant_uptake_km_kg_m2 = _toml_dec_rat(ndef["plant_uptake_km_kg_m2"]),
            root_uptake_efolding_m = _toml_dec_rat(ndef["root_uptake_efolding_m"]),
            humification_tau_s = _toml_dec_rat(ndef["humification_tau_s"]),
            deep_threshold_m = _toml_dec_rat(ndef["deep_threshold_m"]),
            ext_n_top_share = _toml_dec_rat(ndef["ext_n_top_share"]),
            t_ref_k = _toml_dec_rat(nenv["t_ref_k"]),
            freeze_ramp_width_k = _toml_dec_rat(nenv["freeze_ramp_width_k"]),
            uptake_q10 = _toml_dec_rat(nenv["uptake_q10"]),
            min_theta_sat = _toml_dec_rat(nenv["min_theta_sat"]),
            liq_uptake_half_sq = _toml_dec_rat(nenv["liq_uptake_half_sq"]),
            c_reg_f32 = Float32(nnum["c_reg_f32"]),
            c_reg_f64 = Float64(nnum["c_reg_f64"]),
            demand_reg_f32 = Float32(nnum["demand_reg_f32"]),
            demand_reg_f64 = Float64(nnum["demand_reg_f64"]),
            citardauq_rate_mult = _toml_dec_rat(nnum["citardauq_rate_mult"]),
            extra_min_km_mult = _toml_dec_rat(nnum["extra_min_km_mult"]),
            internal_ret_smooth = _toml_dec_rat(nnum["internal_ret_smooth"]),
        ),
    )
end

const _PHI2_COEFFS_F32 = Tuple(
    Float32((isodd(m) ? 1 : -1) // factorial(Int128(m + 1))) for m in 1:8
)

const _PHI2_COEFFS_F64 = Tuple(
    Float64((isodd(m) ? 1 : -1) // factorial(Int128(m + 1))) for m in 1:15
)

@inline function _phi1_and_complement(k::Real, dt::Real)
    x = k * dt
    T = typeof(x)
    P = primal_float_type(T)
    xp = abs(primal_value(x))
    if xp <= _srat(P, _SOIL_DEFAULTS.phi1_taylor_cutoff)
        om = if P === Float32
            x * evalpoly(x, _PHI2_COEFFS_F32)
        elseif P === Float64
            x * evalpoly(x, _PHI2_COEFFS_F64)
        else
            term = x / T(P(2))
            acc = term
            extra = 0
            tol = eps(P)
            for m in 1:256
                term = -(term * x) / T(P(m + 2))
                acc += term
                tp = abs(primal_value(term))
                ap = abs(primal_value(acc))
                if m >= 6 && (iszero(tp) || tp <= tol * max(ap, one(P)))
                    extra += 1
                    extra >= 4 && break
                end
            end
            acc
        end
        return one(T) - om, om
    end
    em = expm1(-x)
    phi1 = (-em) / x
    om = xp >= one(P) ? (one(T) - phi1) : (x + em) / x
    return phi1, om
end

"""
    phi1_decay(rate::Real, dt::Real)

Compute the dimensionless exponential-integrator factor
``\\varphi_1(-\\mathrm{rate}\\,\\Delta t) = (1 - \\exp(-\\mathrm{rate}\\,\\Delta t)) / (\\mathrm{rate}\\,\\Delta t)``
without subtractive cancellation across `rate * dt == 0`, small `rate * dt`, `Float32`,
`Float64`, `BigFloat`, and nested dual numbers.
"""
@inline function phi1_decay(rate::Real, dt::Real)
    require_same_precision(phi1_decay, rate, dt)
    phi1, _ = _phi1_and_complement(rate, dt)
    return phi1
end

"""
    expm_affine_operators(B::AbstractMatrix, dt::Real) -> (P_mat, D_mat, Psi_mat)

Compute the matrix exponential `P_mat = exp(B * dt)`, cancellation-free transition defect
`D_mat = exp(B * dt) - I`, and constant-input integral operator
`Psi_mat = dt * phi_1(B * dt) = ∫_0^dt exp(B * τ) dτ` via scaling and squaring with
precision-adaptive Taylor truncation across `Float32`, `Float64`, `BigFloat`, and dual numbers.
"""
function expm_affine_operators(B::AbstractMatrix{<:Real}, dt::Real)
    require_same_precision(expm_affine_operators, B, dt)
    (is_continuous_scalar(eltype(B)) && is_continuous_scalar(typeof(dt))) ||
        throw(MethodError(expm_affine_operators, (B, dt)))
    size(B, 1) == size(B, 2) ||
        throw(DimensionMismatch("B must be square, got size $(size(B))"))
    T = promote_type(eltype(B), typeof(dt))
    B_mat = B isa Matrix{T} ? B : _to_onebased_matrix(T, B)
    return _expm_step_operators(B_mat, T(dt))
end

"""
    expm_affine_step(B::AbstractMatrix, r_resp::AbstractVector, c0::AbstractVector,
        j::AbstractVector, dt::Real) -> (c_next, rh_mass)

Propagate the constant-input linear compartmental ODE ``\\mathrm{d}\\mathbf{c}/\\mathrm{d}t = \\mathbf{B}\\mathbf{c} + \\mathbf{j}``
over `dt` via scaling and squaring, returning `(c_next, rh_mass)` where
`rh_mass = r_resp' * ∫_0^dt c(τ) dτ` accumulates integrated respiration without subtractive
cancellation.
"""
function expm_affine_step(
    B::AbstractMatrix{<:Real},
    r_resp::AbstractVector{<:Real},
    c0::AbstractVector{<:Real},
    j::AbstractVector{<:Real},
    dt::Real,
)
    require_same_precision(expm_affine_step, B, r_resp, c0, j, dt)
    (
        is_continuous_scalar(eltype(B)) &&
        is_continuous_scalar(eltype(r_resp)) &&
        is_continuous_scalar(eltype(c0)) &&
        is_continuous_scalar(eltype(j)) &&
        is_continuous_scalar(typeof(dt))
    ) || throw(MethodError(expm_affine_step, (B, r_resp, c0, j, dt)))
    n = size(B, 1)
    size(B, 2) == n ||
        throw(DimensionMismatch("B must be square, got size $(size(B))"))
    length(r_resp) == n && length(c0) == n && length(j) == n ||
        throw(DimensionMismatch("r_resp, c0, and j must all have length $n"))
    T = promote_type(eltype(B), eltype(r_resp), eltype(c0), eltype(j), typeof(dt))
    B_mat = B isa Matrix{T} ? B : _to_onebased_matrix(T, B)
    r_vec = r_resp isa Vector{T} ? r_resp : _to_onebased_vector(T, r_resp)
    c_vec = c0 isa Vector{T} ? c0 : _to_onebased_vector(T, c0)
    j_vec = j isa Vector{T} ? j : _to_onebased_vector(T, j)
    return _expm_step_state(B_mat, r_vec, c_vec, j_vec, T(dt))
end

@inline function _phi1_decay(k::Real, dt::Real)
    phi1, _ = _phi1_and_complement(k, dt)
    return phi1
end

function _max_abs_primal(A::AbstractArray)
    P = primal_float_type(eltype(A))
    m = zero(P)
    @inbounds for x in A
        ax = abs(primal_value(x))
        ax > m && (m = ax)
    end
    return m
end

function _scaling_squaring_steps(B::AbstractMatrix{T}, dt::T) where {T<:Real}
    n = size(B, 1)
    size(B, 2) == n || throw(DimensionMismatch("B must be square, got size $(size(B))"))
    P = primal_float_type(T)
    is_finite_scalar(dt) || throw(DomainError(dt, "dt must be finite"))
    dt_p = abs(primal_value(dt))
    norm1 = zero(P)
    for j in axes(B, 2)
        cs = zero(P)
        @inbounds for i in axes(B, 1)
            bij = B[i, j]
            is_finite_scalar(bij) ||
                throw(DomainError(bij, "matrix B contains non-finite entry"))
            cs += abs(primal_value(bij)) * dt_p
        end
        isfinite(cs) ||
            throw(DomainError(dt, "matrix exponential scaling norm overflows floating-point range"))
        cs > norm1 && (norm1 = cs)
    end
    s = if norm1 <= _srat(P, _SOIL_DEFAULTS.expm_norm_half)
        0
    else
        lv = log2(norm1)
        (isfinite(lv) && lv < P(typemax(Int) - 2)) ||
            throw(DomainError(dt, "matrix exponential scaling norm overflows floating-point range"))
        max(0, ceil(Int, lv) + 1)
    end
    scale = ldexp(one(P), -s)
    (iszero(scale) || scale < floatmin(P)) &&
        throw(DomainError(dt, "matrix exponential scaling norm overflows floating-point exponent range"))
    return s, dt * T(scale), norm1
end

function _expm_step_operators(B::AbstractMatrix{T}, dt::T) where {T<:Real}
    n = size(B, 1)
    P = primal_float_type(T)
    s, h, _ = _scaling_squaring_steps(B, dt)
    A = B .* h
    D_mat = copy(A)
    Psi_mat = Matrix{T}(I, n, n) .+ (A ./ T(P(2)))
    A_pow = copy(A)
    if P === Float32 || P === Float64
        n_terms = P === Float32 ? 12 : 18
        for k in 2:n_terms
            A_pow = (A_pow * A) ./ T(P(k))
            D_mat .+= A_pow
            Psi_mat .+= A_pow ./ T(P(k + 1))
        end
    else
        tol = eps(P)
        extra = 0
        for k in 2:256
            A_pow = (A_pow * A) ./ T(P(k))
            D_mat .+= A_pow
            Psi_mat .+= A_pow ./ T(P(k + 1))
            ap = _max_abs_primal(A_pow)
            if k >= 6 && (iszero(ap) || ap <= tol * max(one(P), _max_abs_primal(D_mat)))
                extra += 1
                extra >= 4 && break
            end
        end
    end
    Psi_mat .*= h
    for _ in 1:s
        Psi_mat = Psi_mat .+ (Psi_mat .+ D_mat * Psi_mat)
        D_mat = D_mat .+ D_mat .+ D_mat * D_mat
    end
    P_mat = Matrix{T}(I, n, n) .+ D_mat
    return P_mat, D_mat, Psi_mat
end

function _expm_step_state(
    B::AbstractMatrix{T},
    r_resp::AbstractVector{T},
    c0::AbstractVector{T},
    j::AbstractVector{T},
    dt::T,
) where {T<:Real}
    n = size(B, 1)
    P = primal_float_type(T)
    s, h, norm1 = _scaling_squaring_steps(B, dt)
    A = B .* h
    D_mat = copy(A)
    A_pow = copy(A)
    v_c = copy(c0)
    ac_pow = copy(c0)
    v_j = copy(j)
    aj_pow = copy(j)
    q_j = j ./ T(P(2))

    if P === Float32 || P === Float64
        n_terms = P === Float32 ? 12 : 18
        for k in 1:n_terms
            if k >= 2
                A_pow = (A_pow * A) ./ T(P(k))
                D_mat .+= A_pow
            end
            ac_pow = (A * ac_pow) ./ T(P(k + 1))
            v_c .+= ac_pow
            aj_pow = (A * aj_pow) ./ T(P(k + 1))
            v_j .+= aj_pow
            q_j .+= aj_pow ./ T(P(k + 2))
        end
    else
        tol = eps(P)
        extra = 0
        for k in 1:256
            if k >= 2
                A_pow = (A_pow * A) ./ T(P(k))
                D_mat .+= A_pow
            end
            ac_pow = (A * ac_pow) ./ T(P(k + 1))
            v_c .+= ac_pow
            aj_pow = (A * aj_pow) ./ T(P(k + 1))
            v_j .+= aj_pow
            q_j .+= aj_pow ./ T(P(k + 2))
            ap = _max_abs_primal(A_pow)
            if k >= 6 && (iszero(ap) || ap <= tol * max(one(P), _max_abs_primal(D_mat)))
                extra += 1
                extra >= 4 && break
            end
        end
    end

    v_c .*= h
    v_j .*= h
    q_j .*= (h * h)
    t_curr = h
    for _ in 1:s
        q_j = q_j .+ (q_j .+ D_mat * q_j) .+ t_curr .* v_j
        v_j = v_j .+ (v_j .+ D_mat * v_j)
        v_c = v_c .+ (v_c .+ D_mat * v_c)
        D_mat = D_mat .+ D_mat .+ D_mat * D_mat
        t_curr = t_curr + t_curr
    end
    c_next = Vector{T}(undef, n)
    half_p = _srat(P, _SOIL_DEFAULTS.expm_norm_half)
    @inbounds for i in 1:n
        off_i = zero(T)
        for j_col in 1:n
            j_col == i && continue
            off_i += D_mat[i, j_col] * c0[j_col]
        end
        dii = D_mat[i, i]
        if primal_value(dii) <= -half_p
            c_next[i] = ((one(T) + dii) * c0[i] + off_i) + v_j[i]
        else
            c_next[i] = c0[i] + ((dii * c0[i] + off_i) + v_j[i])
        end
    end
    rh_mass = zero(T)
    @inbounds for i in 1:n
        rh_mass += r_resp[i] * (v_c[i] + q_j[i])
    end
    return c_next, rh_mass
end
