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

@inline is_finite_scalar(x::AbstractFloat) = isfinite(x)
@inline function is_finite_scalar(x::Real)
    p = primal_value(x)
    return isfinite(p) && isfinite(x - p)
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

@inline function continuous_fields(::Type{FT}, S, fields::Tuple) where {FT<:Real}
    is_continuous_scalar(FT) || throw(MethodError(S, fields))
    for x in fields
        if x isa UnsupportedDiscreteScalar
            throw(MethodError(S, fields))
        elseif x isa Real && !compatible_scalar(FT, typeof(x))
            throw(MethodError(S, fields))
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
