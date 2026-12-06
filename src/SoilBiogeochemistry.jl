"""
    SoilBiogeochemistry

Provide modular, continuous-scalar (`Float32`, `Float64`, `BigFloat`, `ForwardDiff.Dual`)
process models for soil organic carbon dynamics and heterotrophic respiration (`Rh`) across
sub-daily, seasonal, and millennial timescales:

- Separable environmental rate modifiers ([`AbstractTemperatureScalar`](@ref),
  [`AbstractMoistureScalar`](@ref), [`AbstractOxygenScalar`](@ref), and
  [`AbstractTemperatureRouting`](@ref)) spanning verified TRENDY v15 formulations and the
  Jacobs, Geyman, & Frankenberg (2026 PNAS) Eq. 14 freezing gate ([`FreezingRampGate`](@ref));
- Multi-pool compartmental cascades ([`CompartmentalCascade`](@ref): `CENTURY`, `RothC`,
  `DALEC`, `LPJmL`, `ORCHIDEE`, `Yasso`, `CTC`) with `-expm1` discrete stepping, analytical
  equilibria, Floquet seasonal spin-up ([`periodic_steady_state_carbon`](@ref)), and
  mean-age / transit-time / radiocarbon diagnostics;
- Nonlinear Michaelis–Menten pore-substrate kinetics ([`DAMMSoilModel`](@ref));
- Conservative 1D Fickian bioturbation/cryoturbation and upwind advection columns
  ([`VerticalSoilColumn`](@ref)) supporting discrete cascades (with optional Koven
  `exp(-z / z_tau)` depth suppression) and `DisorderedKinetics` continuous activation-energy
  spectra with `O(n_p n_l)` tridiagonal depth solvers, Floquet column spin-up, exact
  matrix-exponential propagation, and bulk vs. respired `Δ¹⁴C(z)` / `Ē_a(z)` profiles;
- Optional weak-dependency extension bridging `DisorderedKinetics.jl` (`DisorderedSoilModel`,
  `pnas_dk_model`, `pnas_disordered_soil_model`, `pnas_vertical_soil_column`,
  `to_disordered_kinetics_model`, `to_disordered_kinetics_column`).
"""
module SoilBiogeochemistry

import Base.Broadcast: broadcastable
using LinearAlgebra: Diagonal, I, LAPACKException, SingularException, Tridiagonal,
    ZeroPivotException
using TOML: TOML

export SoilEnvironment, air_filled_porosity, water_filled_pore_space,
    SoilTempRouting, AirTempRouting, TopLayerFreezeGateRouting, routed_temperature

export ConstantTempScalar, Q10TempScalar, ArrheniusTempScalar, PeakedArrheniusTempScalar,
    LloydTaylorTempScalar, TanhQ10TempScalar, CappedExponentialTempScalar,
    ClippedLinearTempScalar, GaussianTempScalar, CominsMcMurtrieTempScalar,
    PiecewiseSDGVMTempScalar, FreezingRampGate, pnas_freezing_gate, GatedTempScalar,
    temperature_scalar, pnas_advection_factor, harmonic_soil_temperatures

export NoMoistureScalar, LogMatricPotentialMoisture, QuadraticWFPSMoisture,
    CubicAvailableWFPSMoisture, PiecewiseTentMoisture, ExponentialSaturationMoisture,
    DualMonodMoisture, PrecipitationMoisture, FreezeStepLinearMoisture,
    CenturyWFPSMoisture, DiffusiveBellMoisture, moisture_scalar

export NoOxygenScalar, PrescribedOxygenScalar, PoreSpaceMonodOxygen, oxygen_scalar,
    MultiplicativeModifier, CappedModifier, environmental_modifier

export CompartmentalCascade, npools, pool_input_fractions, is_diagonal_pool_model,
    pool_activation_energies, compartmental_operator, soil_respiration,
    step_soil_carbon!, step_soil_carbon, steady_state_carbon,
    periodic_steady_state_carbon, steady_transit_time, steady_mean_age,
    steady_age_amplification, steady_radiocarbon_modern,
    century_3pool_cascade, rothc_4pool_cascade, dalec_2pool_cascade,
    default_soil_params_path, load_soil_reference_params

export DAMMSoilModel, damm_max_respiration, has_finite_equilibrium

export VerticalSoilColumn, nlayers, layer_depth_factors, surface_and_root_input_weights,
    column_peclet_numbers, vertical_transport_matrix, column_operator, layer_respirations,
    steady_state_column, step_soil_column!, step_soil_column, exact_step_soil_column,
    periodic_steady_state_column, column_profile_diagnostics

export SoilNitrogenParameters, SoilNitrogenState, SoilNitrogenFluxes,
    total_organic_nitrogen, total_mineral_nitrogen, total_soil_nitrogen,
    root_uptake_weights, init_soil_nitrogen_state, step_soil_cn

export DisorderedSoilModel, pnas_dk_model, pnas_disordered_soil_model,
    pnas_vertical_soil_column, to_disordered_kinetics_model, to_disordered_kinetics_column

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Meta.parse("""
    public AbstractSoilScalar, AbstractTemperatureRouting, AbstractTemperatureScalar,
        AbstractMoistureScalar, AbstractOxygenScalar, AbstractRateModifier,
        AbstractSoilBGCModel, decay_fraction, expm_affine_operators, expm_affine_step,
        is_exact_zero_scalar, is_finite_scalar, model_scalar_type, phi1_decay,
        primal_float_type, primal_value, require_same_precision
    """))
end

"""
    AbstractSoilScalar

Supertype of scalar-broadcastable components, environments, and parameter structs in
`SoilBiogeochemistry`. Subtypes broadcast as scalars (`Ref(x)`) without wrapper overhead.
"""
abstract type AbstractSoilScalar end
broadcastable(x::AbstractSoilScalar) = Ref(x)

include("scalars.jl")
include("environment.jl")
include("temperature_scalars.jl")
include("moisture_oxygen_scalars.jl")
include("compartmental_cascade.jl")
include("damm_nonlinear.jl")
include("vertical_column.jl")
include("nitrogen_mineralization.jl")

"""
    DisorderedSoilModel(dk_model; temperature_gate=nothing, moisture=NoMoistureScalar(),
        oxygen=NoOxygenScalar(), routing=SoilTempRouting(), seconds_per_year=31557600.0)

Couple any `DisorderedKinetics.CompartmentalModel` (such as `DKModel` with `GaussianEa`
or `GammaEa`, `CenturyModel`, or `CLM5Model`) to `SoilBiogeochemistry` temperature-gate,
moisture, oxygen, and temperature-routing laws. Pool vectors have native 1-based axes
`Base.OneTo(npools(model))`, so `steady_state_carbon` and `periodic_steady_state_carbon`
return 1-based `Vector`s. Requires loading `DisorderedKinetics`.
"""
function DisorderedSoilModel end

"""
    pnas_dk_model(; preset=:canonical, mu_ea=..., sigma_ea=..., tau_ref=...,
        t_ref=283.15, n_nodes=28, gas_constant=8.314462618e-3)

Construct a Jacobs, Geyman, & Frankenberg (2026 PNAS) Gaussian activation-energy
`DisorderedKinetics.DKModel` (`N = 28` Gauss–Hermite quadrature nodes at `T_ref = 283.15 K`).
Supported `preset` symbols are `:canonical` (default backward-compatible hybrid pairing
illustrative `σ_Ea = 5 kJ mol⁻¹` with global-fit `τ_ref = 11.766183441958892 yr`),
`:illustration` (`μ_Ea = 55`, `σ_Ea = 5 kJ mol⁻¹`, `τ_ref = 10 yr`),
`:cru_global_fit` (`σ_Ea = 5.253650685926317 kJ mol⁻¹`, `τ_ref = 11.766183441958892 yr`),
and `:blodgett_cru_fit` (`σ_Ea = 5.283381381643809 kJ mol⁻¹`,
`τ_ref = 11.102237529245388 yr`, in-sample site fit to Blodgett Forest profiles).
Because `DisorderedKinetics.DKModel` stores `Float64`-only fields, `pnas_dk_model` requires
`Float64` scalar parameters and throws `ArgumentError` on dual numbers or non-`Float64`
scalars; use [`pnas_disordered_soil_model`](@ref) for automatic differentiation and generic
floating-point precision. Requires loading `DisorderedKinetics`.
"""
function pnas_dk_model end

"""
    pnas_disordered_soil_model(::Type{FT}=Float64; <keyword arguments>) where {FT<:Real}

Construct a 0D [`DisorderedSoilModel`](@ref) combining [`pnas_dk_model`](@ref) with the
PNAS Eq. 14 [`FreezingRampGate`](@ref) (`pnas_freezing_gate(FT)`) and optional `moisture`,
`oxygen`, and `routing` modifiers. Requires loading `DisorderedKinetics`.
"""
function pnas_disordered_soil_model end

"""
    pnas_vertical_soil_column(::Type{FT}=Float64; preset=:canonical,
        bottom_boundary=:closed, <keyword arguments>) where {FT<:Real}

Construct the 1D 2 m [`VerticalSoilColumn`](@ref) of Jacobs, Geyman, & Frankenberg (2026
PNAS, Eq. 12–14) coupling [`pnas_disordered_soil_model`](@ref) with finite-volume diffusion
`D` (`d_cm2_yr` [cm² yr⁻¹]), first-order upwind advection `v` (`v_mm_yr` [mm yr⁻¹]),
zero-flux top boundary, `bottom_boundary` (`:closed` or `:free_drainage`, with optional
`bottom_advection` override in SI `[m s⁻¹]`, defaulting to `v`), and surface-plus-exponential-root
inputs `w(z)`. Select `preset` from `:canonical` (hybrid default), `:illustration` (0D
illustration kinetics with global-fit transport), `:cru_global_fit` (climate-unscaled
`v_ref = 0.12979520793176383 mm yr⁻¹`), or `:blodgett_cru_fit` (site-effective
`v = 1.4335533897789736 mm yr⁻¹`, not scaled again by `pnas_advection_factor`).
Requires loading `DisorderedKinetics`.
"""
function pnas_vertical_soil_column end

"""
    to_disordered_kinetics_model(model::AbstractSoilBGCModel, env_ref::SoilEnvironment;
        seconds_per_year=31557600.0, name="SoilBiogeochemistryCascade")

Convert a `CompartmentalCascade` or `DisorderedSoilModel` evaluated at reference environment
`env_ref` into a `DisorderedKinetics.CompartmentalModel` (with annual rates `[yr⁻¹]`,
preserving temperature gates, moisture, oxygen, and temperature routing) so all
`DisorderedKinetics` diagnostics (`mean_age`, `transit_time`, `age_amplification`,
`fraction_modern`, `radiocarbon_age`, `age_density`) apply directly. Requires loading
`DisorderedKinetics`.
"""
function to_disordered_kinetics_model end

"""
    to_disordered_kinetics_column(col::VerticalSoilColumn,
        layer_envs_ref::AbstractVector{<:SoilEnvironment}; seconds_per_year=31557600.0)

Convert a `VerticalSoilColumn` (without Koven depth suppression and with layer-uniform
moisture/oxygen scaling across `layer_envs_ref`) into a `DisorderedKinetics.LayeredModel`
(when `advection == 0`) or `DisorderedKinetics.AdvectiveLayeredModel` (with annual rates and
transport in `[yr⁻¹]`, preserving temperature gates and reference moisture/oxygen).
Requires loading `DisorderedKinetics`.
"""
function to_disordered_kinetics_column end

end # module SoilBiogeochemistry
