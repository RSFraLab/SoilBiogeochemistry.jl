"""
    SoilBiogeochemistry

Provide modular, continuous-scalar (`Float32`, `Float64`, `ForwardDiff.Dual`) process
models for soil organic carbon dynamics and heterotrophic respiration (`Rh`) across
sub-daily, seasonal, and centennial timescales:

- Separable environmental rate modifiers ([`AbstractTemperatureScalar`](@ref),
  [`AbstractMoistureScalar`](@ref), [`AbstractOxygenScalar`](@ref), and
  [`AbstractTemperatureRouting`](@ref)) spanning verified TRENDY v15 formulations;
- Multi-pool compartmental cascades ([`CompartmentalCascade`](@ref): `CENTURY`, `RothC`,
  `DALEC`, `LPJmL`, `ORCHIDEE`, `Yasso`) with `-expm1` discrete stepping, analytical
  equilibria, Floquet seasonal spin-up ([`periodic_steady_state_carbon`](@ref)), and
  mean-age / transit-time / radiocarbon diagnostics;
- Nonlinear Michaelis–Menten pore-substrate kinetics ([`DAMMSoilModel`](@ref));
- Conservative 1D Fickian bioturbation/cryoturbation and upwind advection columns
  ([`VerticalSoilColumn`](@ref));
- Optional weak-dependency extension bridging `DisorderedKinetics.jl` continuous
  activation-energy spectra (`DKModel`) and multi-pool skeletons (`DisorderedSoilModel`,
  `to_disordered_kinetics_model`).
"""
module SoilBiogeochemistry

import Base.Broadcast: broadcastable
using LinearAlgebra: I, Tridiagonal
using TOML: TOML

export SoilEnvironment, air_filled_porosity, water_filled_pore_space,
    SoilTempRouting, AirTempRouting, TopLayerFreezeGateRouting, routed_temperature

export ConstantTempScalar, Q10TempScalar, ArrheniusTempScalar, PeakedArrheniusTempScalar,
    LloydTaylorTempScalar, TanhQ10TempScalar, CappedExponentialTempScalar,
    ClippedLinearTempScalar, GaussianTempScalar, CominsMcMurtrieTempScalar,
    PiecewiseSDGVMTempScalar, temperature_scalar

export NoMoistureScalar, LogMatricPotentialMoisture, QuadraticWFPSMoisture,
    CubicAvailableWFPSMoisture, PiecewiseTentMoisture, ExponentialSaturationMoisture,
    DualMonodMoisture, PrecipitationMoisture, FreezeStepLinearMoisture,
    CenturyWFPSMoisture, moisture_scalar

export NoOxygenScalar, PrescribedOxygenScalar, PoreSpaceMonodOxygen, oxygen_scalar,
    MultiplicativeModifier, CappedModifier, environmental_modifier

export CompartmentalCascade, npools, compartmental_operator, soil_respiration,
    step_soil_carbon!, step_soil_carbon, steady_state_carbon,
    periodic_steady_state_carbon, steady_transit_time, steady_mean_age,
    steady_age_amplification, steady_radiocarbon_modern,
    century_3pool_cascade, rothc_4pool_cascade, dalec_2pool_cascade,
    default_soil_params_path, load_soil_reference_params

export DAMMSoilModel, damm_max_respiration, has_finite_equilibrium

export VerticalSoilColumn, nlayers, vertical_transport_matrix, column_operator,
    steady_state_column, step_soil_column!

export DisorderedSoilModel, to_disordered_kinetics_model

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Meta.parse("""
    public AbstractSoilScalar, AbstractTemperatureRouting, AbstractTemperatureScalar,
        AbstractMoistureScalar, AbstractOxygenScalar, AbstractRateModifier,
        AbstractSoilBGCModel, decay_fraction, primal_float_type, primal_value,
        require_same_precision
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

"""
    DisorderedSoilModel(dk_model; moisture=NoMoistureScalar(), oxygen=NoOxygenScalar(),
        routing=SoilTempRouting(), seconds_per_year=31557600.0)

Couple any `DisorderedKinetics.CompartmentalModel` (such as `DKModel` with `GaussianEa`
or `GammaEa`, `CenturyModel`, or `CLM5Model`) to `SoilBiogeochemistry` moisture, oxygen,
and temperature-routing laws. Requires loading `DisorderedKinetics`.
"""
function DisorderedSoilModel end

"""
    to_disordered_kinetics_model(cascade::CompartmentalCascade, env_ref::SoilEnvironment;
        seconds_per_year=31557600.0, name="SoilBiogeochemistryCascade")

Convert a `SoilBiogeochemistry.CompartmentalCascade` evaluated at reference environment
`env_ref` into a `DisorderedKinetics.CascadeModel` (with annual rates `[yr⁻¹]`) so all
`DisorderedKinetics` diagnostics (`mean_age`, `transit_time`, `age_amplification`,
`fraction_modern`, `radiocarbon_age`, `age_density`) apply directly. Requires loading
`DisorderedKinetics`.
"""
function to_disordered_kinetics_model end

end # module SoilBiogeochemistry
