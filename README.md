# SoilBiogeochemistry.jl

Composable, stdlib-only Julia models for soil organic carbon stocks, heterotrophic
respiration (`Rh`), vertical soil mixing, Floquet seasonal spin-up, and radiocarbon/age
diagnostics across `Float32`, `Float64`, `BigFloat`, and `ForwardDiff.Dual`, with native
extension support for `DisorderedKinetics.jl`.

## Scope

- **Separable and non-separable environmental rate laws**:
  - Temperature scalars (`ConstantTempScalar`, `Q10TempScalar`, `ArrheniusTempScalar`,
    `PeakedArrheniusTempScalar`, `LloydTaylorTempScalar`, `TanhQ10TempScalar`,
    `CappedExponentialTempScalar`, `ClippedLinearTempScalar`, `GaussianTempScalar`,
    `CominsMcMurtrieTempScalar`, `PiecewiseSDGVMTempScalar`, `FreezingRampGate`,
    `GatedTempScalar`) with explicit temperature routing (`SoilTempRouting`,
    `AirTempRouting`, `TopLayerFreezeGateRouting`), PNAS advection climate scaling
    (`pnas_advection_factor`), and harmonic soil-temperature profiles
    (`harmonic_soil_temperatures`).
  - Moisture and pore-space oxygen scalars (`NoMoistureScalar`,
    `LogMatricPotentialMoisture`, `QuadraticWFPSMoisture`, `CubicAvailableWFPSMoisture`,
    `PiecewiseTentMoisture`, `ExponentialSaturationMoisture`, `DualMonodMoisture`,
    `PrecipitationMoisture`, `FreezeStepLinearMoisture`, `CenturyWFPSMoisture`,
    `DiffusiveBellMoisture`, `PoreSpaceMonodOxygen`, `MultiplicativeModifier`,
    `CappedModifier`).
- **Compartmental cascades (`CompartmentalCascade`)**:
  - Unifies `CENTURY`, `RothC`, `CASA'`, `CTC`, `Yasso`, `LPJmL`, and `DALEC` topologies
    with `-expm1` discrete stepping, exact steady-state and periodic Floquet equilibria,
    and steady-state `steady_transit_time`, `steady_mean_age`, `steady_age_amplification`,
    and `steady_radiocarbon_modern`.
- **Nonlinear pore-substrate kinetics (`DAMMSoilModel`)**:
  - Davidson et al. (2012) / `ClimaLand.jl` Dual Arrhenius and Michaelis–Menten formulation,
    including analytical detection of saturating equilibrium blow-up (`litter_source ≥ R_max`).
- **Conservative vertical columns (`VerticalSoilColumn`)**:
  - 1D Fickian bioturbation/cryoturbation, first-order upwind advection, and optional Koven
    `exp(-z / z_tau)` depth suppression (`depth_efolding`), supporting both discrete cascades
    and continuous `DisorderedKinetics` spectra with `O(n_p n_l)` tridiagonal depth solvers,
    Floquet seasonal spin-up (`periodic_steady_state_column`), exact matrix-exponential
    propagation (`exact_step_soil_column`), and bulk/respired `Δ¹⁴C(z)` & `Ē_a(z)`
    diagnostics (`column_profile_diagnostics`).
- **`DisorderedKinetics.jl` package extension (`SoilBiogeochemistryDisorderedKineticsExt`)**:
  - Drives any `DisorderedKinetics.CompartmentalModel` (`DKModel`, `CenturyModel`,
    `CLM5Model`) or `AbstractLayeredModel` (`LayeredModel`, `AdvectiveLayeredModel`) with
    moisture, oxygen, and freeze–thaw forcing (`DisorderedSoilModel`,
    `pnas_dk_model`, `pnas_disordered_soil_model`, `pnas_vertical_soil_column`), and bridges
    back via `to_disordered_kinetics_model` and `to_disordered_kinetics_column`.

## Quickstart

```julia
using SoilBiogeochemistry

env = SoilEnvironment(;
    t_soil = 288.15, theta_liq = 0.28, theta_sat = 0.45,
    theta_fc = 0.32, theta_wilt = 0.10, psi_mpa = -0.05,
)
mod = MultiplicativeModifier(;
    temperature = Q10TempScalar(2.0, 283.15, 273.15, 2.0),
    moisture = PiecewiseTentMoisture(1.7, 0.2, 0.8, 0.8, true),
)
rothc = rothc_4pool_cascade(
    Float64; clay_percent = 23.4, dpm_rpm_ratio = 1.44,
    base_rates_yr = [10.0, 0.3, 0.66, 0.02],
    seconds_per_year = 31557600.0, modifier = mod,
)

c_eq = steady_state_carbon(rothc, env, 1.5e-8)
c_next, rh = step_soil_carbon(rothc, c_eq, env, 1.5e-8, 86400.0)
```

## Verification

```sh
julia --startup-file=no --project=test -e 'using Pkg; Pkg.instantiate(); include("test/runtests.jl")'
```
