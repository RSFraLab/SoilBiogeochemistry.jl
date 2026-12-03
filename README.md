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
    `CominsMcMurtrieTempScalar`, `PiecewiseSDGVMTempScalar`) with
    explicit temperature routing (`SoilTempRouting`, `AirTempRouting`,
    `TopLayerFreezeGateRouting`).
  - Moisture and pore-space oxygen scalars (`NoMoistureScalar`,
    `LogMatricPotentialMoisture`, `QuadraticWFPSMoisture`, `CubicAvailableWFPSMoisture`,
    `PiecewiseTentMoisture`, `ExponentialSaturationMoisture`, `DualMonodMoisture`,
    `PrecipitationMoisture`, `FreezeStepLinearMoisture`, `CenturyWFPSMoisture`,
    `PoreSpaceMonodOxygen`, `MultiplicativeModifier`, `CappedModifier`).
- **Compartmental cascades (`CompartmentalCascade`)**:
  - Unifies `CENTURY`, `RothC`, `CASA'`, `CTC`, `Yasso`, `LPJmL`, and `DALEC` topologies
    with `-expm1` discrete stepping, exact steady-state and periodic Floquet equilibria,
    and steady-state `steady_transit_time`, `steady_mean_age`, `steady_age_amplification`,
    and `steady_radiocarbon_modern`.
- **Nonlinear pore-substrate kinetics (`DAMMSoilModel`)**:
  - Davidson et al. (2012) / `ClimaLand.jl` Dual Arrhenius and Michaelis–Menten formulation,
    including analytical detection of saturating equilibrium blow-up (`litter_source ≥ R_max`).
- **Conservative vertical columns (`VerticalSoilColumn`)**:
  - 1D Fickian bioturbation/cryoturbation and first-order upwind advection preserving
    exact column mass conservation (`sum(V; dims=1) == 0`) and nonnegative off-diagonal
    entries.
- **`DisorderedKinetics.jl` package extension (`SoilBiogeochemistryDisorderedKineticsExt`)**:
  - Drives any `DisorderedKinetics.CompartmentalModel` (`DKModel` continuous activation-energy
    spectra, `CenturyModel`, `CLM5Model`, `LayeredModel`) with arbitrary moisture, oxygen,
    and freeze–thaw forcing (`DisorderedSoilModel`), and exports any `CompartmentalCascade`
    to `DisorderedKinetics.CascadeModel` (`to_disordered_kinetics_model`).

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
