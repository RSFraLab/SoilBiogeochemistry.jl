# Working on SoilBiogeochemistry

Keep `SoilBiogeochemistry.jl` dependency-free outside Julia's bundled standard libraries
(`LinearAlgebra`, `TOML`), with optional integration into `DisorderedKinetics.jl` through
`ext/SoilBiogeochemistryDisorderedKineticsExt.jl`.

- Organize by physical process: environmental boundary states, temperature rate laws,
  moisture and oxygen rate laws, compartmental cascades, nonlinear Michaelis–Menten
  substrate kinetics (`DAMM`), and conservative vertical column mixing.
- Every empirical or physical constant is an explicit `FT` struct parameter; named TRENDY
  v15 and literature parameter sets live in `params/trendy_v15_soil_reference.toml` with
  explicit units and source-code provenance.
- Preserve `Float32`, `Float64`, `BigFloat`, and `ForwardDiff.Dual` compatibility; mixed
  binary precisions throw `MethodError`.
- Keep array operations compatible with custom axes (`OffsetArrays`, `SubArray` views).
- Major architectural or scientific changes require independent code-structure and
  biophysics reviews per `/home/cfranken/code/gitHub/AGENTS.md`.

Validation:
`julia --startup-file=no --project=test -e 'using Pkg; Pkg.instantiate(); include("test/runtests.jl")'`
