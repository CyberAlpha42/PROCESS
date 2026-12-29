# Proton–boron-11 fusion

[中文版](p11b_reactions_zh.md)

This page describes the models in the PROCESS p-¹¹B branch including the optional electron models added after `v3.4.2+p11b.1`. The examples under `p11b/` cover both a comparison with an earlier ETSC calculation and a separate test of ion and electron power balance. A converged solve applies only to the constraints selected by the input.

## Fuel and reaction rates

The proton and boron-11 fuel fractions are `f_plasma_fuel_protium` and `f_plasma_fuel_boron11`. Constraint 91 counts these together with deuterium, tritium and helium-3. Fuel fractions are fractions of fuel ions. A density ratio to electrons has a different denominator. The model uses the available charge and the mean fuel charge to determine fuel density.

For distinct reactants, the local thermal reaction rate density is the product of proton density, boron-11 density and the Maxwellian reactivity at the local ion temperature. PROCESS integrates this product over the profile. The main reaction releases 8.683 MeV and produces three alpha particles per reaction. The model assigns all main-channel fusion energy to alphas and sets the neutron energy fraction to zero.

| `i_p11b_xsec_model` | Cross-section parameterization |
| --- | --- |
| 0 | Wang et al. (2026), default, includes the 4.7 MeV resonance |
| 1 | Nevins and Swain (2000) |
| 2 | Tentori and Belloni (2023), used by the bundled EHL-3B cards |
| 3 | Sikora and Weller (2016), lower-bound comparison |

`f_p11b_reactivity_mult` multiplies the entire reactivity. Its default is 1. The EHL-3B base card uses 2, and the comparison cards use 1 and 1.6. Report the model and multiplier together. A global multiplier does not resolve individual resonance uncertainties or calculate a nonthermal distribution.

Check `p_plasma_p11b_mw` for fusion power, `fusden_plasma_p11b` for the reaction rate density and `fusden_plasma_p11b_alpha` for the alpha production rate density. The last quantity already contains the factor of three.

## Choosing the power balance

| Purpose | Power constraints | Temperature and heating |
| --- | --- | --- |
| Match the global balance assumption in the earlier ETSC comparison | `icc = 2` | The three EHL-3B cards fix Ti/Te at 4 and vary extra heating with `ixc = 11`. |
| Test whether heating sustains both species | `icc = 3` and `icc = 4` | The paired dual-temperature example fixes volume-averaged Ti at 46.67 keV and varies Te and extra heating with `ixc = 4` and `ixc = 11`. |

In the non-ignited examples, take positive exchange power to mean heat flowing from ions to electrons. Using powers in MW, the channel balances are

```text
ion transport + exchange        = deposited alpha power to ions + ion auxiliary heating
electron transport + radiation  = deposited alpha power to electrons + electron auxiliary heating
                                 + exchange + ohmic heating + other charged fusion power
```

The alpha terms already include deposition. The exchange terms cancel when the balances are added. Global balance therefore cannot test whether a prescribed temperature ratio can be sustained. Adding constraint 2 to constraints 3 and 4 would duplicate an equality. Compare dimensional residuals before normalization.

Set `f_temp_plasma_ion_electron = 0` for independent temperatures. To vary Ti, use `ixc = 8`. Constraint 94 can impose an affine relation between Ti and Te when the solve has a corresponding free variable. The ion profile still shares the electron shape, and both species share the same energy confinement time. The default exchange model integrates radial temperatures and density with a scalar Coulomb logarithm and a nonrelativistic temperature dependence.

### Reproduce the comparison

From the repository root, with this branch installed, run

```bash
python p11b/scripts/optimize_st_dualT.py --cases ref0a_ehl3b_forced4x ref0b_ehl3b_dualT
```

The script runs PROCESS twice with ICRF heating. In order, the cases use global and separate channel balances. Running an EHL-3B input directly uses ECRH instead. Both reference cases use a prescribed confinement time of 25 s (`i_confinement_time = 0`, `tauee_in = 25`, H factor 1). Model 48 selects Buxton NSTX scaling. The release can emit a misleading initialization warning about model 48 when a time is supplied.

Read the generated input, `OUT.DAT` and `st_dualT_opt_summary.json` in `p11b/outputs/st_dualT_opt/`. Compare the active constraints, temperatures, auxiliary powers and residuals. The script uses `big_q_plasma`, whose denominator in this release is the sum of injected HCD power, beam orbit loss and ohmic power. Keep this definition distinct from net electric output. For neutral beams, check injection, shine-through, orbit losses and deposited power separately. The primary beam path can retain default or shared values for the ion fraction and shine-through.

## Alpha heating, extraction and ash

The default `i_alpha_split_model = 0` chooses Stix for p-¹¹B and Fenstermacher for D-T. Values 1 and 2 select those models explicitly. The optional five-group birth spectrum (`i_pb_alpha_spec = 1`) and relativistic critical-energy correction (`i_alpha_rel_ec = 1`) default to off. These options concern alpha slowing down. They do not provide a relativistic bulk ion–electron heat exchange model.

For total alpha power P, deposition fraction d and extraction fraction x, the power routed to extraction is d x P and the power retained for plasma heating is d (1 − x) P. Check `p_alpha_extracted_mw` and `p_alpha_plasma_mw`. Channeling changes how retained power is allocated. The direct electrical contribution `p_plant_electric_alpha_mw` uses `eta_alpha_electric`. The release has no dedicated converter capital cost or auxiliary load.

Thermal ash density can be prescribed through `f_nd_alpha_thermal_electron` or varied with `ixc = 109`. For a positive alpha source the code diagnoses alpha confinement time from thermal ash density divided by the total alpha production rate density. Constraint 62 imposes a lower bound on its ratio to energy confinement time. Prescribing a ratio and solving a particle balance with thermalization and exhaust requires additional modeling.

## Optional relativistic electron models

All new switches default to zero. For a paired comparison run the EHL-3B
`ref0b_ehl3b_dualT` and `ref0c_ehl3b_relativistic` cases. The latter uses
the following settings with full radiation and 25 s transport time.

```text
i_ie_exchange_model = 1
i_electron_thermal_energy_model = 1
i_relativistic_transport_model = 1
i_brems_model = 1
i_alpha_rel_ec = 1
i_ie_coulomb_log_model = 0
i_confinement_power_basis = 0
```

Mixed choices produce warnings in the log and OUT.DAT. They remain available
for sensitivity tests. This includes the legacy boron model with relativistic
B–electron and electron–electron emission only. The log prescription and
the power basis are independent of this consistency check.

* For x = Te / (511 keV), exchange option 1 multiplies the local classical
  integrand by √(πx/2) (1 + 2x + 2x²) / [exp(1/x) K₂(1/x)].
  This uses the slow-ion limit of [Stepney and Guilbert](https://doi.org/10.1093/mnras/204.4.1269)
  and leaves the mass-weighted charge unchanged. The separate
  `i_ie_coulomb_log_model = 1` evaluates 31.3 − ln(ne)/2 + ln(1000 Te)
  locally for exchange only, with ne in m⁻³ and Te in keV. It retains the empirical fit.
* Energy option 1 uses the Maxwell–Jüttner (MJ) kinetic energy, excluding rest
  energy. The local factor relative to 3 ne Te / 2 is
  2 + 2 [K₁(1/x)/K₂(1/x) − 1] / (3x).
  Average this factor with ne Te volume weights. The pressure remains ne Te.
  Compare `e_electron_classical`, `e_electron_mj` and the selected
  `e_plasma_electrons_thermal` in J.
* Transport choices 0 and 1 divide classical and MJ electron energy respectively
  by the transport time. Ions stay classical. Choice 2 uses MJ shares while
  retaining the classical total loss at fixed profiles by multiplying both
  times by (Wi + We,MJ)/(Wi + We,classical). These are adjustable closures.
  An equilibrium energy moment alone does not determine kinetic heat flux.
* Power basis 0 retains PROCESS scaling on absorbed power less the radiation
  selected by `i_rad_loss`. Basis 1 evaluates the scaling at absorbed power
  and treats the result including H as a global time. It multiplies that time
  by Pabs/(Pabs − Prad,selected) before computing transport, including for
  user-specified times. A nonpositive denominator is outside this model's
  domain and stops that calculation, including at trial points. For full
  radiation use `i_rad_loss = 0`. Reassess H when changing basis.
  Read `p_scaling_absorbed_mw`, `p_plasma_loss_mw` (scaling input),
  `t_energy_confinement` (transport) and `t_confinement_global` (selected
  stored energy divided by absorbed power). The latter need not equal the
  global scaling time under mixed energy conventions.

## Radiation and validity checks

With the default `i_brems_model = 0` and boron present, PROCESS adds relativistic boron electron–ion and electron–electron bremsstrahlung. Read `p_plasma_rad_boron11_mw` and `p_plasma_rad_ee_brem_mw` as components already included in total radiation. Hydrogen, helium and other tabulated species still use mixed loss functions. Summing the two new outputs omits their bremsstrahlung. Boron line and recombination emission are missing.

With `i_brems_model = 1`, each tabulated species contributes an explicit
relativistic electron–ion term plus max(ADAS total − estimated classical
free-free, 0). The estimate uses the square of the tabulated mean charge.
This is an approximate separation, especially for partially ionised impurities.
The e–i factor is 1 + 0.7936 x + 1.874 x². B-11 uses charge 5, and
the plasma-wide e–e term is included once even in boron-free plasmas.
Core reduction applies only to the tabulated residual in this model.
`p_plasma_brems_mw` reports the explicit continuum in MW. In legacy mode
it only includes the explicit B-11 and e–e terms, so comparisons of total
non-synchrotron radiation should use total radiation minus synchrotron.

| `i_rad_loss` | Radiation term in the power balance |
| --- | --- |
| 0 | Full radiation, used in the EHL-3B comparison |
| 1 | Reduced core radiation |
| 2 | No explicit radiation term |

`i_sync_rad_model = 1` selects radial Trubnikov synchrotron integration using the on-axis toroidal field. The reflection factor affects escaping radiation. There is no separate electrical recovery of escaped synchrotron or bremsstrahlung power.

Check temperature clipping, density limits, beta, bootstrap current limits and coil geometry before interpreting an operating point. If the Wade calculation is skipped because the separatrix density or power is nonpositive, its zero heat load is a placeholder. The main-channel neutron assumption does not establish shielding requirements. The bundled cases support model comparisons and do not establish ignition or plant feasibility.
