# Known bugs in PyORBIT3

While comparing ImpactX with PyORBIT3 we found the problems listed here. Each confirmed one has its own file
with the source lines, the reason, a reproducer, its output, the impact and a suggested fix. The list is
meant to help with the interpretation of comparisons between the codes.

All line numbers and outputs refer to these versions:

| Repository | Commit | Date |
|---|---|---|
| [PyORBIT3](https://github.com/PyORBIT-Collaboration/PyORBIT3) | `61031b9a70042ff57731265514ddaab8a3fff984` | 2026-12-15 |
| [laser-stripping](https://github.com/PyORBIT-Collaboration/laser-stripping) (33 only) | `6743af66e68c2ff3981cc4dcbd4c87e496a8a086` | 2017-12-31 |
| [virtual-accelerator](https://github.com/PyORBIT-Collaboration/virtual-accelerator) (25, 26 only) | `8eb3e3040fd2cb51062995af6b844dd1684ffdcc` | 2026-04-21 |

## Confirmed

Each of these is demonstrated by a reproducer.

| Bug | Where | Effect | Who is affected |
|---|---|---|---|
| **RF** | | | |
| [01](01-rf-gap-phase-slip.md) Phase slip in RF gaps | `src/linac/rfgap/RfGapTTF.cc:106`, 3 more files | wrong sign of the slip, artificial growth of the longitudinal emittance | linacs with transit-time factor gaps |
| [14](14-ringrf-double-energy-gain.md) Energy gain counted twice | `src/teapot/teapotbase.cc:1583` | particles gain 2 times the energy of the synchronous particle | `RingRFTEAPOT` with a phase other than 0 |
| [16](16-dual-harmonic-second-phase.md) Second phase in the dual harmonic cavity | `src/orbit/RFCavities/Dual_Harmonic_Cav.cc:128` | constant energy change per turn, wrong phase | `Dual_Harmonic_Cav` with two different phases |
| [17](17-acceleration-z-not-rescaled.md) z not rescaled during acceleration | `src/orbit/RFCavities/Harmonic_Cav.cc:106` | emittance shrinks with 1/beta | rings with acceleration |
| **Import of MAD files** | | | |
| [15](15-mad-rf-cavity-import.md) RF cavities | `py/orbit/teapot/teapot.py:341` | voltage 1000 times too high, sign of the lag | `readMAD` with RF voltage |
| [27](27-mad-kicker-kick.md) `KICK` of single-plane kickers | `py/orbit/teapot/teapot.py:321` | kickers are off, without a message | `HKICKER`, `VKICKER` |
| [28](28-mad-tilt-without-value.md) `TILT` without a value | `py/orbit/teapot/teapot.py:254, 278, 288, 298` | AttributeError | tilted elements in MAD-8 style |
| **Space charge and impedance** | | | |
| [09](09-longitudinal-kick-offset.md) Longitudinal kick is shifted | `src/spacecharge/LSpaceChargeCalc.cc:177`, `src/orbit/Impedances/LImpedance.cc:163` | kick moves by the center of the bunch extrema and half a bin | bunches not centered at 0, or with single particles far away |
| [10](10-space-charge-gradient-charge.md) Charge in the gradient solver | `src/spacecharge/LSpaceChargeCalc.cc:193` | wrong sign for H-, factor 2 for q = 2 | `setUseGrad(1)` with a charge other than +1 |
| [11](11-space-charge-gradient-wrap.md) Wrap in the gradient solver | `src/spacecharge/LSpaceChargeCalc.cc:207` | no kick for particles beyond L/2 | `setUseGrad(1)` outside of `TEAPOT_Ring` |
| [12](12-transverse-impedance-direction.md) Direction of time in the transverse impedance | `src/orbit/Impedances/TImpedance.cc:306` | wrong sign for the documented convention, wake acts from tail to head | all users of `TImpedance` |
| [13](13-transverse-impedance-mpi.md) Transverse impedance with MPI | `src/orbit/Impedances/TImpedance.cc:275` | kick divided by the number of processes | parallel runs with `TImpedance` |
| **Foils, collimators, windows** | | | |
| [02](02-copper-elastic-table.md) Elastic cross sections of copper | `src/orbit/MaterialInteractions/cross_sections.cc:45` | table shifted by one row, 0 at 2.5 GeV | copper, most above 2 GeV |
| [03](03-collimator-step-length.md) Steps in the collimator | `src/orbit/MaterialInteractions/Collimator.cc:135` | loss rate wrong by a factor 0.5 to 4 | collimators and windows |
| [04](04-direction-after-energy-loss.md) Direction after energy loss | `src/orbit/MaterialInteractions/Collimator.cc:723` | angles grow with the momentum loss | thick material |
| [05](05-elastic-scattering-wavelength.md) Wavelength in elastic scattering | `src/orbit/MaterialInteractions/MaterialInteractions.cc:310` | elastic angles several times too large | protons below 0.4 GeV |
| [06](06-foil-scattering-width.md) Scattering in thin foils | `src/orbit/MaterialInteractions/MaterialInteractions.cc:65` | core of the angles about 2.7 times too wide at 400 ug/cm2 | foils with the full scattering model |
| [07](07-foil-lost-turn-number.md) Turn number of lost particles | `src/orbit/MaterialInteractions/Foil.cc:592` | attribute missing | foil losses |
| [08](08-material-no-time-slip.md) No time slip in material | `src/orbit/MaterialInteractions/Collimator.cc:714` | z does not change (millimeters) | thick material |
| **Injection and bumps** | | | |
| [18](18-sns-energy-spread-frozen.md) Sinusoidal energy variation | `py/orbit/injection/distributions.py:245, 402` | does not advance in time | `SNSESpreadDist`, `SNSESpreadDistPaint` |
| [19](19-energy-spread-upper-limit.md) Upper limit of the energy spread | `py/orbit/injection/distributions.py:229, 386` | samples outside of the limits | the same, with `ecmax < ecmean` |
| [20](20-joho-longitudinal-tail.md) Longitudinal tail | `py/orbit/injection/joho.py:90` | AttributeError | `JohoLongitudinal` with a tail |
| [21](21-root-t-waveform.md) Square root waveform | `py/orbit/kickernodes/waveforms.py:28` | wrong amplitude | `rootTWaveform` with `endamp` other than 0 |
| [22](22-closed-orbit-bumps-imports.md) Closed orbit bumps | `py/orbit/bumps/bumps.py:11` | NameError | `close_orbit_bumps` |
| **Time-dependent lattices** | | | |
| [23](23-time-dependent-strength.md) Strength accumulates | `py/orbit/time_dep/time_dep.py:97` | the factor is applied again in every turn | `TIME_DEP_Lattice` |
| [24](24-time-dependent-waveforms.md) Waveform classes | `py/orbit/time_dep/waveform.py` | exceptions, wrong ramps | 15 classes |
| **3D fields** | | | |
| [29](29-field-source-rotation.md) Rotation of field sources | `src/utils/field_sources/ShiftedFieldSource.cc:164` | the direction of the field is not rotated | field sources with a rotation |
| [30](30-rk4-tilted-entrance.md) Tilted entrance plane | `src/trackerrk4/RungeKuttaTracker.cc:367` | wrong time of flight to the plane, wrong z | `RungeKuttaTracker` with a tilted entrance |
| [31](31-field-tracker-momentum.md) Momentum, charge and units | `src/orbit/FieldTracker/FieldTracker.cc:177, 182, 186` | wrong deflection, wrong sign for protons | `FieldTracker` |
| [32](32-field-tracker-node.md) Node of the field tracker | `py/orbit/fieldtracker/TeapotFieldTrackerNode.py:18` | ModuleNotFoundError | `TeapotFieldTrackerNode` |
| **Laser stripping** | | | |
| [33](33-hminus-lifetime-constants.md) Lifetime of H- in a magnetic field | `HminusStripping/HminusStripping.cc:284` | 1.6 to 3.9 times too long | `HminusStripping` |
| **Virtual accelerator** | | | |
| [25](25-virtaccl-bpm-phase.md) BPM phase | `virtaccl/PyORBIT_Model/pyorbit_va_nodes.py:116` | wrong sign of the response to energy errors | phase scans, time of flight |
| [26](26-virtaccl-wire-scanner-limits.md) Wire scanner limits | `virtaccl/PyORBIT_Model/pyorbit_va_nodes.py:182` | profile cut off | beams completely on one side of the axis |

## Suspected

We found these by reading the source. They are **not** demonstrated to be wrong and may be intended.

| Where | Observation | What would clarify it |
|---|---|---|
| `src/orbit/RFCavities/Barrier_Cav.cc:121, 128` | the kick does not contain the charge of the bunch, unlike in the other cavities (checked: the same kick for q = +1 and -1) | is the voltage meant as an energy gain for the given particle? |
| `src/orbit/MaterialInteractions/MaterialInteractions.cc:213` | `thMin *= 1.4` after the Rutherford cross section was computed, so the angles are sampled above a larger limit than the one of the cross section | origin of the factor; comparison of the tail with a reference |
| `src/orbit/MaterialInteractions/Foil.cc:216, 239` | the cross section is evaluated with the previous and then the new step, as in [03](03-collimator-step-length.md) | loss rate of a foil with high statistics |
| `py/orbit/injection/distributions.py:509` | `interpolate` extrapolates linearly outside of the table | documentation of the intended behavior |
| `py/orbit/parsers/madx_parser.py:772` | `readMADX` replaces RF cavities by drifts on purpose, but without a message | a warning, or a note in the documentation |
| `py/orbit/time_dep/time_dep.py:116` | one turn less than set with `setTurns`; the test of the repository expects it | documentation |

## Checked without a finding

- `SpaceChargeCalcSliceBySlice2D`, on a single process: for a round beam with a center, radius and line density
  that vary along the beam, the kicks agree with the analytical potential of a long beam and with the
  `Sliced2D` model of ImpactX within 2%. With `Boundary2D`, this needs a fine mesh: in a pipe with 5 times
  the radius of the beam, the transverse kicks are 12% too small with 64 x 64 cells, 3% with 128 x 128, and below 1% with
  256 x 256.
- `Boundary2D` with the shapes `Circle`, `Ellipse` and `Rectangle`, for a round beam that is not in the center of the
  pipe, with `SpaceChargeCalc2p5D` and `SpaceChargeCalcSliceBySlice2D`: the transverse kicks agree with exact
  solutions and with the walls of ImpactX (`space_charge_pipe_shape`). With 32 modes and 256 x 256 cells, the kicks are
  less than 1% too small. With 10 modes, as in some of the examples, and 128 x 128 cells, they are about 2% too small, and
  the mean kick of the beam was off by up to 6% in a rectangular pipe.
- `RungeKuttaTracker` with `MagnetFieldSourceGrid3D`, without a rotation and with entrance and exit planes that are
  perpendicular to the axis: protons at 2.5 MeV in a field without symmetries agree with an accurate integration of the
  equations of motion, with errors of 2e-6 m and 6e-6 rad for a grid with 1 mm x 1 mm x 2 mm, and four times more with
  twice the grid spacing. These errors come from the interpolation: `Grid3D` uses the weights of the charge
  deposition, which smooth the field and do not reproduce the values on the grid. The symmetries of the field source
  work.
- `RungeKuttaTracker` with `SuperFishFieldSource`, for the MEBT buncher (`setSymmetry(1)`) and the medium-beta cavity
  (`setSymmetry(0)`) in `examples/SNS_Linac/sns_rf_fields`: protons with 2.5 MeV and 186 MeV at up to 8 mm from the axis
  agree with the `FieldMap3D` element of ImpactX for the same tables, within 4e-8 m, 1e-7 rad and 2e-4 MeV. The largest
  part of the energy difference is from the tables: their electric field on the axis is lower than expected from the
  other radii, by 0.8% for the buncher and 0.04% for the cavity. A reversed cavity (`setDirectionZ(-1)`) was not tracked.

## Still to check

We did not examine these parts, or only used them without a detailed comparison:

- space charge solvers other than the longitudinal and the slice-by-slice ones (3D, ellipsoids, envelope, and 2.5D
  except for its transverse kicks), and all of them with MPI
- `Boundary2D` with user-defined points, and its calculation of impact points, which no other code in PyORBIT uses
- error nodes (`py/orbit/errors`, `py/orbit/py_linac/errors`), except for reading some of them
- matrix lattices and the Twiss analysis with coupling or acceleration
- laser stripping except for the lifetime of the ions, `LoopFieldSource`, and `RungeKuttaTracker` with external effects
- the parsers for 3D fields (`py/orbit/parsers/field_parser.py`)
- MPI in modules other than the impedances

To add a bug, copy the structure of one of the files, use the next free number, and add a line to the table. Add
it to "Confirmed" only with a reproducer that was run.

## Running the reproducers

Install PyORBIT3 at the commit above as described in its README, and in addition `numpy`. All reproducers are
independent of ImpactX. They need no input files and run in a few seconds.

The reproducer is the Python block below the heading "Reproducer" of each file. To extract and run one:

```bash
bug=09-longitudinal-kick-offset
awk '/^## Reproducer/{r=1} p&&/^```$/{exit} p; r&&/^```python$/{p=1}' $bug.md > $bug.py
python $bug.py
```

- 13 needs a PyORBIT3 build with MPI.
- 25 and 26 need the virtual accelerator repository in `PYTHONPATH` and its Python dependencies.
- 33 needs a C++ compiler and the path to the laser stripping repository in `LASER_STRIPPING`, but not PyORBIT3.
- 15, 24, 27, 28 and 31 write small files to the current directory.
- 02 to 08 use random numbers. The seed is fixed, but the numbers can change with the compiler and platform.

The outputs in the files are from Python 3.12 and NumPy 2.5 on Linux (x86_64). Where a file shows an output with the
suggested fix, we ran the same script with a patched copy of PyORBIT3 that contains all these fixes together. The
fixes of 06, 23, 25, 26, 33 and most of 24 were not tested.
