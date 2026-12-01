# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## Unreleased

### Added
- `OpticalCombSource`: `baseband_wavelength` puts every line in one baseband envelope as a frequency offset (for
  simulations with a single baseband wavelength, such as WDM channels through fitted wideband elements), and
  `power` sets the power per line. Lines outside the simulated band raise an error. Defaults are unchanged.
- `Photodetector` (new module `simphony.libraries.ideal.detectors`): square-law detection, v = transimpedance *
  responsivity * sum |E|^2, with an optional two-pole TIA response (`bandwidth`), in sample and block mode.
- `OpticalAmplifier` (new module `simphony.libraries.ideal.amplifiers`): a linear SOA/EDFA, out = sqrt(G) in + ASE,
  with complex white Gaussian ASE of PSD n_sp h nu (G - 1) (n_sp = NF / 2) over the whole simulated band, in sample
  and block mode. `noise=False` gives the noiseless gain; `ase_power_spectral_density` is exported.
- `PRBSSource` (`simphony.libraries.ideal.sources`): a pseudo-random bit sequence generator (maximal-length LFSR,
  orders 7, 9, 11, 15, 23, 31) for driving modulators, in sample and block mode. Ports `e0` (`v_low`/`v_high`)
  and `bit` (0/1, electrical); each bit is held for `samples_per_bit` samples; `seed` and `delay_samples` select
  the start state and the bit-edge alignment.
- Data-passivity check before fitting: `vector_fitting_parameters["data_passivity"]` (`"warn"` by default,
  `"passive"`, `"active"`) and `vector_fitting.passivity.preprocess_data_passivity`. `"warn"` warns when the
  sampled S-parameters have a largest singular value above 1; `"passive"` scales violating data uniformly to 0.999;
  `"active"` skips the check (and cannot be combined with `passivity="enforce"`). Guidelines in `PASSIVITY.md` §10.
- `OpticalIsolator` (`simphony.libraries.ideal.sources`): an ideal isolator with ports `in` (input), `out`
  (bidirectional) and `isolated` (output, the blocked backward wave, for diagnostics). Lossless, with infinite
  isolation and no delay; sample and block mode.
- **Breaking:** the vector fitters (`vector_fitting_discrete`, `vector_fitting_continuous`,
  `optimize_order_vector_fitting_discrete`, `optimize_order_vector_fitting_continuous`) now return
  `(poles, residues, feedthrough)`. The mean squared error is no longer returned by default.
  - `return_info=True` returns `(poles, residues, feedthrough, info)`, where `info` is a dict with:
    - the returned model's `"mean_squared_error"`, `"max_abs_error"` and `"mean_abs_error"`;
    - `"iterations"` and `"converged"`;
    - `"history"`: per-iteration errors, weight errors, poles, residues and feedthrough.
  - The order searches add `"order_search"`: the bounds, the complexity penalty, every order evaluated with its
    score, and the selected order. `optimize_order` takes the same flag.
  - The fits themselves are unchanged.
  - `CACHE_VERSION` is now `"v3"`, so cached 4-tuples are not reused.
  - Updated callers: `SParameterElement`, the tests, and the example notebooks. **Migration:** replace
    `p, r, d, mse = f(...)` with `p, r, d = f(...)`, or with `p, r, d, info = f(..., return_info=True)` and
    `mse = info["mean_squared_error"]`.
- Passivity for z-domain fits: `vector_fitting.passivity` with
  `passivity_assessment_discrete` (σ_max on the whole unit circle, densest at
  the pole angles) and `enforce_passivity_discrete` (residue perturbation by
  cutting planes, poles fixed), and `vector_fitting_parameters["passivity"]`
  = `None` (default) | `"check"` | `"enforce"` for `SParameterElement`. See
  `vector_fitting/FIXES.md` §12.
- `vector_fitting_parameters["passivity_aware_order"]` (default `False`): with
  `passivity="enforce"` and a searched order, score each candidate order by its
  error after enforcement (`optimize_order_vector_fitting_discrete(...,
  passivity_enforcement=...)`). `vector_fitting_parameters["passivity_options"]`
  passes options to `enforce_passivity_discrete`.
- A-priori model-order bounds, `vector_fitting.order_estimation`:
  `estimate_order_bounds` counts normalised Loewner singular values (of random
  scalar projections, so the count is the number of distinct poles) above
  `min_order_tolerance` (default 1e-3) and `max_order_tolerance` (default 1e-6).
  `min_model_order` / `max_model_order` now default to `None` (estimated);
  explicit bounds are used as given, with a warning when the minimum is below
  the estimate. See `vector_fitting/FIXES.md` §12 follow-ups.
- `vector_fitting_parameters["fitter"]` for `SParameterElement`: `"z"`
  (default, unchanged) or `"s_bilinear"`, a continuous s-domain fit at
  baseband mapped to each rate region's sample period with the bilinear
  transform (needs `model_order`). Fused groups must agree on `fitter`.
- Continuous-time tools for fitted models:
  `s_domain.state_space_continuous`,
  `s_domain.state_space_frequency_response_continuous`,
  `s_domain.state_space_response_continuous` (exact response to
  piecewise-linear or piecewise-constant input, like `scipy.signal.lsim`), and
  `z_domain.continuous_to_discrete_state_space` (bilinear, ZOH, FOH).
- `CWLaser(jones=...)`: an optional Jones vector over the simulated modes
  splits the laser's (unit-power, normalised) field between modes with given
  amplitudes and relative phases, in sample and block mode. Default `None`
  keeps all power in `mode_idx`.
- `ElectricalFIRFilter(taps, delay_compensation=0|"group")` in
  `simphony.libraries.ideal.electrical_circuits`: an FIR filter on electrical
  signals (block and sample mode). Behind an `Interpolator` it models a DAC:
  zero-order hold or zero-stuffing followed by the driver or pulse-shaping
  response (pass an IIR response as its truncated impulse response).
- `OpticalSource` uses the `ports` API, so it works in the current
  simulators, and no longer overwrites `self.envelope` when padding or
  truncating. Its `envelope_fn` receives the time vector of its rate region.
  It replays recorded outputs of one simulation stage into the next.
- Multirate simulation. `Decimator(factor, offset)` and `Interpolator(factor,
  offset, mode="hold"|"zeros")` (Simulink-style sample offsets) resample any
  signal type. `simphony.circuit.rates.infer_sample_rates` derives every
  region's sample period and phase from the graph, and both simulators hand
  each component the `dt`, `num_time_steps` and new `time_offset` of its own
  region (including `SParameterElement` z-domain fits, which warn when their
  band exceeds the local sample rate). Sample mode evaluates and records slow
  regions only on their own samples, using a static per-hyperperiod schedule.
- Vector signals (`SampleModeVectorSignal`, `BlockModeVectorSignal`, port type
  `"vector"`), a `_data_fields` declaration on every signal class, and
  `simphony.signal.utils` (`decimate_block`, `upsample_block`, ...). Block-mode
  data fields must have time on axis 0; the simulator enforces it.
- `SampleBuffer`, `FFT`, `BufferedFFT`, `StridedBuffer` and the
  `SpectrumAnalyzer` PCell, plus `examples/multirate_spectrum_analyzer.ipynb`.
- `BlockModeSimulationParameters.backward_pass`: an optional second, backward
  pass that propagates reflections back through the circuit.
  `BlockModeSimulationResult.backward_signals` holds the backward waves at
  tracked ports.
- `fuse_s_parameters` / `s_parameter_group_settings` on `Circuit.instantiate`
  and `BlockModeSimulation` fuse adjacent SAX elements into a single element
  (block mode only). The `s_parameter_group` setting controls which elements
  may fuse (`-1` never fuses).
- Backward responses for `DirectedOpticalModulator`, `ModeConverter`, and the
  mode (de)multiplexers.

### Changed
- `time_domain.vector_fitting.s_domain` mirrors `z_domain` section for section,
  and domain-independent helpers live in the new `vector_fitting.common`.
  Renamed: `vector_fitting` → `vector_fitting_continuous(order, H, f,
  center_frequency, sign_convention=PHYSICIST, ...)`,
  `vector_fitting_optimize_order` →
  `optimize_order_vector_fitting_continuous`, `pole_residue_response` →
  `pole_residue_response_continuous`. s fits now take frequency in Hz about a
  centre frequency, default to the **physicist** convention (pass
  `sign_convention=ENGINEER` to reproduce old fits), start from CVF poles
  spread over the band (`alpha` is now used), and are persistently cached.
  `bilinear_transform(p, r, d, sampling_frequency)` moved to `z_domain` and
  takes a sampling frequency. See `vector_fitting/FIXES.md` §10–11.
- Both domains solve the pole-relocation least squares with a full QR per
  input/output pair (s fits near machine precision no longer drift). Cached z
  fits are unchanged, so `CACHE_VERSION` is not bumped.
- `z_domain.state_space_frequency_response_discrete` takes `sign_convention`
  and is vectorized.
- `SParameterElement` (made by `optical_s_parameter`) is now the only class
  that interprets SAX models. It implements the block-mode response directly,
  including mode indexing, and receives a per-instance port directionality
  after the circuit is flattened. It is no longer expanded into a PCell of
  state-space models, mode multiplexers, and mode converters.
- `Circuit.instantiate` reads `simulation_parameters.directed` instead of
  taking a `directed` argument; `fuse_models` is replaced by
  `fuse_s_parameters`.
- `MZI` takes `s_parameter_group` instead of `group_id`.
- S-parameter instances are no longer renamed `sparameter_groupN~...` after
  instantiation.

### Removed
- From the vector-fitting modules: `_full_lstsq_matrices`, `_enforce_conjugacy`,
  the tuple-returning s `optimize_order`, and the `main`/`main2` demos.
- `optical_s_parameter_placeholder`, `SParameterPlaceholder`, `SParameterGroup`,
  and `s_parameter_netlist_to_pcell`.

### Fixed
- Sample mode no longer fails during setup when a circuit has an unconnected or recorded (exposed) logic port. The
  logic terminators inserted for such ports built `SampleModeLogicSignal(voltage=0)`, a field the signal does not
  have; they now emit `SampleModeLogicSignal(value=0)`, matching the default logic output template.
- Sample mode no longer fails with a `KeyError` when a bidirectional port is connected to a one-way port (for
  example a default, bidirectional S-parameter element feeding a photodiode). `_sample_mode_step` now feeds a zero
  signal to every input or bidirectional port where no wave arrives, as `_block_mode_response` already did in block
  mode (a matched termination). The wave travelling back into the one-way port is discarded; use
  `OpticalIsolator` to make that explicit.
- Partially specified `vector_fitting_parameters` are completed with defaults
  in every simulation mode (previously a `KeyError` in block mode).

---

## [0.8.0rc0](https://github.com/BYUCamachoLab/simphony/tree/v0.8.0rc0) - <small>2026-05-29</small>

Release candidate for archiving the current time-domain simulator implementation.

### Added
- Citation metadata for GitHub and Zenodo.
- Release workflow handling for release-candidate GitHub prereleases.

### Fixed
-

### Changed
- Prepared the time-domain simulator branch for Zenodo DOI archival.

---

## [0.7.3](https://github.com/BYUCamachoLab/simphony/tree/v0.7.3) - <small>2025-10-27</small>

Minor bug fixes.

### Added
-

### Fixed
- Bug with sax 15.0.0 and later where simphony fails to import get_ports.
- Bug in SiPANN integration in which parameters passed to `angled_half_ring` were overwritten and `theta` parameter was missing.
- Missing dependency for parsimonious.
- Several pytest issues.
- Syntax errors preventing `make patch`, `make minor`, and `make major` from running.
- Bug with group delay that was ignored in lumerical file parser. Lumerical output files calculated with "include group delay" in the s-parameter matrix sweep dialogue were imported with incorrect phases due to ignoring group delay.

### Changed
-

---

## [0.7.2](https://github.com/BYUCamachoLab/simphony/tree/v0.7.2) - <small>2024-01-09</small>

Minor bug fixes.

### Added
- Note added to documentation informing users that port names must be valid 
  identifiers.

### Fixed
- Bug in loss of waveguide in ideal library was fixed.

### Changed
- Port names in sax are now required to be valid Python identifiers. 
  In practice, this means that spaces previously present in port names are now 
  replaced with underscores.
  
---

## [0.7.1](https://github.com/BYUCamachoLab/simphony/tree/v0.7.1) - <small>2024-01-09</small>

Minor bug fixes.

### Fixed
- Bug in some of the tests after the models were rewritten.
- Bug in string formatting for parameterized filenames in SiEPIC libraries.
  
---

## [0.7.0](https://github.com/BYUCamachoLab/simphony/tree/v0.7.0) - <small>2024-01-06</small>

This is a refactor of simphony that uses [SAX](https://github.com/flaport/sax) 
as the s-parameter solver backend.

### Added

- Quantum simulations tools for simphony. The main advantage here is the use of
  classical s-parameter models for quantum simulations.

### Changed

- The s-parameter solver backend is now SAX.
- Simphony inherits the ability to run simulations on GPU's using 
  [JAX](https://jax.readthedocs.io/en/latest/). This means that simphony code
  now uses ``jax.numpy`` in place of ``numpy``.
- SiPANN wrappers are now built into simphony, instead of into SiPANN. In order
  to use them, you must still install SiPANN.

### Removed

- The majority of the package has been reimplemented or reorganized or made to
  depend on other packages. This means that the majority of the code has been
  removed, and this version of simphony is not compatible with previous 
  releases.

---

## [0.6.1](https://github.com/BYUCamachoLab/simphony/tree/v0.6.1) - <small>2022-02-18</small>

This patch makes the CMRR take beam splitting into account.

---

## [0.6.0](https://github.com/BYUCamachoLab/simphony/tree/v0.6.0) - <small>2022-01-12</small>

This version includes Relative Intensity Noise modeling and CMRR.

### Added

- Laser RIN model
- Differential Detector CMRR

### Changed

- coupling_loss now specified in dB

---

## [0.5.1](https://github.com/BYUCamachoLab/simphony/tree/v0.5.1) - <small>2021-11-09</small>

This patch update makes filtering for simulation devices work again.

---

## [0.5.0](https://github.com/BYUCamachoLab/simphony/tree/v0.5.0) - <small>2021-10-20</small>

This update adds a new way to run simulations. Sources and Detectors can be
connected to circuits during a simulation context. When the context ends,
the sources and detectors disconnect from the circuit so it can be used again.

### Added
- Simulation Contexts
- Noise simulations

---

## [0.4.0](https://github.com/BYUCamachoLab/simphony/tree/v0.4.0) - <small>2021-06-08</small>

This update changes the way components are connected and
pins are handled for the end user, and refactors the API 
substantially.

### Added
- SiPANN Wrapper included in simphony now
- Fix to [issue 17](https://github.com/BYUCamachoLab/SiPANN/issues/17)
  in SiPANN, now devices work in simphony regardless of
  number of pins.

### Changed
- refactored API
- simulator result units match initial units
- reorganize modules
- general code clean up

---

## 0.3.1 - <small>2020-05-19</small>

Some developer updates are mainly included in this release, along with a switch
back to the MIT License (from the GPLv3+ License).

### Added
- Pre-commit hooks added to assist with code quality.
- Bump2version (pip) now manages version numbering throughout the codebase.
- [#42](https://github.com/BYUCamachoLab/simphony/pull/42) Added the ability to
    simultaneously sweep over multiple inputs.

### Changed
- Switched back to the MIT License from the GPLv3+.

### Removed
- Some of the source files taken from the SiEPIC-Tools and SiEPIC EBeam PDK 
    packages, which were causing issues with the black codeformatter and were
    unnecessary (as we only use the data files for the compact models anyway).
- The (unimplemented) classes `SinglePortSweepSimulation` and 
    `MultiInputSweepSimulation` were removed in favor of adding single/multi
    input abilities to the base class `SweepSimulation`.

---

## [0.3.0](https://github.com/BYUCamachoLab/simphony/tree/v0.3.0) - <small>2020-05-18</small>

This version is a complete codebase rewrite implementing a much more
human-friendly way of defining circuits and running simulations. 

Circuits are now defined and stored in a clear, easy-to-understand 
object-oriented way. Integration with other packages should be easy, and the
creation of model libraries or other things that extend the functionality of
Simphony should fit easily into the existing framework.

NOTE: THIS VERSION IS NOT BACKWARDS COMPATIBLE.

### Added
- [#31](https://github.com/sequoiap/simphony/issues/31) Simphony was placed 
    under continuous integration to ensure code health.
- [#11](https://github.com/BYUCamachoLab/simphony/issues/11) Examples and 
    documentation were created and are hosted online at 
    https://simphonyphotonics.readthedocs.io/
- Nearly the entire SiEPIC EBeam PDK Compact Model Library is available.
- Parser compatible with circuit files exported by SiEPIC-Tools in KLayout
    allows Simphony to perform simulations on files created in KLayout.

### Changed
- Entire package was rewritten from previous versions.

### Removed
- Simphony simulation engine completely rewritten. Former scripts are not 
    compatible with this version and will need to be rewritten.

---

## 0.2.1 - <small>2019-08-07</small>

Some minor updates are included in this version.

### Added
- [#10](https://github.com/sequoiap/simphony/issues/10) ENHANCEMENT: Extras can
    now be passed in to the ebeam waveguide model to modify default parameters
    for central wavelength, effective index, group index, and dispersion.

### Changed
- README updated

### Removed
- 

---

## [0.2.0](https://github.com/BYUCamachoLab/simphony/tree/v0.2.0) - <small>2019-08-07</small>

Due to a complete code overhaul, this version is incompatible with previous 
versions of Simphony. Typically, when a release is incompatible, the MAJOR
version number is bumped. However, since this software is still in the first
stages of development, bumping the MINOR version symbolizes major changes
until the version 1 is officially released.

### Added
- Since we only need two of the 'connect' algorithms from scikit-rf, they were
    brought over into this library to reduce the number of dependencies.
- Added test cases using the pytest framework
- Models are now cached during simulation to avoid repeating calculations
- Logging is now the method of choice for getting info messages from the program
- Simulation runtime is now logged at the INFO level
- Documentation! Built using Sphinx.

### Changed
- Simphony is now segmented into three modules: core, simulation, and DeviceLibrary
- New component implementation methods (simphony.core.base.ComponentModel)
- Rebuilt device library to match new component implementations
- Device library no long reads data files for s-parameters, as they've been 
    converted and are now stored as .npz files.
- [#6](https://github.com/sequoiap/simphony/pull/6): ENHANCEMENT: Framework 
    rebuild, allows for easier implementation of custom component models and
    libraries.

### Removed
- Dependencies on scikit-rf, jsons, and matplotlib have been removed.
- Netlist export functionality no longer exists since netlists can be 
    scripted in Python.

---

## 0.1.5 - <small>2019-06-02</small>

### Added
- Waveguide parameters now calculated based off new regression model provided by Easton Potokar.
- [#3](https://github.com/sequoiap/simphony/pull/3): ENHANCEMENT: Add functionality for multi-input simulations

### Changed
- Dependencies are slightly more flexible now, not pinned to a specific version of software.

### Removed
- Dependencies on TensorFlow, Keras, and h5py have been removed since the waveguide model has been replaced.
- Removed the "settings" gui, as it's been migrated over to SiEPIC-Simphony.
- Persistent settings that should only really be in the SiEPIC-Simphony integration package were removed from here and implemented there instead.

---

## 0.1.4 - <small>2019-05-31</small>

### Added
- N/A

### Changed
- Dependencies are slightly more flexible now, not pinned to a specific version of software

### Removed
- circuit_simulation.py, a GUI primarily from when package was part of SiEPIC-Tools
- monte_carlo_simulation.py, a GUI primarily from when package was part of SiEPIC-Tools

---

## 0.1.2 - <small>2019-05-30</small>

### Added
- setup.py includes data files in build now

### Changed
- N/A

### Removed
- N/A
