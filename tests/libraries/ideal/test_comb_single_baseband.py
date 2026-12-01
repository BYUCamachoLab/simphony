"""OpticalCombSource with `baseband_wavelength`: all lines as frequency offsets in one baseband envelope."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import speed_of_light as C

from simphony.circuit.circuit import Circuit
from simphony.libraries.ideal.sources import OpticalCombSource
from simphony.simulation.block_mode import BlockModeSimulation, BlockModeSimulationParameters
from simphony.simulation.sample_mode import SampleModeSimulation, SampleModeSimulationParameters

DT = 1e-14                       # +-50 THz simulated band
N = 1000                         # 10 ps: 100 GHz bins
WL0 = 1.55e-6
F0 = C / WL0
OFFSETS = np.array([-2e12, -0.5e12, 1e12, 3e12])          # whole multiples of the 100 GHz bin
LINES = C / (F0 + OFFSETS)
POWERS = np.array([1e-3, 2e-3, 0.5e-3, 1.5e-3])
NETLIST = {"instances": {"comb": "comb"}, "connections": {}, "ports": {"out": "comb,o0"}}


def run(mode, wavelengths, **comb):
    cls_params, cls_sim = {"sample": (SampleModeSimulationParameters, SampleModeSimulation),
                           "block": (BlockModeSimulationParameters, BlockModeSimulation)}[mode]
    params = cls_params(dt=DT, num_time_steps=N, mode_identifiers=("te",),
                        optical_baseband_wavelengths=jnp.asarray(wavelengths))
    result = cls_sim(Circuit(NETLIST, {"comb": OpticalCombSource}), {"comb": comb}, simulation_parameters=params).run()
    return np.asarray(result.output_signals["out"].amplitude)


@pytest.mark.parametrize("mode", ["sample", "block"])
def test_lines_appear_at_their_offsets_with_their_powers(mode):
    a = run(mode, [WL0], wavelength=jnp.asarray(LINES), baseband_wavelength=WL0, power=jnp.asarray(POWERS))
    a = a.reshape(N)
    spectrum = np.abs(np.fft.fft(a) / N) ** 2                # e^{-i 2 pi f t} lands in numpy bin -f
    bins = np.round(-OFFSETS * N * DT).astype(int) % N
    np.testing.assert_allclose(spectrum[bins], POWERS, rtol=1e-9)
    assert spectrum.sum() == pytest.approx(POWERS.sum(), rel=1e-9)


def test_sample_matches_block():
    kw = dict(wavelength=jnp.asarray(LINES), baseband_wavelength=WL0, power=jnp.asarray(POWERS))
    np.testing.assert_allclose(run("sample", [WL0], **kw).reshape(N), run("block", [WL0], **kw).reshape(N),
                               rtol=1e-9, atol=1e-12)


def test_default_path_unchanged():
    a = run("sample", LINES, wavelength=jnp.asarray(LINES))
    assert a.shape == (N, 4, 1)
    np.testing.assert_allclose(a, 1.0)


def test_line_outside_band_raises():
    with pytest.raises(ValueError, match="outside the simulated band"):
        run("sample", [WL0], wavelength=jnp.asarray([C / (F0 + 60e12)]), baseband_wavelength=WL0)
