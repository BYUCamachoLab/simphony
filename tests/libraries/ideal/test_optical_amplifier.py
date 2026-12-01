"""OpticalAmplifier: linear gain plus white ASE of PSD n_sp h nu (G - 1)."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import h as PLANCK
from scipy.constants import speed_of_light

from simphony.circuit.circuit import Circuit
from simphony.libraries.ideal.amplifiers import OpticalAmplifier, ase_power_spectral_density
from simphony.libraries.ideal.sources import OpticalSource
from simphony.signal.block_mode import BlockModeOpticalSignal
from simphony.simulation.block_mode import BlockModeSimulation, BlockModeSimulationParameters
from simphony.simulation.sample_mode import SampleModeSimulation, SampleModeSimulationParameters

DT = 1e-13
WL = jnp.array([1.55e-6])
NETLIST = {"instances": {"src": "source", "amp": "amp"}, "connections": {"src,o0": "amp,in"},
           "ports": {"out": "amp,out"}}
MODELS = {"source": OpticalSource, "amp": OpticalAmplifier}


def run(mode, envelope, **amp):
    n = envelope.shape[0]
    cls_params, cls_sim = {"sample": (SampleModeSimulationParameters, SampleModeSimulation),
                           "block": (BlockModeSimulationParameters, BlockModeSimulation)}[mode]
    params = cls_params(dt=DT, num_time_steps=n, mode_identifiers=("te",), optical_baseband_wavelengths=WL)
    settings = {"src": {"envelope": BlockModeOpticalSignal(amplitude=jnp.asarray(envelope), wavelength=WL)},
                "amp": amp}
    result = cls_sim(Circuit(NETLIST, MODELS), settings, simulation_parameters=params).run()
    return np.asarray(result.output_signals["out"].amplitude).reshape(n)


def cw(n, power=1e-3):
    return np.full((n, 1, 1), np.sqrt(power), complex)


@pytest.mark.parametrize("mode", ["sample", "block"])
def test_noiseless_gain(mode):
    out = run(mode, cw(16), gain_dB=13.0, noise=False)
    out = out[1:] if mode == "sample" else out          # sample mode: the connection adds one sample of delay
    np.testing.assert_allclose(np.abs(out) ** 2, 1e-3 * 10 ** 1.3)


def test_psd_formula():
    nu = speed_of_light / 1.55e-6
    assert float(ase_power_spectral_density(20.0, 6.0, 1.55e-6)) == pytest.approx(10**0.6 / 2 * PLANCK * nu * 99)


@pytest.mark.parametrize("mode", ["sample", "block"])
def test_ase_power_and_whiteness(mode):
    n = 4000
    out = run(mode, np.zeros((n, 1, 1), complex), gain_dB=20.0, noise_figure_dB=6.0, seed=3)
    expected = float(ase_power_spectral_density(20.0, 6.0, 1.55e-6)) / DT       # PSD x simulated bandwidth
    assert np.mean(np.abs(out) ** 2) == pytest.approx(expected, rel=0.1)
    spectrum = np.abs(np.fft.fft(out.reshape(8, -1), axis=1)) ** 2
    halves = spectrum.mean(0).reshape(2, -1).mean(1)                           # flat: both halves equal
    assert halves[0] == pytest.approx(halves[1], rel=0.15)


def test_seeds_give_independent_noise():
    a = run("sample", np.zeros((200, 1, 1), complex), seed=1)
    b = run("sample", np.zeros((200, 1, 1), complex), seed=2)
    assert abs(np.vdot(a, b)) < 0.3 * np.linalg.norm(a) * np.linalg.norm(b)
