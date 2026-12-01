"""Photodetector: v = transimpedance * responsivity * |E|^2, optionally through a two-pole TIA response."""

import jax.numpy as jnp
import numpy as np
import pytest

from simphony.circuit.circuit import Circuit
from simphony.libraries.ideal.detectors import Photodetector
from simphony.libraries.ideal.sources import OpticalSource
from simphony.signal.block_mode import BlockModeOpticalSignal
from simphony.simulation.block_mode import BlockModeSimulation, BlockModeSimulationParameters
from simphony.simulation.sample_mode import SampleModeSimulation, SampleModeSimulationParameters

DT = 1e-12
WL = jnp.array([1.55e-6])
NETLIST = {"instances": {"src": "source", "pd": "pd"}, "connections": {"src,o0": "pd,o0"}, "ports": {"v": "pd,e0"}}


def run(mode, envelope, **pd):
    n = envelope.shape[0]
    cls_params, cls_sim = {"sample": (SampleModeSimulationParameters, SampleModeSimulation),
                           "block": (BlockModeSimulationParameters, BlockModeSimulation)}[mode]
    params = cls_params(dt=DT, num_time_steps=n, mode_identifiers=("te",), optical_baseband_wavelengths=WL)
    settings = {"src": {"envelope": BlockModeOpticalSignal(amplitude=jnp.asarray(envelope), wavelength=WL)},
                "pd": pd}
    result = cls_sim(Circuit(NETLIST, {"source": OpticalSource, "pd": Photodetector}), settings,
                     simulation_parameters=params).run()
    v = np.asarray(result.output_signals["v"].voltage).reshape(n)
    return v[1:] if mode == "sample" else v[:-1]           # sample mode: one sample of connection delay


def step_input(n, power=2e-3):
    e = np.zeros((n, 1, 1), complex)
    e[n // 4:] = np.sqrt(power) * np.exp(1j * 0.7)
    return e


@pytest.mark.parametrize("mode", ["sample", "block"])
def test_ideal_detector(mode):
    v = run(mode, step_input(40), responsivity=0.8, transimpedance=500.0)
    expected = np.where(np.arange(39) >= 10, 0.8 * 500.0 * 2e-3, 0.0)
    np.testing.assert_allclose(v, expected, atol=1e-12)


@pytest.mark.parametrize("mode", ["sample", "block"])
def test_two_pole_step_response(mode):
    bw = 20e9
    v = run(mode, step_input(400), bandwidth=bw)
    a = -np.expm1(-2 * np.pi * bw * DT)
    k = np.arange(1, 300)
    step = 1 - (1 - a) ** (k + 1) - (k + 1) * a * (1 - a) ** k      # two cascaded one-pole steps, held input
    np.testing.assert_allclose(v[100:399], 2e-3 * step, rtol=1e-6, atol=1e-12)
    assert v[-1] == pytest.approx(2e-3, rel=1e-6)


def test_block_matches_sample():
    e = step_input(200) * (1 + 0.3 * np.sin(np.arange(200) / 7.0))[:, None, None]
    np.testing.assert_allclose(run("sample", e, bandwidth=50e9), run("block", e, bandwidth=50e9), rtol=1e-9,
                               atol=1e-15)
