"""PRBSSource: a maximal-length LFSR bit stream, held for `samples_per_bit` samples, in sample and block mode."""

import jax.numpy as jnp
import numpy as np
import pytest

from simphony.circuit.circuit import Circuit
from simphony.libraries.ideal.sources import PRBSSource
from simphony.simulation.block_mode import BlockModeSimulation, BlockModeSimulationParameters
from simphony.simulation.sample_mode import SampleModeSimulation, SampleModeSimulationParameters

DT = 1e-12
WL = jnp.array([1.55e-6])
NETLIST = {"instances": {"prbs": "prbs"}, "connections": {}, "ports": {"v": "prbs,e0", "bit": "prbs,bit"}}


def run(mode, n, **settings):
    cls_params, cls_sim = {"sample": (SampleModeSimulationParameters, SampleModeSimulation),
                           "block": (BlockModeSimulationParameters, BlockModeSimulation)}[mode]
    params = cls_params(dt=DT, num_time_steps=n, mode_identifiers=("te",), optical_baseband_wavelengths=WL)
    result = cls_sim(Circuit(NETLIST, {"prbs": PRBSSource}), {"prbs": settings}, simulation_parameters=params).run()
    return (np.asarray(result.output_signals["v"].voltage).reshape(-1),
            np.asarray(result.output_signals["bit"].voltage).reshape(-1).round().astype(int))


@pytest.mark.parametrize("order", [7, 9])
def test_maximal_length(order):
    bits = PRBSSource(None, order=order).bits(2 * (2**order - 1))
    period = 2**order - 1
    np.testing.assert_array_equal(bits[:period], bits[period:])
    assert bits[:period].sum() == 2 ** (order - 1)          # 2^(n-1) ones per period
    for p in range(1, period):                               # no shorter period
        if period % p == 0:
            assert not np.array_equal(bits[:p], bits[p:2 * p])


def test_sample_mode_holds_bits_and_maps_voltage():
    v, bit = run("sample", 60, order=7, samples_per_bit=4, v_low=-1.0, v_high=2.0, seed=3, delay_samples=2)
    expected = PRBSSource(None, order=7, samples_per_bit=4, seed=3, delay_samples=2).bits(60)
    np.testing.assert_array_equal(bit, expected)
    np.testing.assert_allclose(v, np.where(expected == 1, 2.0, -1.0))
    edges = np.flatnonzero(np.diff(expected)) + 1
    assert np.all((edges - 2) % 4 == 0)                      # bit edges at delay + k * samples_per_bit


def test_block_mode_matches_sample_mode():
    kw = dict(order=9, samples_per_bit=3, v_low=0.5, v_high=2.5, seed=11)
    vs, bs = run("sample", 50, **kw)
    vb, bb = run("block", 50, **kw)
    np.testing.assert_array_equal(bs, bb)
    np.testing.assert_allclose(vs, vb)


def test_seeds_decorrelate():
    a = PRBSSource(None, order=7, seed=1).bits(127)
    b = PRBSSource(None, order=7, seed=40).bits(127)
    assert not np.array_equal(a, b)


def test_bad_order():
    with pytest.raises(ValueError):
        PRBSSource(None, order=8)
