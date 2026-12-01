"""Logic ports in sample mode: unconnected and recorded logic ports get logic terminators, which must build valid
SampleModeLogicSignals (they used to pass a nonexistent `voltage` field and crash the simulation's setup)."""

import jax.numpy as jnp
import numpy as np

from simphony.circuit.circuit import Circuit
from simphony.component.component import SampleModeComponent
from simphony.component.port import Port
from simphony.libraries.ideal.multirate import Decimator
from simphony.signal.sample_mode import SampleModeLogicSignal
from simphony.simulation.sample_mode import SampleModeSimulation, SampleModeSimulationParameters

DT = 1e-12
N = 8


class Toggle(SampleModeComponent):
    """Logic output q = (sample index mod 2) AND en (en: logic input, 1 if driven high)."""

    ports = [Port(name="en", type="logic", directionality="input"),
             Port(name="q", type="logic", directionality="output")]

    def __init__(self, simulation_parameters, *, force=False):
        self.force = force

    def sample_mode_initial_state(self, simulation_parameters):
        return jnp.asarray(0)

    def sample_mode_step(self, inputs, state, simulation_state, simulation_parameters):
        en = 1 if self.force else jnp.asarray(inputs["en"].value)
        return {"q": SampleModeLogicSignal(value=(state % 2) * en)}, state + 1


def run(netlist, settings):
    params = SampleModeSimulationParameters(dt=DT, num_time_steps=N, mode_identifiers=("te",))
    models = {"toggle": Toggle, "decimator": Decimator}
    result = SampleModeSimulation(Circuit(netlist, models), settings, simulation_parameters=params).run()
    return {k: np.asarray(v.value).reshape(-1) for k, v in result.output_signals.items()}


def test_exposed_logic_output_is_recorded():
    out = run({"instances": {"t": "toggle"}, "connections": {}, "ports": {"q": "t,q"}}, {"t": {"force": True}})
    np.testing.assert_array_equal(out["q"], np.arange(N) % 2)


def test_unconnected_logic_input_receives_zero():
    out = run({"instances": {"t": "toggle"}, "connections": {}, "ports": {"q": "t,q"}}, {"t": {}})
    np.testing.assert_array_equal(out["q"], 0)


def test_logic_output_through_a_decimator():
    out = run({"instances": {"t": "toggle", "d": "decimator"}, "connections": {"t,q": "d,in"},
               "ports": {"q": "d,out"}}, {"t": {"force": True}, "d": {"factor": 2, "offset": 0}})
    # the connection delays q by one sample: tick 0 sees the initial (zero) logic signal, ticks 2, 4, 6 see q at
    # samples 1, 3, 5
    np.testing.assert_array_equal(out["q"], [0, 1, 1, 1])
