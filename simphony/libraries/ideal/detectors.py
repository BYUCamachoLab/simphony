"""Photodetectors."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from simphony.component.component import BlockModeComponent, SampleModeComponent
from simphony.component.port import Port
from simphony.signal.block_mode import BlockModeElectricalSignal
from simphony.signal.sample_mode import SampleModeElectricalSignal


class Photodetector(SampleModeComponent, BlockModeComponent):
    """Square-law photodiode with a transimpedance amplifier.

        v = transimpedance * responsivity * P,    P = sum over modes and baseband wavelengths of |E|^2

    The optical envelope is in sqrt(W), so P is in W. Summing |E|^2 over baseband wavelengths drops the beat
    notes between them; to detect beats between channels, put them in one baseband envelope.

    `bandwidth` (Hz), if given, filters v with two cascaded one-pole low-passes, each with its -3 dB point at
    `bandwidth` (a simple TIA response), discretised exactly for an input held over each sample. `None` (default)
    is an ideal, instantaneous detector. No detector noise is added.

    Ports:
        o0 (optical, input), e0 (electrical, output).
    """

    ports = [
        Port(name="o0", type="optical", directionality="input"),
        Port(name="e0", type="electrical", directionality="output"),
    ]

    def __init__(self, simulation_parameters, *, responsivity=1.0, transimpedance=1.0, bandwidth=None):
        self.gain = float(responsivity) * float(transimpedance)
        self.bandwidth = None if bandwidth is None else float(bandwidth)

    def _alpha(self, dt):
        return -np.expm1(-2 * np.pi * self.bandwidth * dt)

    def sample_mode_initial_state(self, simulation_parameters):
        return jnp.zeros(2)

    def sample_mode_step(self, inputs, state, simulation_state, simulation_parameters):
        v = self.gain * jnp.sum(jnp.abs(inputs["o0"].amplitude) ** 2)
        if self.bandwidth is not None:
            a = self._alpha(simulation_parameters.dt)
            s1 = state[0] + a * (v - state[0])
            s2 = state[1] + a * (s1 - state[1])
            state, v = jnp.stack([s1, s2]), s2
        return {"e0": SampleModeElectricalSignal(voltage=v)}, state

    def block_mode_response(self, inputs: dict, simulation_parameters):
        amplitude = inputs["o0"].amplitude                       # (T, L, M)
        v = self.gain * jnp.sum(jnp.abs(amplitude) ** 2, axis=(1, 2))
        if self.bandwidth is not None:
            a = self._alpha(simulation_parameters.dt)

            def step(s, x):
                s1 = s[0] + a * (x - s[0])
                s2 = s[1] + a * (s1 - s[1])
                return jnp.stack([s1, s2]), s2

            _, v = jax.lax.scan(step, jnp.zeros(2), v)
        return {"e0": BlockModeElectricalSignal(voltage=v)}
