"""Optical amplifiers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import h as PLANCK
from scipy.constants import speed_of_light

from simphony.component.component import BlockModeComponent, SampleModeComponent
from simphony.component.port import Port
from simphony.signal.block_mode import BlockModeOpticalSignal
from simphony.signal.sample_mode import SampleModeOpticalSignal

# Separates this component's whole-run (block mode) key stream from other components'.
_AMPLIFIER_KEY_SALT = 0xA5E


def ase_power_spectral_density(gain_dB, noise_figure_dB, wavelength):
    """ASE power spectral density at an amplifier's output, W/Hz in one polarisation: n_sp h nu (G - 1), with the
    spontaneous-emission factor n_sp = NF / 2 (the high-gain limit of NF = 2 n_sp (G - 1) / G + 1 / G)."""
    nu = speed_of_light / jnp.asarray(wavelength)
    gain = 10 ** (gain_dB / 10)
    return 10 ** (noise_figure_dB / 10) / 2 * PLANCK * nu * (gain - 1)


def _complex_normal(key, shape):
    k1, k2 = jax.random.split(key)
    return (jax.random.normal(k1, shape) + 1j * jax.random.normal(k2, shape)) / np.sqrt(2)


class OpticalAmplifier(SampleModeComponent, BlockModeComponent):
    """Linear optical amplifier (an SOA or EDFA below saturation) with amplified spontaneous emission (ASE).

        out = sqrt(G) * in + n

    `n` is complex white Gaussian noise in the first mode of every baseband wavelength (the amplifier is assumed
    polarisation-maintaining; ASE in the orthogonal polarisation is not modelled), with the power spectral density
    of `ase_power_spectral_density` at that wavelength. Per sample its variance is PSD / dt, so the ASE is white
    over the whole simulated band of +-1/(2 dt) around each baseband wavelength, as real ASE is over THz. A
    detector after the amplifier collects the ASE over its whole optical bandwidth, so filter the output (as a
    receiver does) wherever that matters.

    The output port is one-way: a wave travelling back into it is discarded, so the amplifier also acts as an
    isolator. Put an `OpticalIsolator` after it to make that explicit and to observe the reflected wave.

    Parameters:
        gain_dB: power gain G in dB.
        noise_figure_dB: noise figure in dB.
        noise: False gives the noiseless gain (for references and checks).
        seed: folded into the simulation's random keys, so several amplifiers draw independent noise.

    Noise realisations differ between sample and block mode (sample mode draws from the simulator's per-step key;
    block mode draws the whole run at once); their statistics are the same.

    Ports:
        in (optical, input), out (optical, output).
    """

    ports = [
        Port(name="in", type="optical", directionality="input"),
        Port(name="out", type="optical", directionality="output"),
    ]

    def __init__(self, simulation_parameters, *, gain_dB=20.0, noise_figure_dB=6.0, noise=True, seed=0):
        self.gain_dB = float(gain_dB)
        self.noise_figure_dB = float(noise_figure_dB)
        self.amplitude_gain = 10 ** (self.gain_dB / 20)
        self.noise = bool(noise)
        self.seed = int(seed)

    def _sigma(self, wavelength, dt):
        """Per-sample noise standard deviation (sqrt(W)) at each baseband wavelength, shape (L, 1)."""
        psd = ase_power_spectral_density(self.gain_dB, self.noise_figure_dB, wavelength)
        return jnp.sqrt(psd / dt)[:, None]

    def _noise_mask(self, num_modes):
        return jnp.zeros(num_modes).at[0].set(1.0)

    def sample_mode_initial_state(self, simulation_parameters):
        return jnp.asarray(0)

    def sample_mode_step(self, inputs, state, simulation_state, simulation_parameters):
        signal = inputs["in"]
        out = self.amplitude_gain * signal.amplitude
        if self.noise:
            key = jax.random.fold_in(simulation_state.prng_key, _AMPLIFIER_KEY_SALT + self.seed)
            sigma = self._sigma(signal.wavelength, simulation_parameters.dt)
            out = out + sigma * self._noise_mask(out.shape[1]) * _complex_normal(key, out.shape)
        return {"out": SampleModeOpticalSignal(amplitude=out, wavelength=signal.wavelength)}, state

    def block_mode_response(self, inputs: dict, simulation_parameters):
        signal = inputs["in"]
        out = self.amplitude_gain * signal.amplitude
        if self.noise:
            key = jax.random.fold_in(jax.random.PRNGKey(simulation_parameters.seed), _AMPLIFIER_KEY_SALT + self.seed)
            sigma = self._sigma(signal.wavelength, simulation_parameters.dt)
            out = out + sigma[None] * self._noise_mask(out.shape[2]) * _complex_normal(key, out.shape)
        return {"out": BlockModeOpticalSignal(amplitude=out, wavelength=signal.wavelength)}
