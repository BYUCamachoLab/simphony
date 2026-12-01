"""Tests for the data-passivity check that runs before an S-parameter element is fitted (`data_passivity`)."""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import speed_of_light

from simphony.libraries.ideal.s_parameters import optical_s_parameter
from simphony.simulation.sample_mode import SampleModeSimulationParameters
from simphony.time_domain.vector_fitting.passivity import (
    DATA_PASSIVITY_TARGET,
    preprocess_data_passivity,
)

WL0 = 1.55e-6
DT = 1e-12


def _lossy_delay(gain):
    def model(wl=1.55):
        f = speed_of_light / (jnp.asarray(wl) * 1e-6)
        s21 = gain * jnp.exp(2j * jnp.pi * f * 0.3e-12)
        return {("o1", "o2"): s21, ("o2", "o1"): s21}

    return model


def _data(gain, n=50):
    phase = np.exp(1j * np.linspace(0, 3, n))
    H = np.zeros((n, 2, 2), complex)
    H[:, 0, 1] = H[:, 1, 0] = gain * phase
    return H


def test_passive_data_is_silent_and_unchanged():
    H = _data(0.9)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out, report = preprocess_data_passivity(H)
    assert np.array_equal(out, H)
    assert report.scale == 1.0
    assert report.max_singular_value == pytest.approx(0.9)


def test_active_data_warns_by_default():
    with pytest.warns(UserWarning, match="not passive"):
        out, report = preprocess_data_passivity(_data(1.01))
    assert report.max_singular_value == pytest.approx(1.01)
    assert report.scale == 1.0


def test_passive_mode_scales_to_target():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out, report = preprocess_data_passivity(_data(1.01), "passive")
    assert np.linalg.svd(out, compute_uv=False).max() == pytest.approx(DATA_PASSIVITY_TARGET)
    assert report.scale == pytest.approx(DATA_PASSIVITY_TARGET / 1.01)


def test_passive_mode_leaves_data_below_target_alone():
    out, report = preprocess_data_passivity(_data(0.95), "passive")
    assert report.scale == 1.0


def test_active_mode_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out, report = preprocess_data_passivity(_data(1.5), "active")
    assert report.scale == 1.0


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        preprocess_data_passivity(_data(0.9), "lossy")


def _element(gain, **vf):
    params = SampleModeSimulationParameters(
        dt=DT, num_time_steps=4, mode_identifiers=("te",), optical_baseband_wavelengths=jnp.array([WL0])
    )
    settings = {
        "vector_fitting_parameters": dict(model_order=4, num_frequency_samples=200, center_wavelength=WL0,
                                          spectral_range=(1.549e-6, 1.551e-6), **vf),
        "port_directionality": {"o1": "input", "o2": "output"},
    }
    return optical_s_parameter(_lossy_delay(gain))(params, **settings), params


def test_element_warns_and_passive_scales():
    element, params = _element(1.01)
    with pytest.warns(UserWarning, match="data_passivity"):
        element._state_space(params)
    element, params = _element(1.01, data_passivity="passive")
    ss = element._state_space(params)
    A, B, C, D = (np.asarray(ss[k]) for k in "ABCD")
    z = np.exp(-2j * np.pi * np.linspace(-1e8, 1e8, 5) * DT)
    H = np.array([C @ np.linalg.solve(zk * np.eye(A.shape[0]) - A, B) + D for zk in z])
    assert np.abs(H).max() == pytest.approx(DATA_PASSIVITY_TARGET, rel=1e-3)


def test_active_with_enforcement_raises():
    element, params = _element(1.01, data_passivity="active", passivity="enforce")
    with pytest.raises(ValueError, match="cannot be combined"):
        element._state_space(params)
