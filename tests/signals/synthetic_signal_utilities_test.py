# Synthetic Satellite Telemetry
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

"""Tests for synthetic signals utilities"""

# import pytest
import numpy as np
from scipy import signal as sg
from synthetic_satellite_telemetry.signals import Utilities as syut

SEED = 42


def test_settings():
    """default settings"""
    expected_settings = {
        "signal_type": "sine",
        "frequency": 2,
        "amplitude": 5,
        "resolution": 30,
        "points": 1000,
        "step_duration": 500,
        "modes": [2, 3, 8],
        "zero_count": 180,
        "one_count": 20,
        "random_seed": 0,
        "offset": 0.0,
        "reset": None,
        "slope": 0.2,
        "real_signal": np.array(
            [
                -3.94769483,
                -10.56303653,
                10.43646649,
                -2.04759175,
                26.77398266,
                7.35985615,
                11.37183364,
                16.60376754,
                18.14605943,
                10.32831841,
            ]
        ),
        "real_signal_frequency": 3,
    }
    generated_settings = syut.settings()
    assert len(expected_settings) == len(generated_settings)
    assert all(
        (
            expected_setting == generated_setting
            if not isinstance(expected_setting, np.ndarray)
            else False in np.equal(expected_setting, generated_setting)
        )
        for expected_setting, generated_setting in zip(
            expected_settings.values(), generated_settings.values()
        )
    )


def test_settings_via_parameters():
    """default settings"""
    expected_settings = {
        "signal_type": "sine",
        "frequency": 0.002,
        "amplitude": 5,
        "resolution": 30,
        "points": 1000,
        "step_duration": 500,
        "modes": [2, 3, 8],
        "zero_count": 180,
        "one_count": 20,
        "random_seed": 0,
        "offset": 0.0,
        "reset": None,
        "slope": 0.2,
        "real_signal": np.array(
            [
                -3.94769483,
                -10.56303653,
                10.43646649,
                -2.04759175,
                26.77398266,
                7.35985615,
                11.37183364,
                16.60376754,
                18.14605943,
                10.32831841,
            ]
        ),
        "real_signal_frequency": 3,
    }
    generated_settings = syut.settings(**expected_settings)
    assert len(expected_settings) == len(generated_settings)
    assert expected_settings["signal_type"] == generated_settings["signal_type"]
    assert expected_settings["frequency"] == generated_settings["frequency"]
    assert [
        i == j
        for i, j in zip(
            expected_settings["real_signal"], generated_settings["real_signal"]
        )
    ]
    # assert all(
    #     expected_setting == generated_setting
    #     if not isinstance(expected_setting, np.ndarray)
    #     else False in np.equal(expected_setting, generated_setting)
    #     for expected_setting, generated_setting in zip(expected_settings.values(), generated_settings.values())
    # ), generated_settings


def test_generate_signal_flat():
    """Short flat signal with default settings"""
    expected_signal = np.ones(1000) * 5
    generated_signal = syut.generate_signal(signal_type="flat")
    assert expected_signal.size == generated_signal.size
    assert np.sum(expected_signal) == np.sum(generated_signal)
    assert all(
        expected == generated
        for expected, generated in zip(expected_signal, generated_signal)
    )


def test_generate_signal_sine():
    """Sine signal with default settings"""
    expected_signal = np.array([])
    for point in range(syut.settings()["points"]):
        expected_signal = np.append(
            expected_signal,
            syut.settings()["amplitude"]
            * np.sin(
                syut.settings()["frequency"] * point * syut.settings()["resolution"]
            ),
        )
    generated_signal = syut.generate_signal(signal_type="sine")
    assert expected_signal.size == generated_signal.size
    assert np.sum(expected_signal) == np.sum(generated_signal)
    assert all(
        expected == generated
        for expected, generated in zip(expected_signal, generated_signal)
    )


def test_generate_signal_cosine():
    """Cosine signal with default settings"""
    expected_signal = np.array([])
    for point in range(syut.settings()["points"]):
        expected_signal = np.append(
            expected_signal,
            syut.settings()["amplitude"]
            * np.cos(
                syut.settings()["frequency"] * point * syut.settings()["resolution"]
            ),
        )
    generated_signal = syut.generate_signal(signal_type="cosine")
    assert expected_signal.size == generated_signal.size
    assert np.sum(expected_signal) == np.sum(generated_signal)
    assert all(
        expected == generated
        for expected, generated in zip(expected_signal, generated_signal)
    )


def test_generate_signal_square():
    """Square signal with default settings"""
    expected_signal = np.array([])
    for point in range(syut.settings()["points"]):
        expected_signal = np.append(
            expected_signal,
            syut.settings()["amplitude"]
            * sg.square(
                syut.settings()["frequency"] * point * syut.settings()["resolution"]
            ),
        )
    generated_signal = syut.generate_signal(signal_type="square")
    assert expected_signal.size == generated_signal.size
    assert np.sum(expected_signal) == np.sum(generated_signal)
    assert all(
        expected == generated
        for expected, generated in zip(expected_signal, generated_signal)
    )


def test_generate_signal_triangle():
    """Triangle signal with default settings"""
    expected_signal = np.array([])
    for point in range(syut.settings()["points"]):
        expected_signal = np.append(
            expected_signal,
            syut.settings()["amplitude"]
            * sg.sawtooth(
                syut.settings()["frequency"] * point * syut.settings()["resolution"],
                width=0.5,
            ),
        )
    generated_signal = syut.generate_signal(signal_type="triangle")
    assert expected_signal.size == generated_signal.size
    assert np.sum(expected_signal) == np.sum(generated_signal)
    assert all(
        expected == generated
        for expected, generated in zip(expected_signal, generated_signal)
    )


def test_generate_signal_step():
    """Step signal with default settings"""
    expected_signal = np.array([])
    for point in range(syut.settings()["points"]):
        expected_signal = np.append(
            expected_signal,
            (
                0
                if point < syut.settings()["step_duration"]
                else syut.settings()["amplitude"]
            ),
        )
    generated_signal = syut.generate_signal(signal_type="step")
    assert expected_signal.size == generated_signal.size
    assert np.sum(expected_signal) == np.sum(generated_signal)
    assert all(
        expected == generated
        for expected, generated in zip(expected_signal, generated_signal)
    )


def test_generate_signal_steps():
    """Steps signal with default settings"""
    step_duration = 50
    generated_signal = syut.generate_signal(
        signal_type="steps", step_duration=step_duration
    )
    assert generated_signal[0] < generated_signal[step_duration]
    assert generated_signal[0] < generated_signal[-1]


def test_generate_signal_steps_random():
    """Random steps signal with default settings"""
    step_duration = 50
    generated_signal = syut.generate_signal(
        signal_type="steps_random", step_duration=step_duration
    )
    assert generated_signal[0] <= generated_signal[step_duration]
    assert generated_signal[0] < generated_signal[-1]


def test_generate_signal_binary():
    """binary signal with default settings"""
    generated_signal = syut.generate_signal(signal_type="binary")
    assert generated_signal.size == syut.settings()["points"]
    assert generated_signal[syut.settings()["zero_count"] - 1] == 0
    assert (
        generated_signal[
            syut.settings()["zero_count"] + syut.settings()["one_count"] - 1
        ]
        == syut.settings()["amplitude"]
    )


def test_generate_signal_modes_changes():
    """Modes signal with default settings"""
    generated_signal = syut.generate_signal(signal_type="modes")
    assert generated_signal.size == syut.settings()["points"]
    assert (
        generated_signal.max()
        == max(syut.settings()["modes"]) * syut.settings()["amplitude"]
    )
    assert (
        generated_signal.min()
        == min(syut.settings()["modes"]) * syut.settings()["amplitude"]
    )


def test_generate_signal_modes_changes_random():
    """Modes signal with default settings"""
    generated_signal = syut.generate_signal(signal_type="modes_random")
    assert generated_signal.size == syut.settings()["points"]
    assert (
        generated_signal.max()
        == max(syut.settings()["modes"]) * syut.settings()["amplitude"]
    )
    assert (
        generated_signal.min()
        == min(syut.settings()["modes"]) * syut.settings()["amplitude"]
    )


def test_generate_signal_ramp():
    """Ramp signal with default settings"""
    expected_signal = np.array([])
    for point in range(syut.settings()["points"]):
        expected_signal = np.append(expected_signal, point * syut.settings()["slope"])
    generated_signal = syut.generate_signal(signal_type="ramp")
    assert expected_signal.size == generated_signal.size
    assert np.sum(expected_signal) == np.sum(generated_signal)
    assert all(
        expected == generated
        for expected, generated in zip(expected_signal, generated_signal)
    )


def test_generate_signal_real():
    """Real signal with default settings"""
    generated_signal = syut.generate_signal(signal_type="real")
    assert generated_signal.size == syut.settings()["points"]


def test_generate_signal_empty():
    """Empty signal with default settings"""
    expected_signal = np.array([])
    generated_signal = syut.generate_signal(signal_type="")
    assert generated_signal.size == expected_signal.size
