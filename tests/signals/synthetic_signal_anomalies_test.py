# Synthetic Satellite Telemetry
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

"""Tests for synthetic signals anomalies"""

import numpy as np
import pandas as pd
import pytest

from synthetic_satellite_telemetry.signals import AnomalyGenerators as syan
from synthetic_satellite_telemetry.signals import SignalGenerators as sysi

SEED = 42


def test_outlier_random():
    """add a random outlier generator on top of a straight signal"""

    def gen():
        for _ in range(10):
            yield 1

    number_points = 10
    signal_without_outlier = list(gen())
    generated_signal = np.array(
        list(
            syan.outlier_random(
                data_generator=gen(),
                std=0,
                likelihood=1,
                points=number_points,
                seed=None,
            )
        )
    )
    assert generated_signal.size == number_points
    assert np.std(generated_signal) > 0
    assert np.std(signal_without_outlier) < np.std(generated_signal)
    assert False in np.equal(signal_without_outlier, generated_signal)
    assert len([i for i in generated_signal if i != 1]) > 0
    assert len([i for i in generated_signal if i != 1]) < generated_signal.size


def test_gap_random():
    """add a random gap generator on top of a straight signal"""

    def gen():
        for _ in range(10):
            yield 1

    number_points = 10
    gap_size = 2
    generated_signal = np.array(
        list(
            syan.gap_random(
                data_generator=gen(),
                gap_size=gap_size,
                likelihood=1,
                points=number_points,
                seed=None,
            )
        )
    )
    assert generated_signal.size == number_points
    assert True in np.isnan(generated_signal)
    assert False in np.isnan(generated_signal)
    assert len([i for i in generated_signal if i != 1]) > 0
    assert len([i for i in generated_signal if i != 1]) < generated_signal.size


def test_white_noise_random():
    """add a white noise generator on top of a pure signal"""

    def gen():
        for _ in range(10):
            yield 1

    number_points = 10
    signal_without_noise = list(gen())
    generated_signal = np.array(
        list(
            syan.white_noise_random(
                data_generator=gen(), noise=2, points=number_points, seed=None
            )
        )
    )
    assert generated_signal.size == number_points
    assert np.std(signal_without_noise) <= np.std(generated_signal)
    assert np.min(signal_without_noise) >= np.min(generated_signal)
    assert np.max(signal_without_noise) <= np.max(generated_signal)


def test_trend():
    """add a trend generator on top of a straight signal"""

    def gen():
        for _ in range(10):
            yield 1

    number_points = 10
    signal_without_trend = list(gen())
    generated_signal = np.array(
        list(syan.trend(data_generator=gen(), slope=1, points=number_points))
    )
    assert generated_signal.size == number_points
    assert np.std(signal_without_trend) <= np.std(generated_signal)
    assert np.min(signal_without_trend) >= np.min(generated_signal)
    assert np.max(signal_without_trend) <= np.max(generated_signal)
    assert signal_without_trend[0] == generated_signal[0]
    assert signal_without_trend[-1] < generated_signal[-1]


def test_shift_random():
    """add a random shift generator on top of a straight signal"""

    def gen():
        for _ in range(10):
            yield 1

    number_points = 10
    shift_size = 2
    signal_without_shift = list(gen())
    generated_signal = np.array(
        list(
            syan.shift_random(
                data_generator=gen(),
                factor=1,
                shift_size=shift_size,
                likelihood=1,
                points=number_points,
                seed=None,
            )
        )
    )
    assert generated_signal.size == number_points
    assert np.std(signal_without_shift) <= np.std(generated_signal)
    assert np.min(signal_without_shift) == np.min(generated_signal)
    assert np.max(signal_without_shift) <= np.max(generated_signal)
    assert len([i for i in generated_signal if i != 1]) != 0
    assert len([i for i in generated_signal if i != 1]) < generated_signal.size


def test_ischangeable():
    """Test two generators whether they are changeable"""

    def gen():
        for _ in range(10):
            yield 1

    gen_not_changable = gen()
    gen_changable = sysi.sine_signal(frequency=0.5, amplitude=1)
    with pytest.raises(TypeError):
        syan.config_change_random(
            data_generator=gen_not_changable,
            new_config={"frequency": 2},
            duration=10,
            likelihood=10,
        )
    assert syan.config_change_random(
        data_generator=gen_changable,
        new_config={"frequency": 2},
        duration=10,
        likelihood=10,
    )


def test_config_change_freq():
    """change the frequency of a sine signal generator"""
    sine_signal = list(sysi.sine_signal(frequency=2, amplitude=1, points=200))
    sine_signal_gen = sysi.sine_signal(frequency=2, amplitude=1, points=200)
    new_freq = list(
        syan.config_change_random(
            data_generator=sine_signal_gen,
            new_config={"frequency": 0.2},
            duration=200,
            likelihood=10,
            points=200,
            seed=None,
        )
    )
    assert False in np.equal(sine_signal, new_freq)
    assert len(sine_signal) == len(new_freq)
    assert sum(np.abs(sine_signal)) < sum(np.abs(new_freq))


def test_config_change_amp():
    """change the amplitude of a sine signal generator"""
    sine_signal = list(sysi.sine_signal(frequency=5, amplitude=1, points=100))
    sine_signal_gen = sysi.sine_signal(frequency=5, amplitude=1, points=100)
    new_amp = list(
        syan.config_change_random(
            data_generator=sine_signal_gen,
            new_config={"amplitude": 2},
            duration=100,
            likelihood=10,
            points=100,
            seed=SEED,
        )
    )
    assert False in np.equal(sine_signal, new_amp)
    assert len(sine_signal) == len(new_amp)
    assert np.max(sine_signal) < np.max(new_amp)
    assert np.min(sine_signal) > np.min(new_amp)
    assert np.std(sine_signal) < np.std(new_amp)


def test_add_outlier_random():
    """add random outliers to 1000 points"""
    points = np.ones(1000)
    outliers_frequently = [
        syan._Tools.add_outlier_random(
            point=p, std=2, likelihood=10, seed=None if i == 0 else SEED + i
        )
        for i, p in enumerate(points)
    ]
    outliers_rarely = [
        syan._Tools.add_outlier_random(
            point=p, std=2, likelihood=100, seed=None if i == 0 else SEED + i
        )
        for i, p in enumerate(points)
    ]
    assert np.std(outliers_rarely) != np.std(outliers_frequently)
    assert np.std(points) != np.std(outliers_rarely)
    assert np.std(points) != np.std(outliers_frequently)
    assert False in np.equal(points, outliers_frequently)
    assert False in np.equal(points, outliers_rarely)
    assert False in np.equal(outliers_frequently, outliers_rarely)
    assert (
        len(points)
        > len([point for point in outliers_frequently if point != 1])
        > len([point for point in outliers_rarely if point != 1])
    )


def test_add_white_noise_random():
    """add random white noise to 1000 points"""
    points = np.ones(1000)
    noise = [
        syan._Tools.add_white_noise_random(
            point=p, noise=99, seed=None if i == 0 else SEED + i
        )
        for i, p in enumerate(points)
    ]
    assert points.size == len(noise)
    assert np.std(points) != np.std(noise)
    assert np.max(points) != np.max(noise)
    assert np.min(points) != np.min(noise)


def test_add_trend():
    """add a trend to one point"""
    point = 2
    idx = 5
    trend = syan._Tools.add_trend(point=point, index=idx, slope=5)
    assert point != trend
    assert point < trend


def test_add_shift():
    """shift one point"""
    point = 2
    shift = syan._Tools.add_shift(point=point, factor=5)
    assert point != shift
    assert point < shift


def test_telemetry():
    """telemetry generator with 10 points"""

    def gen():
        for _ in range(10):
            yield 1

    start = pd.Timestamp("2022-01-01")
    resolution = 30
    number_points = 10
    expected_data = list(gen())
    expected_time = pd.date_range(
        start=start, periods=number_points, freq=str(resolution) + "s"
    )
    time_values = []
    data_values = []
    for time, data in syan._Tools.telemetry(gen(), start, resolution, number_points):
        time_values.append(time)
        data_values.append(data)
    assert len(time_values) == len(data_values) == number_points
    assert False not in np.equal(expected_data, data_values)
    assert False not in np.equal(time_values, expected_time)


def test_telemetry_no_points():
    """telemetry generator with -1 points"""

    def gen():
        for _ in range(10):
            yield 1

    start = pd.Timestamp("2022-01-01")
    resolution = 30
    time_values = []
    data_values = []
    for time, data in syan._Tools.telemetry(gen(), start, resolution, -1):
        time_values.append(time)
        data_values.append(data)
    assert len(time_values) == len(data_values) == 0
