# Synthetic Satellite Telemetry
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

"""Tests for synthetic signals"""

import numpy as np
import pytest
from synthetic_satellite_telemetry.signals import SignalGenerators as sysi

SEED = 42


def test_checkargs():
    """Test arguments for function_to_signal generator"""
    with pytest.raises(TypeError):
        sysi.function_to_signal(1)
    with pytest.raises(TypeError):
        sysi.function_to_signal(signal_function=lambda: 1)
    with pytest.raises(TypeError):
        sysi.function_to_signal(signal_function=lambda x: 1)
    assert sysi.function_to_signal(lambda point: 1)
    assert sysi.function_to_signal(signal_function=lambda point: 1)


def test_function_to_signal():
    """build a signal generator that returns a constant value"""
    number_points = 10
    expected_signal = np.ones(number_points)
    generated_signal_points = np.array(
        list(sysi.function_to_signal(lambda point: 1, points=number_points))
    )
    assert False not in np.equal(expected_signal, generated_signal_points)


def test_flat_signal():
    """Short flat signal"""
    number_points = 100
    expected_signal = np.ones(number_points)
    generated_signal_points = np.array(
        list(sysi.flat_signal(amplitude=1, points=number_points))
    )
    assert generated_signal_points.size == number_points
    assert np.min(generated_signal_points) == 1
    assert np.max(generated_signal_points) == 1
    assert np.std(generated_signal_points) == 0
    assert False not in np.equal(generated_signal_points, expected_signal)


def test_flat_signal_generator():
    """Flat signal generator"""
    number_points = 100
    expected_signal = np.ones(number_points)
    flat_gen = sysi.flat_signal(amplitude=1)
    generated_signal_gen = np.array([next(flat_gen) for _ in range(number_points)])
    assert generated_signal_gen.size == number_points
    assert np.min(generated_signal_gen) == 1
    assert np.max(generated_signal_gen) == 1
    assert np.std(generated_signal_gen) == 0
    assert False not in np.equal(generated_signal_gen, expected_signal)


def test_sine_signal():
    """Short sine signal"""
    number_points = 100
    generated_signal = np.array(
        list(sysi.sine_signal(frequency=1, amplitude=1, points=number_points))
    )
    assert generated_signal.size == number_points
    assert np.min(generated_signal) >= -1
    assert np.max(generated_signal) <= 1


def test_sine_signal_generator():
    """sine signal generator"""
    number_points = 100
    gen = sysi.sine_signal(frequency=1, amplitude=1)
    generated_signal = np.array([next(gen) for i in range(number_points)])
    assert generated_signal.size == number_points
    assert np.min(generated_signal) >= -1
    assert np.max(generated_signal) <= 1


def test_cosine_signal():
    """Short cosine signal"""
    number_points = 100
    generated_signal = np.array(
        list(sysi.cosine_signal(frequency=1, amplitude=1, points=number_points))
    )
    assert generated_signal.size == number_points
    assert np.min(generated_signal) >= -1
    assert np.max(generated_signal) <= 1


def test_cosine_signal_generator():
    """Cosine signal generator"""
    number_points = 100
    gen = sysi.cosine_signal(frequency=1, amplitude=1)
    generated_signal = np.array([next(gen) for i in range(number_points)])
    assert generated_signal.size == number_points
    assert np.min(generated_signal) >= -1
    assert np.max(generated_signal) <= 1


def test_square_signal():
    """Short square signal"""
    number_points = 100
    generated_signal = np.array(
        list(sysi.square_signal(frequency=1, amplitude=1, points=number_points))
    )
    assert generated_signal.size == number_points
    assert np.min(generated_signal) >= -1
    assert np.max(generated_signal) <= 1


def test_square_signal_generator():
    """Square signal generator"""
    number_points = 100
    gen = sysi.square_signal(frequency=1, amplitude=1)
    generated_signal = np.array([next(gen) for i in range(number_points)])
    assert generated_signal.size == number_points
    assert np.min(generated_signal) >= -1
    assert np.max(generated_signal) <= 1


def test_triangle_signal():
    """Short triangle signal"""
    number_points = 100
    generated_signal = np.array(
        list(sysi.triangle_signal(frequency=1, amplitude=1, points=number_points))
    )
    assert generated_signal.size == number_points
    assert np.min(generated_signal) >= -1
    assert np.max(generated_signal) <= 1


def test_triangle_signal_generator():
    """Generator triangle signal"""
    number_points = 100
    gen = sysi.triangle_signal(frequency=1, amplitude=1)
    generated_signal = np.array([next(gen) for i in range(number_points)])
    assert generated_signal.size == number_points
    assert np.min(generated_signal) >= -1
    assert np.max(generated_signal) <= 1


def test_step_signal():
    """Short step signal"""
    number_points = 10
    generated_signal = np.array(
        list(sysi.step_signal(duration=5, amplitude=1, points=number_points))
    )
    assert generated_signal.size == number_points
    assert np.min(generated_signal) == 0
    assert np.max(generated_signal) == 1
    assert generated_signal[4] == 0
    assert generated_signal[5] == 1


def test_step_signal_generator():
    """Step signal generator"""
    number_points = 10
    gen = sysi.step_signal(duration=5, amplitude=1)
    generated_signal = np.array([next(gen) for i in range(number_points)])
    assert generated_signal.size == number_points
    assert np.min(generated_signal) == 0
    assert np.max(generated_signal) == 1
    assert generated_signal[4] == 0
    assert generated_signal[5] == 1


def test_steps_signal():
    """Short steps signal"""
    duration = 10
    amplitude = 5
    offset = 1
    reset = 12
    number_points = 100
    generated_signal = np.array(
        list(
            sysi.steps_signal(
                duration=duration,
                amplitude=amplitude,
                offset=offset,
                reset=reset,
                points=number_points,
            )
        )
    )
    assert generated_signal.size == number_points
    assert generated_signal[0] == offset
    assert generated_signal.max() % amplitude == offset
    assert generated_signal.max() <= reset
    assert generated_signal.min() == offset


def test_steps_signal_generator():
    """Steps signal generator"""
    duration = 10
    amplitude = 5
    offset = 1
    reset = 12
    number_points = 100
    gen = sysi.steps_signal(
        duration=duration, amplitude=amplitude, offset=offset, reset=reset
    )
    generated_signal = np.array([next(gen) for i in range(number_points)])
    assert generated_signal.size == number_points
    assert generated_signal[0] == offset
    assert generated_signal.max() % amplitude == offset
    assert generated_signal.max() <= reset
    assert generated_signal.min() == offset


def test_binary_signal():
    """Binary signal"""
    zeros = 5
    ones = 2
    amplitude = 1
    number_points = 100
    generated_signal = np.array(
        list(
            sysi.binary_signal(
                zero_count=zeros,
                one_count=ones,
                amplitude=amplitude,
                points=number_points,
            )
        )
    )
    assert generated_signal.size == number_points
    assert generated_signal.max() == amplitude
    assert generated_signal.min() == 0
    assert generated_signal[zeros - 1] == 0
    assert generated_signal[zeros] == 1
    assert generated_signal[zeros + 1] == 1
    assert generated_signal[zeros + 2] == 0


def test_binary_signal_generator():
    """Binary signal generator"""
    zeros = 5
    ones = 2
    amplitude = 1
    number_points = 100
    gen = sysi.binary_signal(zero_count=zeros, one_count=ones, amplitude=amplitude)
    generated_signal = np.array([next(gen) for i in range(number_points)])
    assert generated_signal.size == number_points
    assert generated_signal.max() == amplitude
    assert generated_signal.min() == 0
    assert generated_signal[zeros - 1] == 0
    assert generated_signal[zeros] == 1
    assert generated_signal[zeros + 1] == 1
    assert generated_signal[zeros + 2] == 0


def test_steps_signal_random():
    """Steps random signal"""
    duration = 10
    amplitude = 5
    offset = 1
    reset = 12
    number_points = 100
    generated_signal = np.array(
        list(
            sysi.steps_signal_random(
                duration=duration,
                amplitude=amplitude,
                offset=offset,
                reset=reset,
                points=number_points,
            )
        )
    )
    assert generated_signal.size == number_points
    assert generated_signal.max() % amplitude == offset
    assert generated_signal.max() <= reset
    assert generated_signal.min() == offset


def test_steps_signal_random_generator():
    """Steps random signal"""
    duration = 10
    amplitude = 5
    offset = 1
    reset = 12
    number_points = 100
    gen = sysi.steps_signal_random(
        duration=duration,
        amplitude=amplitude,
        offset=offset,
        reset=reset,
        points=number_points,
    )
    generated_signal = np.array([next(gen) for i in range(number_points)])
    assert generated_signal.size == number_points
    assert generated_signal.max() % amplitude == offset
    assert generated_signal.max() <= reset
    assert generated_signal.min() == offset


def test_modes_changes():
    """Short modes changes signal"""
    number_points = 100
    modes = [0, 1]
    generated_signal = np.array(
        list(
            sysi.modes_changes(
                frequency=1, amplitude=1, modes=modes, points=number_points
            )
        )
    )
    assert generated_signal.size == number_points
    assert np.min(generated_signal) == min(modes)
    assert np.max(generated_signal) == max(modes)


def test_modes_changes_generator():
    """Modes changes signal generator"""
    number_points = 100
    modes = [0, 1]
    gen = sysi.modes_changes(
        frequency=1, amplitude=1, modes=modes, points=number_points
    )
    generated_signal = np.array([next(gen) for i in range(number_points)])
    assert generated_signal.size == number_points
    assert np.min(generated_signal) == min(modes)
    assert np.max(generated_signal) == max(modes)


def test_modes_changes_random():
    """Short modes changes random signal"""
    number_points = 10
    modes = [0, 1]
    generated_signal = np.array(
        list(
            sysi.modes_changes_random(
                frequency=1, amplitude=1, modes=modes, points=number_points, seed=SEED
            )
        )
    )
    assert generated_signal.size == number_points
    assert np.min(generated_signal) == min(modes)
    assert np.max(generated_signal) == max(modes)


def test_modes_changes_random_generator():
    """Modes changes random signal generator"""
    number_points = 10
    modes = [0, 1]
    gen = sysi.modes_changes_random(frequency=1, amplitude=1, modes=modes, seed=SEED)
    generated_signal = np.array([next(gen) for i in range(number_points)])
    assert generated_signal.size == number_points
    assert np.min(generated_signal) == min(modes)
    assert np.max(generated_signal) == max(modes)


def test_ramp_signal():
    """Short ramp signal"""
    number_points = 10
    generated_signal = np.array(list(sysi.ramp_signal(slope=1, points=number_points)))
    assert generated_signal.size == number_points
    assert np.min(generated_signal) >= 0
    assert generated_signal[0] <= generated_signal[1]
    assert generated_signal[0] <= generated_signal[number_points // 2]
    assert generated_signal[0] <= generated_signal[-1]


def test_ramp_signal_generator():
    """Short ramp signal generator"""
    number_points = 10
    gen = sysi.ramp_signal(slope=1, points=number_points)
    generated_signal = np.array([next(gen) for i in range(number_points)])
    assert generated_signal.size == number_points
    assert np.min(generated_signal) >= 0
    assert generated_signal[0] <= generated_signal[1]
    assert generated_signal[0] <= generated_signal[number_points // 2]
    assert generated_signal[0] <= generated_signal[-1]


def test_multiplied_signal():
    """multiplying a simple signal"""
    input_signal = np.arange(0, 10)
    number_points = 20
    generated_signal = np.array(
        list(
            sysi.multiplied_signal(
                signal=input_signal, signal_frequency=1, points=number_points
            )
        )
    )
    assert generated_signal.size == number_points
    assert np.min(generated_signal) == np.min(input_signal)
    assert np.max(generated_signal) == np.max(input_signal)
    assert generated_signal[0] == input_signal[0]
    assert generated_signal[input_signal.size - 1] == input_signal[-1]


def test_combiner():
    """combine two simple signals by adding their points"""

    def gen():
        for _ in range(10):
            yield 1

    number_points = 10
    generators = [gen(), gen()]
    generated_signal = np.array(
        list(
            sysi.combiner(
                data_generators=generators,
                combiner=lambda a, b: a + b,
                points=number_points,
            )
        )
    )
    assert generated_signal.size == number_points
    assert np.min(generated_signal) == 1 + 1
    assert np.max(generated_signal) == 1 + 1
