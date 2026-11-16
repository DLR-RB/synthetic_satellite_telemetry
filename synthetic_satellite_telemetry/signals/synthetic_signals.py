# Synthetic Satellite Telemetry
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

"""Provides Signal Generators for Synthetic Satellite Telemetry and various Anomalies
Signal-Types: flat, sine, cosine, square, triangle, step, steps, steps_random,
             binary, modes, modes_random, ramp, real, combined
"""

__author__ = "Clemens Schefels"
__email__ = "clemens.schefels@dlr.de"
__copyright__ = "Copyright 2022, Deutsches Zentrum fuer Luft- und Raumfahrt e.V. (DLR)"

import inspect as _inspect
import random as _random
from collections.abc import Callable as _Callable
from collections.abc import Generator as _Generator
from datetime import datetime as _datetime
from typing import Any as _Any

import numpy as _np
import pandas as _pd
from scipy import signal as _sg


def signal_generator(
    kind: str, **kwargs
) -> _Generator[int | float, dict[str, _Any] | None, None] | None:
    """Provides Signal Generators for Synthetic Satellite Telemetry Data
    Signal-Types: flat, sine, cosine, square, triangle, step, steps,
                  steps_random, binary, modes, modes_random, ramp,
                  multiplied_signal, combiner
    Keyword arguments:
        kind      -- function type of the signal
        **kwargs  -- arguments for the signal-function (e.g., signal's frequency,
                     signal's amplitude, resolution, etc.)
    Returns:
        generator -- signal generator
    """
    if kind == "flat":
        return SignalGenerators.flat_signal(kwargs["amplitude"], kwargs["points"])

    if kind == "sine":
        return SignalGenerators.sine_signal(
            kwargs["frequency"],
            kwargs["amplitude"],
            kwargs["points"],
            kwargs["resolution"],
        )

    if kind == "cosine":
        return SignalGenerators.cosine_signal(
            kwargs["frequency"],
            kwargs["amplitude"],
            kwargs["points"],
            kwargs["resolution"],
        )

    if kind == "square":
        return SignalGenerators.square_signal(
            kwargs["frequency"],
            kwargs["amplitude"],
            kwargs["points"],
            kwargs["resolution"],
        )

    if kind == "triangle":
        return SignalGenerators.triangle_signal(
            kwargs["frequency"],
            kwargs["amplitude"],
            kwargs["points"],
            kwargs["resolution"],
        )

    if kind == "step":
        return SignalGenerators.step_signal(
            kwargs["duration"], kwargs["amplitude"], kwargs["points"]
        )

    if kind == "steps":
        return SignalGenerators.steps_signal(
            kwargs["duration"],
            kwargs["amplitude"],
            kwargs["offset"],
            kwargs["reset"],
            kwargs["points"],
        )

    if kind == "steps_random":
        return SignalGenerators.steps_signal_random(
            kwargs["duration"],
            kwargs["amplitude"],
            kwargs["offset"],
            kwargs["reset"],
            kwargs["points"],
            kwargs["seed"],
        )

    if kind == "binary":
        return SignalGenerators.binary_signal(
            kwargs["zero_count"],
            kwargs["one_count"],
            kwargs["amplitude"],
            kwargs["points"],
        )

    if kind == "modes":
        return SignalGenerators.modes_changes(
            kwargs["frequency"],
            kwargs["amplitude"],
            kwargs["modes"],
            kwargs["points"],
            kwargs["resolution"],
        )

    if kind == "modes_random":
        return SignalGenerators.modes_changes_random(
            kwargs["frequency"],
            kwargs["amplitude"],
            kwargs["modes"],
            kwargs["points"],
            kwargs["resolution"],
            kwargs["seed"],
        )

    if kind == "ramp":
        return SignalGenerators.ramp_signal(
            kwargs["slope"], kwargs["offset"], kwargs["reset"], kwargs["points"]
        )

    if kind == "multiplied_signal":
        return SignalGenerators.multiplied_signal(
            kwargs["signal"],
            kwargs["signal_frequency"],
            kwargs["frequency"],
            kwargs["amplitude"],
            kwargs["points"],
            kwargs["resolution"],
        )

    if kind == "combiner":
        return SignalGenerators.combiner(
            kwargs["data_generators"], kwargs["combiner"], kwargs["points"]
        )

    return None


# SIGNAL GENERATORS
class SignalGenerators:
    """Provides Signal Generators for Synthetic Satellite Telemetry
    Signal-Types: flat, sine, cosine, square, triangle, step, steps,
                 steps_random, binary, modes, modes_random, ramp, real, combined
    """

    @staticmethod
    def _checkargs(func: _Callable):
        """Check arguments of function_to_signal generator"""

        def wrapper(*args, **kwargs):
            if args:
                if _inspect.isfunction(args[0]):
                    if "point" not in _inspect.signature(args[0]).parameters:
                        raise TypeError(
                            "Signal function keyword-arguments do not contain mandatory 'point' keyword."
                        )
                else:
                    raise TypeError("First Argument need to be a signal function.")

            elif kwargs:
                if "signal_function" in kwargs and _inspect.isfunction(
                    kwargs["signal_function"]
                ):
                    if (
                        "point"
                        not in _inspect.signature(kwargs["signal_function"]).parameters
                    ):
                        raise TypeError(
                            "Signal function keyword-arguments do not contain mandatory 'point' keyword."
                        )
                else:
                    raise TypeError("First Argument need to be a signal function.")

            return func(*args, **kwargs)

        return wrapper

    @_checkargs
    @staticmethod
    def function_to_signal(
        signal_function: _Callable,
        **kwargs: float | list[int | float] | _random.Random | _Any | None,
    ) -> _Generator[float, dict[str, _Any] | None, None]:
        """Generator of a continuous signal, defined by a function.

        Keyword arguments:
            signal_function -- function, that generates the signal, function's first kwarg must be 'point':
                               signal_function(point: int=i, **func_config) -> float:
                               (beware: first point passed to the function is zero!)
            **kwargs        -- arguments for the signal_function (e.g., signal's frequency,
                               signal's amplitude, resolution
            points          -- number of data points (default: None)
        Returns:
            signal          -- signal data point
        """
        i: int = 0
        points: int | None = None
        config: dict | None = {}
        func_config: dict = {}
        for key, value in kwargs.items():
            if key == "points":
                points = value if isinstance(value, int) else None
            elif key != "signal_function":
                func_config[key] = value
        while i < points if points is not None else -1:
            if config:
                for key, value in config.items():
                    if key == "points":
                        points = value if isinstance(value, int) else None
                    else:
                        func_config[key] = value
            config = yield signal_function(point=i, **func_config)
            i += 1

    @staticmethod
    def flat_signal(
        amplitude: float, points: int | None = None
    ) -> _Generator[int | float, dict[str, _Any] | None, None]:
        """Generator for a flat signal

        Keyword arguments:
            amplitude -- signal's amplitude
            points    -- number of data points (default: None)
        Returns:
            signal    -- signal data point
        """
        return SignalGenerators.function_to_signal(
            signal_function=lambda point, amplitude: amplitude,
            amplitude=amplitude,
            points=points,
        )

    @staticmethod
    def sine_signal(
        frequency: float,
        amplitude: float,
        points: int | None = None,
        resolution: float | None = None,
    ) -> _Generator[float, dict[str, _Any] | None, None]:
        """Generator of a continuous sine signal

        Keyword arguments:
            frequency  -- signal's frequency
            amplitude  -- signal's amplitude
            points     -- number of data points (default: None)
            resolution -- data point per seconds (e.g., resolution=30 means: 1 data point every 30 seconds) (default: 1)
        Returns:
            signal     -- signal data point
        """
        if resolution is None:
            if points is not None:
                resolution = (2 * _np.pi * frequency) / float(points - 1)
            else:
                resolution = 1
        return SignalGenerators.function_to_signal(
            signal_function=lambda point, frequency, amplitude, resolution: amplitude
            * _np.sin(frequency * point * resolution),
            frequency=frequency,
            amplitude=amplitude,
            points=points,
            resolution=resolution,
        )

    @staticmethod
    def cosine_signal(
        frequency: float,
        amplitude: float,
        points: int | None = None,
        resolution: float | None = None,
    ) -> _Generator[float, dict[str, _Any] | None, None]:
        """Generator of a continuous Cosine signal

        Keyword arguments:
            frequency  -- signal's frequency
            amplitude  -- signal's amplitude
            points     -- number of data points (default: None)
            resolution -- data point per seconds (e.g., resolution=30 means: 1 data point every 30 seconds) (default: 1)
        Returns:
            signal     -- signal data point
        """
        if resolution is None:
            if points is not None:
                resolution = (2 * _np.pi * frequency) / float(points - 1)
            else:
                resolution = 1
        return SignalGenerators.function_to_signal(
            signal_function=lambda point, frequency, amplitude, resolution: amplitude
            * _np.cos(frequency * point * resolution),
            frequency=frequency,
            amplitude=amplitude,
            points=points,
            resolution=resolution,
        )

    @staticmethod
    def square_signal(
        frequency: float,
        amplitude: float,
        points: int | None = None,
        resolution: float | None = None,
    ) -> _Generator[float, dict[str, _Any] | None, None]:
        """Generator of a continuous Square signal

        Keyword arguments:
            frequency  -- signal's frequency
            amplitude  -- signal's amplitude
            points     -- number of data points (default: None)
            resolution -- data point per seconds (e.g., resolution=30 means: 1 data point every 30 seconds) (default: 1)
        Returns:
            signal     -- signal data point
        """
        if resolution is None:
            if points is not None:
                resolution = (2 * _np.pi * frequency) / float(points - 1)
            else:
                resolution = 1
        return SignalGenerators.function_to_signal(
            signal_function=lambda point, frequency, amplitude, resolution: amplitude
            * _sg.square(frequency * point * resolution),
            frequency=frequency,
            amplitude=amplitude,
            points=points,
            resolution=resolution,
        )

    @staticmethod
    def triangle_signal(
        frequency: float,
        amplitude: float,
        points: int | None = None,
        resolution: float | None = None,
    ) -> _Generator[float, dict[str, _Any] | None, None]:
        """Generator of a continuous Triangle signal

        Keyword arguments:
            frequency  -- signal's frequency
            amplitude  -- signal's amplitude
            points     -- number of data points (default: None)
            resolution -- data point per seconds (e.g., resolution=30 means: 1 data point every 30 seconds) (default: 1)
        Returns:
            signal     -- signal data point
        """
        if resolution is None:
            if points is not None:
                resolution = (2 * _np.pi * frequency) / float(points - 1)
            else:
                resolution = 1
        return SignalGenerators.function_to_signal(
            signal_function=lambda point, frequency, amplitude, resolution: amplitude
            * _sg.sawtooth(frequency * point * resolution, width=0.5),
            frequency=frequency,
            amplitude=amplitude,
            points=points,
            resolution=resolution,
        )

    @staticmethod
    def step_signal(
        duration: int, amplitude: float, points: int | None = None
    ) -> _Generator[int | float, dict[str, _Any] | None, None]:
        """Generator of a discrete Step signal

        Keyword arguments:
            duration   -- data points to the step
            amplitude  -- signal's amplitude
            points     -- number of data points (default: None)
        Returns:
            signal     -- signal data point
        """
        return SignalGenerators.function_to_signal(
            signal_function=lambda point, duration, amplitude: (
                0 if point < duration else amplitude
            ),
            duration=duration,
            amplitude=amplitude,
            points=points,
        )

    @staticmethod
    def steps_signal(
        duration: int,
        amplitude: float,
        offset: float | None = None,
        reset: float | None = None,
        points: int | None = None,
    ) -> _Generator[int | float, dict[str, _Any] | None, None]:
        """Generator of a discrete signal with several steps

        Keyword arguments:
            duration   -- data points to the next step
            amplitude  -- signal's amplitude
            offset     -- start y-value of the signal
            reset      -- y-limit after the signal is set back to the offset-value (reset > offset)
            points     -- number of data points (default: None)
        Returns:
            signal     -- signal data point
        """
        if offset is None:
            offset = 0
        return SignalGenerators.function_to_signal(
            signal_function=lambda point, duration, amplitude, offset, reset: (
                offset + (amplitude * (point // duration))
                if reset is None
                else offset + (amplitude * (point // duration)) % (reset - offset)
            ),
            duration=duration,
            amplitude=amplitude,
            offset=offset,
            reset=reset,
            points=points,
        )

    @staticmethod
    def binary_signal(
        zero_count: int,
        one_count: int,
        amplitude: float | None = None,
        points: int | None = None,
    ) -> _Generator[int | float, dict[str, _Any] | None, None]:
        """Generator for a binary signal

        Keyword arguments:
            zero_count -- number of zeros (till first one)
            one_count  -- number of ones (after the lest zero)
            amplitude  -- signal's amplitude (default: 1)
            points     -- number of data points (default: None)
        Returns:
            signal     -- signal data point
        """
        if amplitude is None:
            amplitude = 1
        return SignalGenerators.function_to_signal(
            signal_function=lambda point, zero_count, one_count, amplitude: (
                _np.concatenate(
                    (
                        _np.zeros([zero_count]).tolist(),
                        (_np.zeros([one_count]) + amplitude),
                    )
                )
            )[point % (zero_count + one_count)],
            zero_count=zero_count,
            one_count=one_count,
            amplitude=amplitude,
            points=points,
        )

    @staticmethod
    def steps_signal_random(
        duration: int,
        amplitude: float,
        offset: float | None = None,
        reset: float | None = None,
        points: int | None = None,
        seed: int | None = None,
    ) -> _Generator[int | float, dict[str, _Any] | None, None]:
        """Generator of a discrete signal with several steps of various sizes

        Keyword arguments:
            duration   -- data points to the next step
            amplitude  -- signal's amplitude
            offset     -- start y-value of the signal
            reset      -- number of points after the signal is set back to the start value
            points     -- number of data points (default: None)
            seed       -- seed number for the random number generator (Default: today's timestamp)
        Returns:
            signal     -- signal data point
        """
        if offset is None:
            offset = 0
        if seed is None:
            seed = int(_datetime.now().timestamp())

        return SignalGenerators.function_to_signal(
            # signal_function=lambda point, duration, amplitude: _random.Random(seed + point // duration).randint(
            #    point // duration, point // duration + 1
            # )
            signal_function=lambda point, duration, amplitude, offset, reset: (
                offset
                + (
                    amplitude
                    * (
                        _random.Random(seed + point // duration).randint(
                            point // duration, (point // (duration)) + 1
                        )
                    )
                )
                if reset is None
                else offset
                + (
                    amplitude
                    * (
                        _random.Random(seed + point // duration).randint(
                            (point % reset) // duration,
                            ((point % reset) // (duration)) + 1,
                        )
                    )
                )
            ),
            duration=duration,
            amplitude=amplitude,
            offset=offset,
            reset=reset,
            points=points,
        )

    @staticmethod
    def modes_changes(
        frequency: float,
        amplitude: float,
        modes: list[int | float],
        points: int | None = None,
        resolution: float | None = None,
    ) -> _Generator[int | float, dict[str, _Any] | None, None]:
        """Generator of a signal with mode changes (it's a sine wave with mode change at each zero crossing)

        Keyword arguments:
            frequency  -- signal's frequency (default: None)
            amplitude  -- signal's amplitude
            modes      -- sequence of the mode values (e.g., [2, 0, 8])
            points     -- number of data points (default: None)
            resolution -- data point per seconds (e.g., resolution=30 means: 1 data point every 30 seconds) (default: 1)
        Returns:
            signal     -- signal data point
        """
        return SignalGenerators.modes_changes_random(
            frequency, amplitude, modes, points, resolution, None
        )

    @staticmethod
    def modes_changes_random(
        frequency: float,
        amplitude: float,
        modes: list[int | float],
        points: int | None = None,
        resolution: float | None = None,
        seed: int | None = None,
    ) -> _Generator[int | float, dict[str, _Any] | None, None]:
        """Generator of a signal with random mode changes
           (it's a sine wave with a mode change at each zero crossing)

        Keyword arguments:
            frequency  -- signal's frequency (default: None)
            amplitude  -- signal's amplitude
            modes      -- sequence of the mode values (e.g., [2, 0, 8])
            points     -- number of data points (default: None)
            resolution -- data point per seconds (e.g., resolution=30 means: 1 data point every 30 seconds) (default: 1)
            seed       -- seed number for the random number generator (Default: today's timestamp)
        Returns:
            signal     -- signal data point
        """
        if resolution is None:
            if points is not None:
                resolution = (2 * _np.pi * frequency) / float(points - 1)
            else:
                resolution = 1
        if seed is not None:
            rand = _random.Random(seed)
        else:
            rand = None

        def change(
            point: int,
            frequency: float,
            amplitude: float,
            modes: list[int | float],
            resolution: float,
            rand: _random.Random | None,
        ):
            ranges_values = _np.linspace(-1, 1, len(modes))
            pre_sine_point = _sg.sawtooth(frequency * ((point - 1) / resolution))
            sine_point = _sg.sawtooth(frequency * (point / resolution))
            if rand is not None and pre_sine_point > 0 > sine_point:
                rand.shuffle(modes)
            return modes[_np.where(ranges_values >= sine_point)[0][0]] * amplitude

        return SignalGenerators.function_to_signal(
            signal_function=change,
            frequency=frequency,
            amplitude=amplitude,
            modes=modes,
            resolution=resolution,
            points=points,
            rand=rand,
        )

    @staticmethod
    def ramp_signal(
        slope: float,
        offset: float = 0.0,
        reset: int | None = None,
        points: int | None = None,
    ) -> _Generator[int | float, dict[str, _Any] | None, None]:
        """Generator of a discrete Ramp signal

        Keyword arguments:
            slope  -- slope of the signal
            offset -- start y-value of the signal
            reset  -- number of points after the signal is set back to the start value
            points -- number of data points (default=None)

        Returns:
            signal -- signal data point
        """
        return SignalGenerators.function_to_signal(
            signal_function=lambda point, slope, offset, reset: (
                offset + (point * slope)
                if reset is None
                else offset + ((point % reset) * slope)
            ),
            slope=slope,
            offset=offset,
            reset=reset,
            points=points,
        )

    @staticmethod
    def multiplied_signal(
        signal: _np.ndarray,
        signal_frequency: float,
        frequency: float | None = None,
        amplitude: float | None = None,
        points: int | None = None,
        resolution: float | None = None,
    ) -> _Generator[int | float, dict[str, _Any] | None, None]:
        """Generator of a signal from a signal snippet (e.g., of real data)

        Keyword arguments:
            signal           -- snippet of (real) signal data
            signal_frequency -- input signal's frequency
            frequency        -- new signal's frequency (default: value of frequency)
            amplitude        -- signal's amplitude
            points           -- number of data points (default=None)
            resolution       -- data point per seconds
                                (e.g., resolution=30 means: 1 data point every 30 seconds) (default: 1)
        Returns:
            signal           -- signal data point
        """
        i: int = 0
        j: int = 0
        config: dict[str, str | int | float | None] | None = {}
        if amplitude is None:
            amplitude = 1
        if resolution is None:
            resolution = 1
        if frequency is None:
            frequency = signal_frequency
        index = _pd.date_range(
            start=_datetime.now(),
            periods=signal.size,
            freq=str(signal_frequency) + "s",
        )
        telemetry = _pd.Series(data=signal, index=index)
        telemetry = telemetry.asfreq(
            freq=str(round(frequency / resolution, 9)) + "s", method="bfill"
        )
        signal = telemetry.to_numpy()
        while i < points if points is not None else -1:
            if config:
                for key, value in config.items():
                    if key == "frequency" and value:
                        frequency = signal_frequency
                        telemetry = telemetry.asfreq(
                            freq=str(round(frequency / resolution, 9)) + "s",
                            method="bfill",
                        )
                        signal = telemetry.to_numpy()
                    if key == "amplitude" and value:
                        amplitude = value if isinstance(value, (int, float)) else None
                        signal = telemetry.to_numpy()
                        signal = (
                            signal - _np.nanmean(signal)
                        ) * amplitude + _np.nanmean(signal)
                    if key == "points" and value:
                        i -= value if isinstance(value, int) else 0
                    if key == "resolution" and value:
                        resolution = (
                            value
                            if value is not None and isinstance(value, (int, float))
                            else resolution
                        )
                        telemetry = telemetry.asfreq(
                            freq=str(round(frequency / resolution, 9)) + "s",
                            method="bfill",
                        )
                        signal = telemetry.to_numpy()
            if j >= signal.size:
                j = 0
            config = yield signal[j]
            j += 1
            i += 1

    @staticmethod
    def combiner(
        data_generators: list[_Generator],
        combiner: _Callable,
        points: int | None = None,
    ) -> _Generator[int | float, dict[str, _Any] | None, None] | None:
        """Combines, defined by a lambda, different generators to a new one

        Keyword arguments:
            data_generators -- list of generators for the data points
            combiner        -- lambda for combining the generators (needs as
                               many inputs as generators are in the data_generators list)
            points          -- number of data points (default=None)
        Returns:
            point           -- one data point of a signal
        """
        i = 0
        while i < points if points is not None else -1:
            if not points or i < points:
                data = [next(g) for g in data_generators]
                yield combiner(*data)
            i += 1
