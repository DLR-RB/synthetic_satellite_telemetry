# Synthetic Satellite Telemetry
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

"""Provides Signal Anomaly Generators for Synthetic Satellite Telemetry
Anomaly-Types: outliers, gaps, white-noise, trends, signal-shifts,
              resolution changes, frequency changes, signal amplifications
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


# SIGNAL ANOMALY GENERATORS
class AnomalyGenerators:
    """Provides Signal Anomaly Generators for Synthetic Satellite Telemetry
    Anomaly-Types: outliers, gaps, white-noise, trends, signal-shifts,
                  resolution changes, frequency changes, signal amplifications
    """

    @staticmethod
    def outlier_random(
        data_generator: _Generator[int | float, dict[str, _Any] | None, None],
        std: float,
        likelihood: int,
        points: int | None = None,
        seed: int | None = None,
    ) -> _Generator[float, None, None]:
        """Generator adds outlier randomly

        Keyword arguments:
            data_generator -- Generator for the data points
            point          -- one data point of a signal
            std            -- standard deviation of the signal
            likelihood     -- how likely a outlier should happen (e.g., 90 -> 1 point in 90 will be an outlier)
            points         -- number of data points (default=None)
            seed           -- seed number for the random number generator (Default: today's timestamp)
        Returns:
            point          -- one data point of a signal
        """
        i: int = 0
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        for i, point in enumerate(data_generator):
            if not points or i < points:
                yield AnomalyGenerators._Tools.add_outlier_random(
                    point=point,
                    std=std,
                    likelihood=likelihood,
                    seed=rand.getrandbits(31),
                )
            else:
                return

    @staticmethod
    def gap_random(
        data_generator: _Generator[float, dict[str, _Any] | None, None],
        gap_size: int,
        likelihood: int,
        points: int | None = None,
        seed: int | None = None,
    ) -> _Generator[float, None, None]:
        """Drop point for gaps randomly

        Keyword arguments:
            data_generator -- Generator for the data points
            gap_size       -- size of the gap (how many point to drop)
            likelihood     -- how likely a gap should happen (e.g., 90 -> 1 point in 90 will gap (start))
            points         -- number of data points (default=None)
            seed           -- seed number for the random number generator (Default: today's timestamp)
        Returns:
            point          -- one data point of a signal
        """
        i: int = 0
        curr_gap_size: int = 0
        start_gap: bool = False
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        for i, point in enumerate(data_generator):
            if not points or i < points:
                if start_gap and curr_gap_size < gap_size:
                    curr_gap_size += 1  # _np.random.randint(MIN_gap_SIZE, MAX_gap_SIZE)
                    yield _np.nan
                else:
                    start_gap = rand.randint(0, likelihood + 1) == likelihood
                    curr_gap_size = 0
                    yield point
            else:
                return

    @staticmethod
    def white_noise_random(
        data_generator: _Generator[float, dict[str, _Any] | None, None],
        noise: float,
        points: int | None = None,
        seed: int | None = None,
    ) -> _Generator[float, None, None]:
        """Turns point into white noise randomly

        Keyword arguments:
            data_generator -- Generator for the data points
            noise          -- strength of the white noise
            points         -- number of data points (default=None)
            seed           -- seed number for the random number generator (Default: today's timestamp)
        Returns:
            point -- one data point of a signal
        """
        i: int = 0
        if seed is None:
            seed = int(_datetime.now().timestamp())
        # rand = _random.Random(seed)
        _np.random.seed(seed)
        for i, point in enumerate(data_generator):
            if not points or i < points:
                yield AnomalyGenerators._Tools.add_white_noise_random(
                    # point=point, noise=noise, seed=_np.random.bit_generator.randbits(31)
                    point=point,
                    noise=noise,
                    seed=_np.random.default_rng()
                    .integers(low=100000000, high=999999999)
                    .item(),
                )
            else:
                return

    @staticmethod
    def trend(
        data_generator: _Generator[float, dict[str, _Any] | None, None],
        slope: float,
        points: int | None = None,
    ) -> _Generator[float, None, None]:
        """Increase point for a signal trend

        Keyword arguments:
            data_generator -- Generator for the data points
            slope          -- slope of the trend
            points         -- number of data points (default=None)
        Returns:
            point          -- one data point of a signal
        """
        i: int = 0
        for i, point in enumerate(data_generator):
            if not points or i < points:
                yield AnomalyGenerators._Tools.add_trend(
                    point=point, index=i, slope=slope
                )
            else:
                return

    @staticmethod
    def shift_random(
        data_generator: _Generator[float, dict[str, _Any] | None, None],
        factor: float,
        shift_size: int,
        likelihood: int,
        points: int | None = None,
        seed: int | None = None,
    ) -> _Generator[float, None, None]:
        """Shift a point for a signal shift

        Keyword arguments:
            data_generator -- Generator for the data points
            factor         -- strength of the shift
            shift_size     -- size of the shift (how many point to shift)
            likelihood     -- how likely a shift should happen (e.g., 90 -> 1 point in 90 will shift (start))
            points         -- number of data points (default=None)
            seed           -- seed number for the random number generator (Default: today's timestamp)
        Returns:
            point          -- one data point of a signal
        """
        i: int = 0
        curr_shift_size: int = 0
        start_shift: bool = False
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        for i, point in enumerate(data_generator):
            if not points or i < points:
                if start_shift and curr_shift_size < shift_size:
                    curr_shift_size += (
                        1  # _np.random.randint(MIN_SHIFT_SIZE, MAX_SHIFT_SIZE)
                    )
                    yield AnomalyGenerators._Tools.add_shift(point=point, factor=factor)
                else:
                    start_shift = rand.randint(0, likelihood + 1) == likelihood
                    curr_shift_size = 0
                    yield point
            else:
                return

    @staticmethod
    def ischangeable(func: _Callable):
        """Check for changeable generators"""

        def wrapper(*args, **kwargs):
            data_generator: _Generator | None = None
            new_config: dict | None = None
            if len(args) == 1:
                data_generator = args[0]
                new_config = kwargs["new_config"]
            elif len(args) >= 2:
                data_generator = args[0]
                new_config = args[1]
            else:
                data_generator = kwargs["data_generator"]
                new_config = kwargs["new_config"]
            if _inspect.isgenerator(data_generator):
                params = _inspect.getgeneratorlocals(data_generator)
                for key in new_config:
                    if ("kwargs" in params and key not in params["kwargs"]) or (
                        "kwargs" not in params and key not in params
                    ):
                        raise TypeError(
                            "Argument is not a changeable generator or has no configuration for "
                            + key
                        )
            else:
                raise TypeError("Argument is not a generator")
            return func(*args, **kwargs)

        return wrapper

    @staticmethod
    @ischangeable
    def config_change_random(
        data_generator: _Generator[float, dict[str, _Any] | None, None],
        new_config: dict,
        duration: int,
        likelihood: int,
        points: int | None = None,
        seed: int | None = None,
    ) -> _Generator[float, None, None]:
        """Add random config changes to signal generators

        Keyword arguments:
            data_generator -- Generator for the data points
            new_config     -- dictionary with the new configuration of the
                              signal generator (e.g. {'frequency': 4}
            duration       -- duration of the change (in points)
            likelihood     -- how likely a change should happen (e.g., 90 -> 1 point in 90 will start a change)
            points         -- number of data points (default=None)
            seed           -- seed number for the random number generator (Default: today's timestamp)
        Returns:
            point          -- one data point of a signal
        """
        i: int = 0
        curr_duration: int = 0
        start: bool = False
        params = _inspect.getgeneratorlocals(data_generator)
        if "kwargs" in params:
            old_config = params["kwargs"]
            new_config = dict(old_config, **new_config)
        else:
            old_config = params
            new_config = dict(old_config, **new_config)
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        if points:
            new_config["points"] = points
            old_config["points"] = points
        while True:
            if i == 0:
                yield next(data_generator)
            if not points or i < points - 1:
                if start and curr_duration <= duration:
                    curr_duration += 1
                    yield data_generator.send(new_config)
                else:
                    start = rand.randint(0, likelihood + 1) == likelihood
                    curr_duration = 0
                    yield data_generator.send(old_config)
            else:
                return
            i += 1

    class _Tools:
        """Provides Tools for Signal Generators and Anomalies Generators"""

        @staticmethod
        def add_outlier_random(
            point: float,
            std: float,
            likelihood: int,
            factor: float | None = None,
            seed: int | None = None,
        ) -> float:
            """Change point into outlier randomly

            Keyword arguments:
                point      -- one data point of a signal
                std        -- standard deviation of the signal
                likelihood -- how likely a outlier should happen (e.g., 90 -> 1 point in 90 will be an outlier)
                factor     -- outlier's expressiveness
                seed       -- seed number for the random number generator (Default: today's timestamp)
            Returns:
                point      -- one data point of a signal
            """
            if factor is None or factor == 0:
                factor = 1
            if seed is None:
                seed = int(_datetime.now().timestamp())
            if std == 0:
                std = 1
            rand = _random.Random(seed)
            if rand.randint(0, likelihood + 1) == likelihood:
                if rand.randint(0, 2) == 1:
                    return point + (std * rand.uniform(1, 2) * factor)
                return point - (std * rand.uniform(1, 2) * factor)
            return point

        @staticmethod
        def add_white_noise_random(
            point: float, noise: float, seed: int | None = None
        ) -> float:
            """Turns point into white noise randomly

            Keyword arguments:
                point -- one data point of a signal
                noise -- strength of the white noise
                seed  -- seed number for the random number generator (Default: today's timestamp)
            Returns:
                point -- one data point of a signal
            """
            if seed is None:
                seed = int(_datetime.now().timestamp())
            # rand = _random.Random(seed)
            _np.random.seed(seed)
            return _np.random.normal(point, _np.random.uniform(0.1, noise), 1)[0]
            # return point + rand.normalvariate(0.0015, rand.uniform(0.1, 0.9))

        @staticmethod
        def add_trend(point: float, index: int, slope: float) -> int | float:
            """Increase point for a signal trend

            Keyword arguments:
                point -- one data point of a signal
                index -- position of the point in the signal
                slope -- slope of the trend
            Returns:
                point -- one data point of a signal
            """
            return point + index * slope

        @staticmethod
        def add_shift(point: float, factor: float) -> int | float:
            """Shift a point for a signal shift

            Keyword arguments:
                point      -- one data point of a signal
                factor     -- strength of the shift
            Returns:
                point      -- one data point of a signal
            """
            return point + factor

        @staticmethod
        def telemetry(
            data_generator: _Generator[float, dict[str, _Any] | None, None],
            start: _pd.Timestamp,
            resolution: float,
            points: int | None = None,
        ) -> _Generator[tuple[_pd.Timestamp, float], dict[str, _Any] | None, None]:
            """Add time information to a signal generator

            Keyword arguments:
                data_generator -- Generator for the data points
                start          -- start date of the telemetry
                points         -- number of data points (default=None)
                resolution -- data point per seconds (e.g., resolution=30 means: 1 data point every 30 seconds)
            Returns:
                point          -- one data point of a signal
            """
            i: int = 0
            step = _pd.Timedelta(value=resolution, unit="s")
            for i, point in enumerate(data_generator):
                if not points or i < points:
                    yield start, point
                    start += step
                else:
                    return
