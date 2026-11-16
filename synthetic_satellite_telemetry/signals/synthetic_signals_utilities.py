# Synthetic Satellite Telemetry Data
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

"""Provides utilities for the Synthetic Satellite Telemetry Library"""

__author__ = "Clemens Schefels"
__email__ = "clemens.schefels@dlr.de"
__copyright__ = "Copyright 2022, Deutsches Zentrum fuer Luft- und Raumfahrt e.V. (DLR)"

import numpy as _np

from synthetic_satellite_telemetry.signals import SignalGenerators as _SignalGenerators


# SIGNAL GENERATORS
class Utilities:
    """Provides utilities for the Synthetic Satellite Telemetry Library"""

    @staticmethod
    def settings(
        signal_type: str | None = None,
        frequency: float | None = None,
        amplitude: float | None = None,
        resolution: float | None = None,
        points: int | None = None,
        step_duration: int | None = None,
        zero_count: int | None = None,
        one_count: int | None = None,
        modes: list[int | float] | None = None,
        random_seed: int | None = None,
        offset: float | None = None,
        reset: int | None = None,
        slope: float | None = None,
        real_signal: _np.ndarray | None = None,
        real_signal_frequency: float | None = None,
    ) -> dict:
        """Generate signal settings dictionary.

        Keyword arguments:
            signal_settings           -- Dictionary containing the following members:
                signal_type           -- signal's type (default: 'sine')
                frequency             -- signal's frequency (default: 2)
                amplitude             -- signal's amplitude (default: 5)
                resolution            -- data point per seconds (e.g., resolution=30 means:
                                         1 data point every 30 seconds) (default: 30)
                points                -- number of data points (default: 1000)
                step_duration         -- points to the step (default: 500)
                zero_count            -- number of zeros (till first one)
                one_count             -- number of ones (after the lest zero)
                modes                 -- sequence of mode values (default: [2, 3, 8])
                random_seed           -- seed for random number generator (default: 0)
                offset                -- start y-value of the signal (default: 0.0)
                reset                 -- number of points after the signal is set back to the start value (default: None)
                slope                 -- slope of the signal (default: 0.2)
                real_signal           -- snippet of (real) signal data (default: np.random.normal(10, 10, 10))
                real_signal_frequency -- real signal frequency (default: 3)
        Returns:
            signal_settings           -- signal settings
        """
        signal_settings = {
            "signal_type": signal_type,
            "frequency": frequency,
            "amplitude": amplitude,
            "resolution": resolution,
            "points": points,
            "step_duration": step_duration,
            "modes": modes,
            "zero_count": zero_count,
            "one_count": one_count,
            "random_seed": random_seed,
            "offset": offset,
            "reset": reset,
            "slope": slope,
            "real_signal": real_signal,
            "real_signal_frequency": real_signal_frequency,
        }
        if signal_settings["signal_type"] is None:
            signal_settings["signal_type"] = "sine"
        if signal_settings["frequency"] is None:
            signal_settings["frequency"] = 2
        if signal_settings["amplitude"] is None:
            signal_settings["amplitude"] = 5
        if signal_settings["resolution"] is None:
            signal_settings["resolution"] = 30
        if signal_settings["points"] is None:
            signal_settings["points"] = 1000
        if signal_settings["step_duration"] is None:
            signal_settings["step_duration"] = 500
        if signal_settings["zero_count"] is None:
            signal_settings["zero_count"] = 180
        if signal_settings["one_count"] is None:
            signal_settings["one_count"] = 20
        if signal_settings["modes"] is None:
            signal_settings["modes"] = [2, 3, 8]
        if signal_settings["random_seed"] is None:
            signal_settings["random_seed"] = 0
        if signal_settings["offset"] is None:
            signal_settings["offset"] = 0.0
        # if signal_settings["reset"] is None:
        #    signal_settings["reset"] = None
        if signal_settings["slope"] is None:
            signal_settings["slope"] = 0.2
        if signal_settings["real_signal"] is None:
            signal_settings["real_signal"] = _np.random.normal(10, 10, 10)
        if signal_settings["real_signal_frequency"] is None:
            signal_settings["real_signal_frequency"] = 3
        return signal_settings

    @staticmethod
    def generate_signal(
        signal_type: str | None = None,
        frequency: float | None = None,
        amplitude: float | None = None,
        resolution: float | None = None,
        points: int | None = None,
        step_duration: int | None = None,
        zero_count: int | None = None,
        one_count: int | None = None,
        modes: list[int | float] | None = None,
        random_seed: int | None = None,
        offset: float | None = None,
        reset: int | None = None,
        slope: float | None = None,
        real_signal: _np.ndarray | None = None,
        real_signal_frequency: float | None = None,
    ) -> _np.ndarray:
        """Generate the signal for the telemetry depending on selected type

        Keyword arguments:
            signal_settings           -- Dictionary containing the following members:
                signal_type           -- signal's type (default: 'sine')
                frequency             -- signal's frequency (default: 2)
                amplitude             -- signal's amplitude (default: 5)
                resolution            -- data point per seconds (e.g., resolution=30 means:
                                         1 data point every 30 seconds) (default: 30)
                points                -- number of data points (default: 1000)
                step_duration         -- points to the step (default: 500)
                zero_count            -- number of zeros (till first one)
                one_count             -- number of ones (after the lest zero)
                modes                 -- sequence of mode values (default: [2, 3, 8])
                random_seed           -- seed for random number generator (default: 0)
                offset                -- start y-value of the signal (default: 0.0)
                reset                 -- number of points after the signal is set back to the start value (default: None)
                slope                 -- slope of the signal (default: 0.2)
                real_signal           -- real signal data (default: np.random.normal(10, 10, 10))
                real_signal_frequency -- real signal frequency (default: 3)
        Returns:
            signal -- signal data
        """
        signal_settings = Utilities.settings(
            signal_type=signal_type,
            frequency=frequency,
            amplitude=amplitude,
            resolution=resolution,
            points=points,
            step_duration=step_duration,
            zero_count=zero_count,
            one_count=one_count,
            modes=modes,
            random_seed=random_seed,
            offset=offset,
            reset=reset,
            slope=slope,
            real_signal=real_signal,
            real_signal_frequency=real_signal_frequency,
        )
        signal: _np.ndarray = _np.array([])
        if signal_settings["signal_type"] == "flat":
            signal = _np.array(
                list(
                    _SignalGenerators.flat_signal(
                        amplitude=signal_settings["amplitude"],
                        points=signal_settings["points"],
                    )
                )
            )
        elif signal_settings["signal_type"] == "sine":
            signal = _np.array(
                list(
                    _SignalGenerators.sine_signal(
                        frequency=signal_settings["frequency"],
                        amplitude=signal_settings["amplitude"],
                        points=signal_settings["points"],
                        resolution=signal_settings["resolution"],
                    )
                )
            )
        elif signal_settings["signal_type"] == "cosine":
            signal = _np.array(
                list(
                    _SignalGenerators.cosine_signal(
                        frequency=signal_settings["frequency"],
                        amplitude=signal_settings["amplitude"],
                        points=signal_settings["points"],
                        resolution=signal_settings["resolution"],
                    )
                )
            )
        elif signal_settings["signal_type"] == "square":
            signal = _np.array(
                list(
                    _SignalGenerators.square_signal(
                        frequency=signal_settings["frequency"],
                        amplitude=signal_settings["amplitude"],
                        points=signal_settings["points"],
                        resolution=signal_settings["resolution"],
                    )
                )
            )
        elif signal_settings["signal_type"] == "triangle":
            signal = _np.array(
                list(
                    _SignalGenerators.triangle_signal(
                        frequency=signal_settings["frequency"],
                        amplitude=signal_settings["amplitude"],
                        points=signal_settings["points"],
                        resolution=signal_settings["resolution"],
                    )
                )
            )
        elif signal_settings["signal_type"] == "step":
            signal = _np.array(
                list(
                    _SignalGenerators.step_signal(
                        duration=signal_settings["step_duration"],
                        amplitude=signal_settings["amplitude"],
                        points=signal_settings["points"],
                    )
                )
            )
        elif signal_settings["signal_type"] == "steps":
            signal = _np.array(
                list(
                    _SignalGenerators.steps_signal(
                        duration=signal_settings["step_duration"],
                        amplitude=signal_settings["amplitude"],
                        offset=signal_settings["offset"],
                        reset=signal_settings["reset"],
                        points=signal_settings["points"],
                    )
                )
            )
        elif signal_settings["signal_type"] == "steps_random":
            signal = _np.array(
                list(
                    _SignalGenerators.steps_signal_random(
                        duration=signal_settings["step_duration"],
                        amplitude=signal_settings["amplitude"],
                        points=signal_settings["points"],
                        seed=signal_settings["random_seed"],
                    )
                )
            )
        elif signal_settings["signal_type"] == "binary":
            signal = _np.array(
                list(
                    _SignalGenerators.binary_signal(
                        zero_count=signal_settings["zero_count"],
                        one_count=signal_settings["one_count"],
                        amplitude=signal_settings["amplitude"],
                        points=signal_settings["points"],
                    )
                )
            )
        elif signal_settings["signal_type"] == "modes":
            signal = _np.array(
                list(
                    _SignalGenerators.modes_changes(
                        frequency=signal_settings["frequency"],
                        amplitude=signal_settings["amplitude"],
                        modes=signal_settings["modes"],
                        points=signal_settings["points"],
                        resolution=signal_settings["resolution"],
                    )
                )
            )
        elif signal_settings["signal_type"] == "modes_random":
            signal = _np.array(
                list(
                    _SignalGenerators.modes_changes_random(
                        frequency=signal_settings["frequency"],
                        amplitude=signal_settings["amplitude"],
                        modes=signal_settings["modes"],
                        points=signal_settings["points"],
                        resolution=signal_settings["resolution"],
                        seed=signal_settings["random_seed"],
                    )
                )
            )
        elif signal_settings["signal_type"] == "ramp":
            signal = _np.array(
                list(
                    _SignalGenerators.ramp_signal(
                        slope=signal_settings["slope"],
                        offset=signal_settings["offset"],
                        reset=signal_settings["reset"],
                        points=signal_settings["points"],
                    )
                )
            )
        elif signal_settings["signal_type"] == "real":
            signal = _np.array(
                list(
                    _SignalGenerators.multiplied_signal(
                        signal=signal_settings["real_signal"],
                        signal_frequency=signal_settings["real_signal_frequency"],
                        frequency=signal_settings["frequency"],
                        points=signal_settings["points"],
                        resolution=signal_settings["resolution"],
                    )
                )
            )
        return signal
