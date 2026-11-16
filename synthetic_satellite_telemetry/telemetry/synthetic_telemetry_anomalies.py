# Synthetic Satellite Telemetry
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

"""Provides various Anomalies
Anomaly-Types: outliers, gaps, white-noise, trends, signal-shifts,
              resolution changes, frequency changes, signal amplifications
"""

__author__ = "Clemens Schefels"
__email__ = "clemens.schefels@dlr.de"
__copyright__ = "Copyright 2022, Deutsches Zentrum fuer Luft- und Raumfahrt e.V. (DLR)"

import random as _random
from datetime import datetime as _datetime
from datetime import timedelta as _timedelta
from typing import Any as _Any

import numpy as _np
import pandas as _pd

from synthetic_satellite_telemetry.telemetry.synthetic_telemetry_utilities import (
    Utilities as _syut,
)


# TELEMETRY ANOMALIES
class Anomalies:
    """Provides various anomalies
    Anomaly-Typs: outliers, gaps, white-noise, trends, signal-shifts,
                  resolution changes, frequency changes, signal amplifications
    """

    @staticmethod
    def generate_labels_dataframe() -> _pd.DataFrame:
        """Generate an empty dataframe to store the anomalies' labels. All anomalies are documented in such a dataframe.

        Dataframe's columns:
          anomaly_type -- type of the anomaly (e.g., 'outlier')
          start        -- start timestamp of the anomaly
          end          -- end timestamp of the anomaly (if there is one)
          parameter    -- parameter's name
          random_seed  -- random seed from which the random values were generated
        Returns:
            labels       -- dataframe to describe anomalies
        """
        # labels = _pd.DataFrame(columns=["anomaly_type", "start", "end", "parameter", "random_seed"])
        labels = _pd.DataFrame(
            data=[],
            index=_pd.Index([]),
            columns=["anomaly_type", "start", "end", "parameter", "random_seed"],
            dtype=object,
        )
        return labels

    @staticmethod
    def add_points(
        telemetry: _pd.Series, points: list[_Any], time_points: list[_pd.Timestamp]
    ) -> _pd.Series:
        """Add telemetry data points to telemetry data at give time points.

        Keyword arguments:
            telemetry   -- telemetry data
            points      -- ordered (according to time_points) list of data points
            time_points -- list of pandas timestamps
                           (the time_points where the data points will be placed)
        Returns:
            telemetry   -- telemetry data
        """
        telemetry_with_points = telemetry.copy()
        telemetry_with_points[time_points] = points
        return telemetry_with_points

    @staticmethod
    def add_points_random(
        telemetry: _pd.Series,
        points: list[_Any],
        sequence: bool = False,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add points at random time points to telemetry data.

        Keyword arguments:
            telemetry -- telemetry data
            points    -- list of points
            sequence  -- interpret the list of points as a sequence (default: False)
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        telemetry_with_points = telemetry.copy()
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        time_points = []
        duration: _pd.Timedelta  # = None
        if sequence:
            duration = (
                telemetry_with_points.index[0]
                - telemetry_with_points.index[len(points)]
            )
            start_point = _syut.__find_pos__(telemetry.index, labels, rand, duration, 1)
            time_points = telemetry_with_points[start_point[-1] :][
                : len(points)
            ].index.to_list()
            labels = labels.dropna(how="all", axis=1)
            labels = _pd.concat(
                [
                    labels,
                    _pd.DataFrame(
                        {
                            "anomaly_type": "points",
                            "start": time_points[0],
                            "end": time_points[-1],
                            "parameter": str({"points": points}),
                            "random_seed": seed,
                        },
                        index=_pd.Index([0]),
                    ),
                ],
                ignore_index=True,
            ).replace([_np.nan], [None])
        else:
            if isinstance(telemetry.index, _pd.DatetimeIndex):
                duration = _pd.Timedelta(telemetry.index.freq)
            else:
                duration = telemetry.index[1] - telemetry.index[0]
            time_points = _syut.__find_pos__(
                telemetry.index, labels, rand, duration, len(points)
            )
            for i, point in enumerate(points):
                telemetry_with_points[time_points[-1]] = point
                labels = labels.dropna(how="all", axis=1)
                labels = _pd.concat(
                    [
                        labels,
                        _pd.DataFrame(
                            {
                                "anomaly_type": "point",
                                "start": time_points[i],
                                "end": None,
                                "parameter": str({"points": point}),
                                "random_seed": seed,
                            },
                            index=_pd.Index([0]),
                        ),
                    ],
                    ignore_index=True,
                ).replace([_np.nan], [None])
        return (
            Anomalies.add_points(
                telemetry=telemetry_with_points, points=points, time_points=time_points
            ),
            labels,
        )

    @staticmethod
    def add_outliers_random(
        telemetry: _pd.Series,
        factor: float,
        count: int,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add random outliers at random timepoints to telemetry data.

        Keyword arguments:
            telemetry -- telemetry data
            factor    -- outlier's expressiveness
            count     -- number of outliers
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        std = telemetry.std()
        outliers = []
        pos = []
        if (
            isinstance(telemetry.index, _pd.DatetimeIndex)
            and telemetry.index.freq is not None
        ):
            pos = _syut.__find_pos__(
                telemetry.index,
                labels,
                rand,
                _pd.Timedelta(telemetry.index.freq),
                count,
            )
        else:
            pos = _syut.__find_pos__(
                telemetry.index,
                labels,
                rand,
                telemetry.index[1] - telemetry.index[0],
                count,
            )
        for _ in range(count):
            outlier = (
                std * rand.uniform(1, 2) * factor
                if std != 0
                else rand.uniform(1, 2) * factor
            )
            if rand.randint(0, 2) == 1:
                outlier *= -1
            outliers.append(outlier)
        for start in pos:
            labels = labels.dropna(how="all", axis=1)
            labels = _pd.concat(
                [
                    labels,
                    _pd.DataFrame(
                        {
                            "anomaly_type": "outlier",
                            "start": start,
                            "end": None,
                            "parameter": str({"factor": factor}),
                            "random_seed": seed,
                        },
                        index=_pd.Index([0]),
                    ),
                ],
                ignore_index=True,
            ).replace([_np.nan], [None])
        return (
            Anomalies.add_points(
                telemetry=telemetry, points=outliers[: len(pos)], time_points=pos
            ),
            labels,
        )

    @staticmethod
    def add_gap(
        telemetry: _pd.Series,
        start: _pd.Timestamp,
        end: _pd.Timestamp,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add one gap (drop data and time index) to telemetry data

        Keyword arguments:
            telemetry -- telemetry data
            start     -- gap's start-timestamps
            end       -- gap's end-timestamps
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        label = _pd.DataFrame(
            {
                "anomaly_type": "gap",
                "start": start,
                "end": end,
                "parameter": None,
                "random_seed": seed,
            },
            index=_pd.Index([0]),
        )
        labels = labels.dropna(how="all", axis=1)
        labels = _pd.concat([labels, label], ignore_index=True).replace(
            [_np.nan], [None]
        )
        labels[[column for column in label.columns if column not in labels.columns]] = (
            None
        )
        return telemetry.copy().drop(labels=telemetry[start:end].index), labels

    @staticmethod
    def add_gaps_random(
        telemetry: _pd.Series,
        duration: _pd.Timedelta,
        count: int,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add gaps (drop data and time index) at random timepoints to telemetry data.

        Keyword arguments:
            telemetry -- telemetry data
            duration  -- duration/timedelta of the gaps
            count     -- number of gaps
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        pos = _syut.__find_pos__(telemetry.index, labels, rand, duration, count)
        for i in range(count):
            telemetry, labels = Anomalies.add_gap(
                telemetry, pos[i], pos[i] + duration, seed, labels
            )
        if labels is not None:
            labels = labels.sort_values(by=["start"], ignore_index=True)
        return telemetry, labels

    @staticmethod
    def add_white_noise(
        telemetry: _pd.Series,
        noise: float | None = None,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Adds white noise to telemetry data.

        Keyword arguments:
            telemetry -- telemetry data
            noise     -- white noise strength
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        if seed is None:
            seed = int(_datetime.now().timestamp())
        _np.random.seed(seed)
        if noise is None:
            noise = 0.9
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()

        labels = labels.dropna(how="all", axis=1)
        labels = _pd.concat(
            [
                labels,
                _pd.DataFrame(
                    {
                        "anomaly_type": "white noise",
                        "start": telemetry.index[0],
                        "end": telemetry.index[-1],
                        "parameter": str({"noise": noise}),
                        "random_seed": seed,
                    },
                    index=_pd.Index([0]),
                ),
            ],
            ignore_index=True,
        ).replace([_np.nan], [None])
        white_noise = _np.random.normal(
            telemetry.mean(),
            (
                noise * telemetry.std()
                if telemetry.std() != 0
                else _random.uniform(0.1, noise)
            ),
            telemetry.index.size,
        )
        return telemetry[:] + white_noise, labels

    @staticmethod
    def add_white_noise_random(
        telemetry: _pd.Series,
        noise_min: float | None = None,
        noise_max: float | None = None,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add white noise to telemetry data with random intensity (between factor_min and factor_max).

        Keyword arguments:
            telemetry  -- telemetry data
            noise_min -- minimum white noise strength
            noise_max -- maximum white noise strength
            seed       -- seed number for the random number generator
            labels     -- anomalies' labels
        Returns:
            telemetry  -- telemetry data
            labels     -- anomalies' labels
        """
        if seed is None:
            seed = round(_datetime.now().timestamp())
        _np.random.seed(seed)
        if noise_min is None or noise_max is None:
            noise = _np.random.uniform(0.0, 0.9)
        else:
            noise = _np.random.uniform(noise_min, noise_max)
        return Anomalies.add_white_noise(telemetry, noise, seed, labels)

    @staticmethod
    def add_white_noises_random(
        telemetry: _pd.Series,
        count: int,
        noise_min: float | None = None,
        noise_max: float | None = None,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add white noise to telemetry data with random intensity (between factor_min and factor_max)
           and at random timepoints (with random length)

        Keyword arguments:
            telemetry -- telemetry data
            count     -- number of white noise sections
            noise_min -- minimum white noise strength
            noise_max -- maximum white noise strength
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        telemetries_with_noise = []
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        seeds = [seed] + rand.sample(range(1, telemetry.index.size), count - 1)
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        ilocs = _random.sample(range(telemetry.index.size - 1), count - 1)
        ilocs.sort()
        ilocs = [0] + ilocs + [-1]
        for i, iloc in enumerate(ilocs):
            if iloc != -1:
                telemetry_with_noise, labels = Anomalies.add_white_noise_random(
                    telemetry[iloc : ilocs[i + 1]],
                    noise_min,
                    noise_max,
                    seeds[i],
                    labels,
                )
                telemetries_with_noise.append(telemetry_with_noise)
        telemetries_noisy = _pd.concat(telemetries_with_noise)
        telemetry = telemetries_noisy.groupby(telemetries_noisy.index).last()
        if labels is not None:
            labels = labels.sort_values(by=["start"], ignore_index=True)
        return telemetry, labels

    @staticmethod
    def trend(telemetry: _pd.Series, slope: float) -> _pd.Series:
        """Add a slope to telemetry data

        Keyword arguments:
            telemetry -- telemetry data
            slope     -- slope of the trend
        Returns:
            telemetry -- telemetry data
        """
        return telemetry.copy() + _np.arange(len(telemetry)) * slope

    @staticmethod
    def add_trend(
        telemetry: _pd.Series,
        start: _pd.Timestamp,
        end: _pd.Timestamp,
        slope: float,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add a trend to telemetry data

        Keyword arguments:
            telemetry -- telemetry data
            start     -- trend's start-timestamps
            end       -- trend's end-timestamps
            slope     -- slope of the trend
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()

        labels = labels.dropna(how="all", axis=1)
        labels = _pd.concat(
            [
                labels,
                _pd.DataFrame(
                    {
                        "anomaly_type": "trend",
                        "start": start,
                        "end": end,
                        "parameter": str({"slope": slope}),
                        "random_seed": seed,
                    },
                    index=_pd.Index([0]),
                ),
            ],
            ignore_index=True,
        ).replace([_np.nan], [None])
        return (
            _pd.concat(
                [
                    telemetry[telemetry.index < start],
                    Anomalies.trend(telemetry[start:end], slope),
                    telemetry[telemetry.index > end],
                ]
            ),
            labels,
        )

    @staticmethod
    def add_trends_random(
        telemetry: _pd.Series,
        duration: _pd.Timedelta,
        slope: float,
        count: int,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add random trends to telemetry data

        Keyword arguments:
            telemetry -- telemetry data
            duration  -- trend's duration/timedelta
            slope     -- trend's slope
            seed      -- seed number for the random number generator
            count     -- number of gaps
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        pos = _syut.__find_pos__(telemetry.index, labels, rand, duration, count)
        for i in range(count):
            telemetry, labels = Anomalies.add_trend(
                telemetry, pos[i], pos[i] + duration, slope, seed, labels
            )
        if labels is not None:
            labels = labels.sort_values(by=["start"], ignore_index=True)
        return telemetry, labels

    @staticmethod
    def shift(telemetry: _pd.Series, shift: float) -> _pd.Series:
        """Shift the telemetry data by a positive or a negative value

        Keyword arguments:
            telemetry -- telemetry data
            shift     -- value of the shift
        Returns:
            telemetry -- telemetry data
        """
        return telemetry.copy() + shift

    @staticmethod
    def add_shift(
        telemetry: _pd.Series,
        start: _pd.Timestamp,
        end: _pd.Timestamp,
        shift: float,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add one frequency shift to telemetry data at a certain time interval

        Keyword arguments:
            telemetry -- telemetry data
            start     -- frequency shift's beginn
            end       -- frequency shift's end
            shift     -- signal's shift
            seed      -- seed for generating a random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        if start is None:
            start = telemetry.index[0]
        if end is None:
            end = start + _timedelta(minutes=100)
        telemetry_shifted = Anomalies.shift(telemetry[start:end], shift)
        telemetry_with_shift = _pd.concat([telemetry, telemetry_shifted])
        labels = labels.dropna(how="all", axis=1)
        labels = _pd.concat(
            [
                labels,
                _pd.DataFrame(
                    {
                        "anomaly_type": "freq_shift",
                        "start": start,
                        "end": end,
                        "parameter": str({"shift": shift}),
                        "random_seed": seed,
                    },
                    index=_pd.Index([0]),
                ),
            ],
            ignore_index=True,
        ).replace([_np.nan], [None])
        return (telemetry_with_shift.groupby(telemetry_with_shift.index).last(), labels)

    @staticmethod
    def add_shifts_random(
        telemetry: _pd.Series,
        duration: _pd.Timedelta,
        shift: float,
        count: int,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add signal shifts to telemetry data at random timepoints

        Keyword arguments:
            telemetry -- telemetry data
            duration  -- signal shift's duration
            shift     -- signal's shift
            count     -- number of shifts
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        pos = _syut.__find_pos__(telemetry.index, labels, rand, duration, count)
        for i in range(count):
            telemetry, labels = Anomalies.add_shift(
                telemetry, pos[i], pos[i] + duration, shift, seed, labels
            )
        if labels is not None:
            labels = labels.sort_values(by=["start"], ignore_index=True)
        return telemetry, labels

    @staticmethod
    def add_resolution_change(
        telemetry: _pd.Series,
        start: _pd.Timestamp,
        end: _pd.Timestamp,
        resolution: float,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add a change of the telemetry's resolution at a certain time interval

        Keyword arguments:
            telemetry  -- telemetry data
            start      -- frequency shift's begin
            end        -- frequency shift's end
            resolution -- data point per seconds (e.g., resolution=30 means: 1 data point every 30 seconds)
            seed       -- seed number for the random number generator
            labels     -- anomalies' labels
        Returns:
            telemetry  -- telemetry data
            labels     -- anomalies' labels
        """
        telemetry = _pd.concat(
            [
                telemetry[:start],
                telemetry[start:end].asfreq(freq=f"{resolution}s", method="bfill"),
                telemetry[end:],
            ]
        )
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        labels = labels.dropna(how="all", axis=1)
        labels = _pd.concat(
            [
                labels,
                _pd.DataFrame(
                    {
                        "anomaly_type": "resolution_change",
                        "start": start,
                        "end": end,
                        "parameter": str({"resolution": resolution}),
                        "random_seed": seed,
                    },
                    index=_pd.Index([0]),
                ),
            ],
            ignore_index=True,
        ).replace([_np.nan], [None])
        return telemetry, labels

    @staticmethod
    def add_resolution_changes_random(
        telemetry: _pd.Series,
        duration: _pd.Timedelta,
        count: int,
        resolution: float,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add a resolution change to telemetry data at random timepoints to telemetry data

        Keyword arguments:
            telemetry  -- telemetry data
            duration   -- duration of the resolution change
            count      -- number of the resolution changes
            resolution -- data point per seconds (e.g., resolution=30 means: 1 data point every 30 seconds)
            seed       -- seed number for the random number generator
            labels     -- anomalies' labels
        Returns:
            telemetry  -- telemetry data
            labels     -- anomalies' labels
        """
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        pos = _syut.__find_pos__(telemetry.index, labels, rand, duration, count)
        tm = telemetry.copy()
        for i in range(count):
            tm, labels = Anomalies.add_resolution_change(
                tm, pos[i], pos[i] + duration, resolution, seed, labels
            )
        if labels is not None:
            labels = labels.sort_values(by=["start"], ignore_index=True)
        return tm, labels

    @staticmethod
    def change_frequency(
        telemetry: _pd.Series,
        factor: int,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Change frequency of telemetry data

        Keyword arguments:
            telemetry -- telemetry data
            factor    -- change factor of the frequency
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        start = telemetry.index[0]
        end = telemetry.index[-1]
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        labels = labels.dropna(how="all", axis=1)
        labels = _pd.concat(
            [
                labels,
                _pd.DataFrame(
                    {
                        "anomaly_type": "freq_change",
                        "start": start,
                        "end": end,
                        "parameter": str({"factor": factor}),
                        "random_seed": seed,
                    },
                    index=_pd.Index([0]),
                ),
            ],
            ignore_index=True,
        ).replace([_np.nan], [None])
        if factor >= 1:
            return (
                _pd.Series(
                    telemetry.values.tolist()[:] * factor,
                    index=_pd.date_range(
                        start, end, periods=telemetry.index.size * factor
                    ),
                ),
                labels,
            )
        duration = (end - start) / factor
        return (
            _pd.Series(
                telemetry.values,
                index=_pd.date_range(
                    start, start + duration, periods=telemetry.index.size
                ),
            )[start:end],
            labels,
        )

    @staticmethod
    def add_frequency_change(
        telemetry: _pd.Series,
        start: _pd.Timestamp,
        end: _pd.Timestamp,
        factor: int,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add a frequency change at a timepoint (start, end) to telemetry data

        Keyword arguments:
            telemetry -- telemetry data
            start     -- frequency change's start-timestamp
            end       -- frequency change's end-timestamp
            factor    -- change of the frequency
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        telemetry_with_new_freq, labels = Anomalies.change_frequency(
            telemetry[start:end], factor, seed, labels
        )
        return (
            _pd.concat(
                [
                    telemetry[telemetry.index < start],
                    telemetry_with_new_freq,
                    telemetry[telemetry.index > end],
                ]
            ),
            labels,
        )

    @staticmethod
    def add_frequency_changes_random(
        telemetry: _pd.Series,
        duration: _pd.Timedelta,
        factor: int,
        count: int,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add frequency changes at random timepoints to telemetry data

        Keyword arguments:
            telemetry -- telemetry data
            duration  -- duration of the frequency changes
            factor    -- change of the frequency
            count     -- number of frequency changes
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        pos = _syut.__find_pos__(telemetry.index, labels, rand, duration, count)
        for i in range(count):
            telemetry, labels = Anomalies.add_frequency_change(
                telemetry, pos[i], pos[i] + duration, factor, seed, labels
            )
        if labels is not None:
            labels = labels.sort_values(by=["start"], ignore_index=True)
        return telemetry, labels

    @staticmethod
    def amplification(telemetry: _pd.Series, factor: float) -> _pd.Series:
        """Amplify the signal

        Keyword arguments:
            telemetry -- telemetry data
            factor    -- change of the amplification

        Returns:
            telemetry -- telemetry data
        """
        return (telemetry - telemetry.mean()) * factor + telemetry.mean()

    @staticmethod
    def add_amplification(
        telemetry: _pd.Series,
        start: _pd.Timestamp,
        end: _pd.Timestamp,
        factor: float,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add an amplification change of the signal at a timepoint (start, end) to telemetry data.

        Keyword arguments:
            telemetry -- telemetry data
            start     -- amplification change's start-timestamp
            end       -- amplification change's end-timestamp
            factor    -- change of the amplification
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        labels = labels.dropna(how="all", axis=1)
        labels = _pd.concat(
            [
                labels,
                _pd.DataFrame(
                    {
                        "anomaly_type": "amplification",
                        "start": start,
                        "end": end,
                        "parameter": str({"factor": factor}),
                        "random_seed": seed,
                    },
                    index=_pd.Index([0]),
                ),
            ],
            ignore_index=True,
        ).replace([_np.nan], [None])
        return (
            _pd.concat(
                [
                    telemetry[telemetry.index < start],
                    Anomalies.amplification(telemetry[start:end], factor),
                    telemetry[telemetry.index > end],
                ]
            ),
            labels,
        )

    @staticmethod
    def add_amplifications_random(
        telemetry: _pd.Series,
        duration: _pd.Timedelta,
        factor: float,
        count: int,
        seed: int | None = None,
        labels: _pd.DataFrame | None = None,
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Add amplifications changes at random timepoints to telemetry data.

        Keyword arguments:
            telemetry -- telemetry data
            duration  -- duration of the amplification changes
            factor    -- change of the amplification
            count     -- number of amplification changes
            seed      -- seed number for the random number generator
            labels    -- anomalies' labels
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        if seed is None:
            seed = int(_datetime.now().timestamp())
        rand = _random.Random(seed)
        if labels is None:
            labels = Anomalies.generate_labels_dataframe()
        pos = _syut.__find_pos__(telemetry.index, labels, rand, duration, count)
        for i in range(count):
            telemetry, labels = Anomalies.add_amplification(
                telemetry, pos[i], pos[i] + duration, factor, seed, labels
            )
        if labels is not None:
            labels = labels.sort_values(by=["start"], ignore_index=True)
        return telemetry, labels
