# Synthetic Satellite Telemetry
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

"""Provides telemetry methods and various Anomalies
Telemetry for Signal-Types: flat, sine, cosine, square, triangle, step, steps,
                           steps_random, modes, modes_random, ramp, real, combined
"""

__author__ = "Clemens Schefels"
__email__ = "clemens.schefels@dlr.de"
__copyright__ = "Copyright 2022, Deutsches Zentrum fuer Luft- und Raumfahrt e.V. (DLR)"

from datetime import datetime as _datetime
from datetime import timedelta as _timedelta
from pathlib import Path as _Path

import matplotlib.pyplot as _plt
import numpy as _np
import pandas as _pd

from synthetic_satellite_telemetry.telemetry.synthetic_telemetry_utilities import (
    Utilities as _syut,
)


# TELEMETRY
class Telemetry:
    """Provides telemetry methods and various Anomalies"""

    @staticmethod
    def generate_telemetry(
        signal: _np.ndarray,
        resolution: float,
        start: _pd.Timestamp | None = None,
        end: _pd.Timestamp | None = None,
    ) -> _pd.Series:
        """Generate a telemetry signal.

        Keyword arguments:
            signal     -- array with the telemetry data points
            resolution -- data point per seconds (e.g., resolution=30 means: 1 data point every 30 seconds)
            start      -- start timestamp of the output signal (default: today)
            end        -- end timestamp of the output signal
        Returns:
            telemetry  -- telemetry data with time index
        """
        if start and end:
            index = _pd.date_range(start, end, freq=f"{resolution}s")
        elif start:
            index = _pd.date_range(
                start=start, periods=signal.size, freq=f"{resolution}s"
            )
        else:
            index = _pd.date_range(
                start=_datetime.now(), periods=signal.size, freq=f"{resolution}s"
            )
        return _pd.Series(data=signal, index=index)

    @staticmethod
    def plot_telemetry(
        telemetry: _pd.Series,
        labels: _pd.DataFrame | None = None,
        show_points: bool | None = None,
    ) -> None:
        """Plot a telemetry signal with its labels (if given).

        Keyword arguments:
          telemetry   -- telemetry data
          labels      -- anomalies' labels (default: None)
          show_points -- display data points in plot (default: False)
        """
        # _pd.options.plotting.backend = "plotly"
        point_style = ""
        if show_points:
            point_style = ".-"
        axis = telemetry.plot(style=point_style)
        if labels is not None:
            for _, start_end in labels[["start", "end", "anomaly_type"]].iterrows():
                if start_end.iloc[-1] != "white noise":
                    if (
                        (start_end.iloc[1] is _pd.NaT)
                        or (start_end.iloc[1] is None)
                        or _pd.isna(start_end.iloc[1])
                    ):
                        axis.axvspan(
                            start_end.iloc[0], start_end.iloc[0], alpha=0.8, color="red"
                        )
                    else:
                        axis.axvspan(
                            start_end.iloc[0], start_end.iloc[1], alpha=0.8, color="red"
                        )
                    axis.annotate(
                        start_end.iloc[-1], (start_end.iloc[0], telemetry.max())
                    )
        _plt.show()

    @staticmethod
    def telemetry_to_csv(
        telemetry: _pd.Series,
        labels: _pd.DataFrame | None = None,
        filename: str = "telemetry.csv",
        folder: str = "./",
        timestamp: bool = False,
    ) -> None:
        """Write telemetry data and anomalies' labels (if given) into seperate csv-files:
             Telemetry csv-file with two columns: time, data
             Anomaly csv-file with five columns: anomaly_type, start, end, parameter, random_seed

        Keyword arguments:
          telemetry -- telemetry data
          labels    -- anomalies' labels (default: None)
          filename  -- file name (default: 'telemetry.csv')
          folder    -- folder of the filename (default: './')
          timestamp -- save date as timestamp (default: False)
        """
        if telemetry is not None and len(telemetry):
            if filename.lower()[-4:] == ".csv":
                folder_filename = _Path(folder, filename)
            else:
                folder_filename = _Path(folder, filename + ".csv")
            if timestamp:
                tm_with_timestamps = _syut.__to_timestamp__(telemetry)
                if tm_with_timestamps is not None:
                    tm_with_timestamps.to_csv(path_or_buf=folder_filename, header=None)
            else:
                telemetry.to_csv(path_or_buf=folder_filename, header=None)
        if labels is not None and len(labels):
            if filename.lower()[-4:] == ".csv":
                folder_filename = _Path(folder, filename[:-4] + "_labels.csv")
            else:
                folder_filename = _Path(folder, filename + "_labels.csv")
            if timestamp:
                an_with_timestamps = _syut.__to_timestamp__(labels)
                if an_with_timestamps is not None:
                    an_with_timestamps.to_csv(folder_filename)
            else:
                labels.to_csv(folder_filename)

    @staticmethod
    def telemetry_from_csv(folder: str, filename: str) -> _pd.Series:
        """Read telemetry data from csv-file with two columns:
             time, data

        Keyword arguments:
            folder    -- folder containing the telemetry csv-file
            filename  -- telemetry data csv-filename
        Returns:
            telemetry -- telemetry data
        """
        # telemetry = _pd.read_csv(folder + filename, header=None, index_col=0, squeeze=True)
        telemetry = _pd.read_csv(
            _Path(folder, filename), header=None, index_col=0
        ).squeeze()
        if isinstance(telemetry.index[0], _np.float64):
            telemetry.index = [
                _datetime.fromtimestamp(time) for time in telemetry.index
            ]
        else:
            telemetry.index = telemetry.index.astype("datetime64[ns]")
        return telemetry

    @staticmethod
    def labels_from_csv(folder: str, filename: str) -> _pd.DataFrame:
        """Read anomaly labels from csv-file with five columns:
             anomaly_type, start, end, parameter, random_seed

        Keyword arguments:
            folder    -- folder containing the anomaly csv-file
            filename  -- anomaly data csv-filename
        Returns:
            labels    -- anomalies' labels
        """
        labels = _pd.read_csv(_Path(folder, filename), header=0, index_col=0)
        if isinstance(labels.start.iloc[0], _np.float64):
            labels["start"] = [_datetime.fromtimestamp(time) for time in labels.start]
            labels["end"] = [_datetime.fromtimestamp(time) for time in labels.end]
        else:
            labels["start"] = labels.start.astype("datetime64[ns]")
            labels["end"] = labels.end.astype("datetime64[ns]")
        return labels

    @staticmethod
    def telemetry_with_labels_from_csv(
        folder: str, filename: str
    ) -> tuple[_pd.Series, _pd.DataFrame]:
        """Read telemetry data and anomaly labels from csv-files

        Keyword arguments:
            folder    -- folder containing the csv-files
            filename  -- telemetry csv-filename
                         (anomalies' labels filename is <telemetry_filename>_labels.csv)
        Returns:
            telemetry -- telemetry data
            labels    -- anomalies' labels
        """
        if filename.split(".")[-1].lower() == "csv":
            return Telemetry.telemetry_from_csv(
                folder, filename
            ), Telemetry.labels_from_csv(
                folder, filename.split(".")[:-1][0] + "_labels.csv"
            )
        return Telemetry.telemetry_from_csv(
            folder, filename + ".csv"
        ), Telemetry.labels_from_csv(folder, filename + "_labels.csv")

    @staticmethod
    def telemetry_from_numpy(
        folder: str, filename: str, unit: str | None = None
    ) -> _pd.Series:
        """Read telemetry data from numpy file with two columns:
             time, data

        Keyword arguments:
            folder    -- folder containing the telemetry numpy-file
            filename  -- telemetry data numpy-filename
            unit      -- unit of the timestamp (default: 'ms')
        Returns:
            telemetry -- telemetry data
        """
        timestamps, datapoints = _np.load(_Path(folder, filename), allow_pickle=True)
        if unit is None:
            timestamps = _pd.to_datetime(timestamps, unit="ms")
        else:
            timestamps = _pd.to_datetime(timestamps, unit=unit)
        return _pd.Series(datapoints, index=timestamps)

    @staticmethod
    def telemetry_from_pickle(
        folder: str, filename: str, parameter: str, unit: str | None = None
    ) -> _pd.Series:
        """Read telemetry data from pickled directory file:
             key=parameter, value=[[timestamps], [telemetry]]

        Keyword arguments:
            folder    -- folder containing the telemetry pickle-file
            filename  -- telemetry data pickle-filename
            parameter -- parameter's name
            unit      -- unit of the timestamp (default: 'ms')
        Returns:
            telemetry -- telemetry data
        """
        timestamps, datapoints = _np.load(_Path(folder, filename), allow_pickle=True)[
            parameter
        ]
        if unit is None:
            timestamps = _pd.to_datetime(timestamps, unit="ms")
        else:
            timestamps = _pd.to_datetime(timestamps, unit=unit)
        return _pd.Series(datapoints, index=timestamps)

    @staticmethod
    def select_telemetry(
        telemetry: _pd.Series,
        duration: _timedelta | None = None,
        start: _datetime | None = None,
        end: _datetime | None = None,
    ) -> _pd.Series:
        """Select a period out of telemetry data.

        Keyword arguments:
            telemetry -- telemetry data
            duration  -- datetime timedelta with the duration of the selection,
                         only if no end is defined (default: 90 minutes)
            start     -- pandas timestamps with the start date of the selection.
                         (Default: first date of the telemetry data index)
            end       -- pandas timestamps with the end date of the selection
                         (Default: start date plus the duration)
        Returns:
           telemetry  -- telemetry data
        """
        if duration is None and end is None:
            duration = _timedelta(minutes=90)
        if start is None:
            start = telemetry.index.values[0]
        if end is None and duration is not None:
            end = start + duration
        return telemetry.copy()[start:end]

    @staticmethod
    def concat_telemetry(
        telemetry_1: _pd.Series, telemetry_2: _pd.Series
    ) -> _pd.Series:
        """Concat two pandas series with telemetry data and re-calculates the index.

        Keyword arguments:
            telemetry_1 -- telemetry data
            telemetry_2 -- telemetry data
        Returns:
            telemetry -- telemetry data (telemetry_1 concatenated with telemetry_2)
        """
        if telemetry_1.index.size <= 0:
            return telemetry_2.copy()
        if telemetry_2.index.size <= 0:
            return telemetry_1.copy()
        delta = _pd.Timedelta(value=1, unit="s")
        if telemetry_1.index.size == 1 and telemetry_2.index.size > 1:
            delta = telemetry_2.index[1] - telemetry_2.index[0]
        telemetry_concated: _pd.Series = _pd.Series([], dtype=_np.float64)
        telemetry_concated = _pd.concat([telemetry_1, telemetry_2], ignore_index=True)
        new_index = telemetry_1.index
        j = 1
        for _ in range(telemetry_1.index.size, telemetry_concated.index.size):
            if j >= telemetry_1.index.size:
                j = 1
            else:
                delta = telemetry_1.index[j] - telemetry_1.index[j - 1]
            new_index = new_index.append(_pd.DatetimeIndex([new_index[-1] + delta]))
            j += 1
        telemetry_concated.index = new_index
        return telemetry_concated

    @staticmethod
    def multiply_telemetry(telemetry: _pd.Series, times: int) -> _pd.Series:
        """Concat telemetry data several times, re-calculate the index,
           remove duplicates from index.

        Keyword arguments:
            telemetry -- telemetry data
            times     -- value, how many times the telemetry data is multiplied
        Returns:
            telemetry -- pandas series with the telemetry data
        """
        telemetry_multiplied = telemetry.copy()
        for _ in range(1, times):
            telemetry_multiplied = Telemetry.concat_telemetry(
                telemetry_multiplied, telemetry
            )
        return telemetry_multiplied
