# Synthetic Satellite Telemetry Data
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

"""Provides Utils for the Synthetic Telemetry Data module"""

__author__ = "Clemens Schefels"
__email__ = "clemens.schefels@dlr.de"
__copyright__ = "Copyright 2022, Deutsches Zentrum fuer Luft- und Raumfahrt e.V. (DLR)"

import random
from typing import Any

import pandas as pd


# UTILITIES
class Utilities:
    """Provides Utils for the Synthetic Telemetry Data module"""

    @staticmethod
    def __find_pos__(
        # telemetry_index: pd.DatetimeIndex,
        telemetry_index: pd.Index[Any],
        labels: pd.DataFrame | None,
        rand: random.Random,
        duration: pd.Timedelta,
        count: int,
    ) -> list[pd.Timestamp]:
        """Search for a free space for anomalies

        Keyword arguments:
            telemetry_index -- index of telemetry data
            labels          -- anomalies' labels (anomalies in the telemetry data)
            rand            -- random number generator
            duration        -- duration of the anomaly to be placed
            count           -- number of anomalies to be placed
        Returns:
            position        -- position as timestamps for the anomalies
        """
        exclude_dates = []
        if labels is not None and labels.index.size > 0:
            for label in labels.iterrows():
                if (
                    isinstance(label[1].end, pd.Timestamp)
                    and label[1].anomaly_type not in ["white noise", "gap"]
                    # and label[1].start in telemetry_index
                    and label[1].start <= telemetry_index[-1] - duration
                    # and label[1].end in telemetry_index
                    and label[1].end <= telemetry_index[-1] - duration
                ):
                    exclude_dates += telemetry_index[
                        telemetry_index.get_loc(
                            label[1].start
                        ) : telemetry_index.get_loc(label[1].end)
                    ].to_list()
                elif (
                    label[1].end is None
                    # and label[1].start in telemetry_index
                    and label[1].start <= telemetry_index[-1] - duration
                ):
                    exclude_dates += [label[1].start]
        # get datetimeindex with the timestamps of all anomalies
        end_dates = pd.Series(
            [
                i if i <= telemetry_index[-1] else None
                for i in (telemetry_index.values + duration)
            ],
            index=telemetry_index,
        ).dropna()
        end_dates = end_dates.drop(exclude_dates)
        pos_free = []
        for _ in range(count):
            if end_dates.size > 0:
                pos_free.append(
                    end_dates.index[rand.randint(0, end_dates.index.size - 1)]
                )
                end_dates = end_dates.drop(
                    end_dates[pos_free[-1] : end_dates[pos_free[-1]]].index
                )
            else:
                raise ValueError(
                    "Not enough space left - too many anomalies or too long anomaly"
                )
        return pos_free

    @staticmethod
    def __to_timestamp__(
        data: pd.Series | pd.DataFrame,
    ) -> pd.Series | pd.DataFrame | None:
        """Converts dates of telemetry or anomalies data to timestamps

        Keyword arguments:
            data                -- telemetry/anomalies data
        Returns:
            telemetry/anomalies -- telemetry/anomalies data
        """
        if isinstance(data, pd.Series):
            telemetry = data.copy()
            telemetry.index = pd.Index([ix.timestamp() for ix in telemetry.index])
            return telemetry
        if isinstance(data, pd.DataFrame):
            anomalies = data.copy()
            anomalies["start"] = [start.timestamp() for start in anomalies.start]
            anomalies["end"] = [end.timestamp() for end in anomalies.end]
            return anomalies
        return None
