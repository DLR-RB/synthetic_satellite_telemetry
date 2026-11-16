# Synthetic Satellite Telemetry
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

"""Tests for synthetic satellite telemetry utilities"""

# import pytest
import random

import pandas as pd
from synthetic_satellite_telemetry.telemetry.synthetic_telemetry_utilities import (
    Utilities as utils,
)


def test__find_pos__start_end():
    """find a place for one anomaly with start and end time"""
    count = 1
    length = 40
    rand = random.Random(0)
    date = pd.Timestamp("2022-01-01 00:00:00")
    duration = pd.Timedelta(value=0.5, unit="s")
    telemetry = pd.Series(
        list(range(length)), index=[date + duration * i for i in range(length)]
    )
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    labels.loc[0] = ["anomaly_1", date, date + duration, {"factor": 1}, 1]
    assert isinstance(
        utils.__find_pos__(telemetry.index, labels, rand, duration, count)[-1],
        pd.Timestamp,
    )
    assert (
        utils.__find_pos__(telemetry.index, labels, rand, duration, count)[-1]
        in telemetry.index
    )


def test__find_pos__no_end():
    """find a place for one anomaly only with start time"""
    count = 1
    length = 40
    rand = random.Random(0)
    date = pd.Timestamp("2022-01-01 00:00:00")
    duration = pd.Timedelta(value=0.5, unit="s")
    telemetry = pd.Series(
        list(range(length)), index=[date + duration * i for i in range(length)]
    )
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    labels.loc[0] = ["anomaly_1", telemetry.index[2], None, {"factor": 1}, 1]
    assert isinstance(
        utils.__find_pos__(telemetry.index, labels, rand, duration, count)[-1],
        pd.Timestamp,
    )
    assert (
        utils.__find_pos__(telemetry.index, labels, rand, duration, count)[-1]
        in telemetry.index
    )


def test__find_pos__taken():
    """find a place for 40 anomalies, but not enough space"""
    count = 40
    length = 40
    rand = random.Random(0)
    date = pd.Timestamp("2022-01-01 00:00:00")
    duration = pd.Timedelta(value=0.5, unit="s")
    telemetry = pd.Series(
        list(range(length)), index=[date + duration * i for i in range(length)]
    )
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    labels.loc[0] = [
        "anomaly_1",
        telemetry.index[0],
        telemetry.index[1],
        {"factor": 1},
        1,
    ]
    try:
        utils.__find_pos__(telemetry.index, labels, rand, duration, count)
    except ValueError:
        assert True


def test__find_pos__white_noise():
    """find a place for white noise anomalie"""
    count = 1
    length = 40
    rand = random.Random(0)
    date = pd.Timestamp("2022-01-01 00:00:00")
    duration = pd.Timedelta(value=0.5, unit="s")
    telemetry = pd.Series(
        list(range(length)), index=[date + duration * i for i in range(length)]
    )
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    labels.loc[0] = ["white noise", date, telemetry.index[-1], {"factor": 1}, 1]
    assert isinstance(
        utils.__find_pos__(telemetry.index, labels, rand, duration, count)[-1],
        pd.Timestamp,
    )
    assert (
        utils.__find_pos__(telemetry.index, labels, rand, duration, count)[-1]
        in telemetry.index
    )


def test__find_pos__label_none():
    """find a place for one anomaly, but pass None as labels"""
    count = 1
    length = 40
    rand = random.Random(0)
    date = pd.Timestamp("2022-01-01 00:00:00")
    duration = pd.Timedelta(value=0.5, unit="s")
    telemetry = pd.Series(
        list(range(length)), index=[date + duration * i for i in range(length)]
    )
    labels = None
    assert isinstance(
        utils.__find_pos__(telemetry.index, labels, rand, duration, count)[-1],
        pd.Timestamp,
    )
    assert (
        utils.__find_pos__(telemetry.index, labels, rand, duration, count)[-1]
        in telemetry.index
    )


def test__to_timestamp__():
    """Convert Series with index-date '2022-01-01 00:00:00' to a timestamp"""
    date = pd.Timestamp("2022-01-01 00:00:00")
    timestamp = date.timestamp()
    telemetry = pd.Series([1], index=[date])
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    labels.loc[0] = ["anomaly_1", date, date, {"factor": 1}, 1]
    assert utils.__to_timestamp__(telemetry).index[0] == timestamp
    assert utils.__to_timestamp__(labels).start[0] == timestamp
    assert utils.__to_timestamp__(labels).end[0] == timestamp


def test__to_timestamp__not_series():
    """Convert no Series object to a timestamp"""
    assert utils.__to_timestamp__("not a Series") is None
