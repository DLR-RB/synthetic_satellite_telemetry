# Synthetic Satellite Telemetry
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

"""Tests for synthetic satellite telemetry"""

import pickle
from datetime import datetime

# import pytest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from synthetic_satellite_telemetry.telemetry import Telemetry as sytm


def test_generate_telemetry():
    """generate one telemetry set with 10 elements"""
    tm_expected = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    tm_generated = sytm.generate_telemetry(signal=np.arange(0, 10), resolution=1)
    assert tm_generated.size == tm_expected.size


def test_generate_telemetry_start():
    """generate one telemetry set with 10 elements and start time"""
    tm_expected = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    tm_generated = sytm.generate_telemetry(
        signal=np.arange(0, 10), resolution=1, start=pd.Timestamp("2022-01-01")
    )
    assert pd.Series.equals(tm_generated, tm_expected)


def test_plot_telemetry(monkeypatch):
    """fake plotting"""
    monkeypatch.setattr(plt, "show", lambda: None)
    sytm.plot_telemetry(
        sytm.generate_telemetry(
            signal=np.arange(0, 10), resolution=1, start=pd.Timestamp("2022-01-01")
        )
    )


def test_plot_telemetry_points_labels(monkeypatch):
    """fake plotting"""
    monkeypatch.setattr(plt, "show", lambda: None)
    date = pd.Timestamp("2022-01-01")
    labels = pd.DataFrame(
        [
            {
                "anomaly_type": "white_noise",
                "start": date,
                "end": date,
                "parameter": {"TEST": 0},
                "random_seed": 1,
            },
            {
                "anomaly_type": "white_noise",
                "start": date,
                "end": None,
                "parameter": {"TEST": 0},
                "random_seed": 1,
            },
        ]
    )
    sytm.plot_telemetry(
        sytm.generate_telemetry(signal=np.arange(0, 10), resolution=1, start=date),
        labels=labels,
        show_points=True,
    )


def test_telemetry_to_csv(tmp_path):
    """write telemetry with labels to disk as csv and load it"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    labels = pd.DataFrame(
        {
            "anomaly_type": "TEST",
            "start": tm_generated.index[0],
            "end": tm_generated.index[1],
            "parameter": {"TEST": 0},
            "random_seed": 1,
        }
    )
    file_name = "test_telemetry_to_csv"
    sytm.telemetry_to_csv(
        telemetry=tm_generated,
        labels=labels,
        filename=file_name,
        folder=tmp_path,
        timestamp=False,
    )
    tm_loaded = pd.read_csv(
        Path(tmp_path.absolute().as_posix(), file_name + ".csv"),
        index_col=0,
        header=None,
    )
    labels_loaded = pd.read_csv(
        Path(tmp_path.absolute().as_posix(), file_name + "_labels.csv"), index_col=0
    )
    assert labels.anomaly_type.values == labels_loaded.anomaly_type.values
    assert labels.start.values[0] == pd.Timestamp(labels_loaded.start.values[0])
    assert labels.end.values[0] == pd.Timestamp(labels_loaded.end.values[0])
    assert labels.parameter.values == labels_loaded.parameter.values
    assert labels.random_seed.values == labels_loaded.random_seed.values
    assert all(
        written == loaded
        for written, loaded in zip(tm_generated.values, tm_loaded.values)
    )


def test_telemetry_from_csv(tmp_path):
    """write telemetry to disk as csv and load it"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    path = tmp_path.absolute().as_posix()
    file_name = "test_telemetry_from_csv.csv"
    tm_generated.to_csv(Path(tmp_path, file_name), header=None)
    tm_loaded = sytm.telemetry_from_csv(folder=path, filename=file_name)
    assert all(
        written == loaded
        for written, loaded in zip(tm_generated.values, tm_loaded.values)
    )
    assert all(
        written == loaded
        for written, loaded in zip(tm_generated.index, tm_loaded.index)
    )


def test_telemetry_from_csv_float(tmp_path):
    """write telemetry with float timestamps to disk as csv and load it"""
    tm_generated = pd.Series(
        np.arange(0.0, 10), index=np.arange(1640995200.0, 1640995210.0)
    )
    path = tmp_path.absolute().as_posix()
    file_name = "test_telemetry_from_csv.csv"
    tm_generated.to_csv(Path(tmp_path, file_name), header=None)
    tm_loaded = sytm.telemetry_from_csv(folder=path, filename=file_name)
    assert datetime.fromtimestamp(tm_generated.index[0]) == tm_loaded.index[0]
    assert datetime.fromtimestamp(tm_generated.index[-1]) == tm_loaded.index[-1]


def test_labels_from_csv(tmp_path):
    """write labels to disk as csv and load it"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    labels = pd.DataFrame(
        {
            "anomaly_type": "TEST",
            "start": tm_generated.index[0],
            "end": tm_generated.index[1],
            "parameter": {"TEST": 0},
            "random_seed": 1,
        }
    )
    path = tmp_path.absolute().as_posix()
    file_name = "test_labels_from_csv.csv"
    labels.to_csv(Path(tmp_path, file_name))
    labels_loaded = sytm.labels_from_csv(folder=path, filename=file_name)
    assert pd.Series.equals(labels, labels_loaded)


def test_labels_from_csv_float(tmp_path):
    """write labels with float timestamps to disk as csv and load it"""
    tm_generated = pd.Series(
        np.arange(0.0, 10), index=np.arange(1640995200.0, 1640995210.0)
    )
    labels = pd.DataFrame(
        {
            "anomaly_type": "TEST",
            "start": tm_generated.index[0],
            "end": tm_generated.index[1],
            "parameter": {"TEST": 0},
            "random_seed": 1,
        }
    )
    path = tmp_path.absolute().as_posix()
    file_name = "test_labels_from_csv.csv"
    labels.to_csv(Path(tmp_path, file_name))
    labels_loaded = sytm.labels_from_csv(folder=path, filename=file_name)
    assert (
        datetime.fromtimestamp(labels["start"].iloc[0])
        == labels_loaded["start"].iloc[0]
    )
    assert (
        datetime.fromtimestamp(labels["start"].iloc[-1])
        == labels_loaded["start"].iloc[-1]
    )


def test_telemetry_with_labels_from_csv(tmp_path):
    """write telemetry and labels to disk as csv and load it"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    labels = pd.DataFrame(
        {
            "anomaly_type": "TEST",
            "start": tm_generated.index[0],
            "end": tm_generated.index[1],
            "parameter": {"TEST": 0},
            "random_seed": 1,
        }
    )
    file_name = "test_telemetry_with_labels_from_csv.csv"
    file_name_tm_generated = Path(tmp_path, file_name)
    file_name_labels = Path(tmp_path, file_name[:-4] + "_labels.csv")
    tm_generated.to_csv(file_name_tm_generated, header=None)
    labels.to_csv(file_name_labels)
    tm_loaded, labels_loaded = sytm.telemetry_with_labels_from_csv(
        folder=tmp_path.absolute().as_posix(), filename=file_name
    )
    assert labels.anomaly_type.values == labels_loaded.anomaly_type.values
    assert labels.start.values[0] == pd.Timestamp(labels_loaded.start.values[0])
    assert labels.end.values[0] == pd.Timestamp(labels_loaded.end.values[0])
    assert labels.parameter.values == labels_loaded.parameter.values
    assert labels.random_seed.values == labels_loaded.random_seed.values
    assert all(
        written == loaded
        for written, loaded in zip(tm_generated.values, tm_loaded.values)
    )
    assert all(
        written == loaded
        for written, loaded in zip(tm_generated.index, tm_loaded.index)
    )


def test_telemetry_from_numpy(tmp_path):
    """write telemetry to disk as npy and load it"""
    tm_generated = np.array([(1640995200000, 0), (1640995230000, 1)])
    path = tmp_path.absolute().as_posix()
    file_name = "test_telemetry_from_numpy.npy"
    np.save(Path(tmp_path, file_name), tm_generated.T)
    tm_loaded = sytm.telemetry_from_numpy(folder=path, filename=file_name)
    assert pd.Timestamp(tm_generated[0][0], unit="ms") == tm_loaded.index[0]
    assert tm_generated[0][1] == tm_loaded.values[0]
    assert pd.Timestamp(tm_generated[1][0], unit="ms") == tm_loaded.index[1]
    assert tm_generated[1][1] == tm_loaded.values[1]


def test_telemetry_from_numpy_unit(tmp_path):
    """write telemetry with units to disk as npy and load it"""
    tm_generated = np.array([(1640995200000, 0), (1640995230000, 1)])
    path = tmp_path.absolute().as_posix()
    file_name = "test_telemetry_from_numpy.npy"
    np.save(Path(tmp_path, file_name), tm_generated.T)
    tm_loaded = sytm.telemetry_from_numpy(folder=path, filename=file_name, unit="ms")
    assert pd.Timestamp(tm_generated[0][0], unit="ms") == tm_loaded.index[0]
    assert tm_generated[0][1] == tm_loaded.values[0]
    assert pd.Timestamp(tm_generated[1][0], unit="ms") == tm_loaded.index[1]
    assert tm_generated[1][1] == tm_loaded.values[1]


def test_telemetry_from_pickle(tmp_path):
    """write telemetry to disk as pkl and load it"""
    tm_generated = {"parameter_1": [[1640995200000, 1640995230000], [0, 1]]}
    path = tmp_path.absolute().as_posix()
    file_name = "test_telemetry_from_pickle.pkl"
    with open(Path(path, file_name), "wb") as handle:
        pickle.dump(tm_generated, handle)
    tm_loaded = sytm.telemetry_from_pickle(
        folder=path, filename=file_name, parameter="parameter_1"
    )
    assert (
        pd.Timestamp(tm_generated["parameter_1"][0][0], unit="ms") == tm_loaded.index[0]
    )
    assert tm_generated["parameter_1"][1][0] == tm_loaded.values[0]
    assert (
        pd.Timestamp(tm_generated["parameter_1"][0][1], unit="ms") == tm_loaded.index[1]
    )
    assert tm_generated["parameter_1"][1][1] == tm_loaded.values[1]


def test_telemetry_from_pickle_unit(tmp_path):
    """write telemetry with units to disk as pkl and load it"""
    tm_generated = {"parameter_1": [[1640995200000, 1640995230000], [0, 1]]}
    path = tmp_path.absolute().as_posix()
    file_name = "test_telemetry_from_pickle.pkl"
    with open(Path(path, file_name), "wb") as handle:
        pickle.dump(tm_generated, handle)
    tm_loaded = sytm.telemetry_from_pickle(
        folder=path, filename=file_name, parameter="parameter_1", unit="ms"
    )
    assert (
        pd.Timestamp(tm_generated["parameter_1"][0][0], unit="ms") == tm_loaded.index[0]
    )
    assert tm_generated["parameter_1"][1][0] == tm_loaded.values[0]
    assert (
        pd.Timestamp(tm_generated["parameter_1"][0][1], unit="ms") == tm_loaded.index[1]
    )
    assert tm_generated["parameter_1"][1][1] == tm_loaded.values[1]


def test_select_telemetry():
    """select 3 seconds from a telemetry"""
    start_date = pd.Timestamp("2022-01-01 00:00:00")
    end_date = pd.Timestamp("2022-01-01 00:00:03")
    delta = pd.Timedelta(value=3, unit="s")
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    selected_by_duration = sytm.select_telemetry(telemetry=tm_generated, duration=delta)
    selected_by_start = sytm.select_telemetry(
        telemetry=tm_generated, start=start_date, end=end_date
    )
    assert selected_by_duration.size == 4
    assert selected_by_start.size == 4
    assert pd.Series.equals(selected_by_duration, selected_by_start)


def test_concat_telemetry():
    """concatenates two telemetry Series"""
    tm_1 = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    tm_2 = pd.Series(
        np.arange(10, 20),
        index=pd.date_range(start=pd.Timestamp("2022-01-02"), periods=10, freq="s"),
    )
    sytm.concat_telemetry(telemetry_1=tm_1, telemetry_2=tm_2)
    tm_1_2 = sytm.concat_telemetry(tm_1, tm_2)
    assert tm_1_2.size == tm_1.size + tm_2.size
    assert pd.Series.equals(tm_1_2[:10], tm_1)
    assert np.array_equal(tm_1_2[:10].values, tm_1.values)
    assert np.array_equal(tm_1_2[10:].values, tm_2.values)


def test_concat_telemetry_right_empty():
    """concatenates two telemetry Series, right one is empty"""
    tm_1 = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    tm_2 = pd.Series([], dtype="int64")
    sytm.concat_telemetry(telemetry_1=tm_1, telemetry_2=tm_2)
    tm_1_2 = sytm.concat_telemetry(tm_1, tm_2)
    assert tm_1_2.size == tm_1.size + tm_2.size
    assert pd.Series.equals(tm_1_2[:10], tm_1)
    assert np.array_equal(tm_1_2[10:].values, tm_2.values)


def test_concat_telemetry_left_empty():
    """concatenates two telemetry Series, left one is empty"""
    tm_1 = pd.Series([], dtype="int64")
    tm_2 = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-02"), periods=10, freq="s"),
    )
    sytm.concat_telemetry(telemetry_1=tm_1, telemetry_2=tm_2)
    tm_1_2 = sytm.concat_telemetry(tm_1, tm_2)
    assert tm_1_2.size == tm_1.size + tm_2.size
    assert pd.Series.equals(tm_1_2[:10], tm_2)
    assert np.array_equal(tm_1_2[10:].values, tm_1.values)


def test_concat_telemetry_left_size_one():
    """concatenates two telemetry Series, left one with size 1"""
    tm_1 = pd.Series([100], index=[pd.Timestamp("2022-01-01")])
    tm_2 = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-02"), periods=10, freq="s"),
    )
    sytm.concat_telemetry(telemetry_1=tm_1, telemetry_2=tm_2)
    tm_1_2 = sytm.concat_telemetry(tm_1, tm_2)
    assert tm_1_2.size == tm_1.size + tm_2.size
    assert tm_1_2.values[0] == tm_1.values[0]
    assert np.array_equal(tm_1_2[1:].values, tm_2.values)


def test_multiply_telemetry():
    """multiply a telemetry Series two times"""
    mtimes = 2
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    tm_two_times = sytm.multiply_telemetry(telemetry=tm_generated, times=mtimes)
    assert tm_generated.size * mtimes == tm_two_times.size
    assert np.array_equal(
        tm_generated.values, tm_two_times.values[: tm_generated.index.size]
    )
    assert np.array_equal(
        tm_generated.index.values, tm_two_times.index.values[: tm_generated.index.size]
    )
    assert np.array_equal(
        tm_generated.values, tm_two_times.values[tm_generated.index.size :]
    )
    assert np.array_equal(
        tm_generated.index, tm_two_times.index[: tm_generated.index.size]
    )
