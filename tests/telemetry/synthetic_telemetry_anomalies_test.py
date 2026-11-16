# Synthetic Satellite Telemetry
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

"""Tests for synthetic satellite telemetry anomalies"""

# import pytest

import numpy as np
import pandas as pd
from synthetic_satellite_telemetry.telemetry import Anomalies as syan


# class AnomaliesTest:
def test_generate_labels_dataframe():
    """generate an empty labels dataframe"""
    expected_labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    assert pd.DataFrame.equals(syan.generate_labels_dataframe(), expected_labels)


def test_add_points():
    """add points to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    point = [100]
    time_point = [0]
    tm_with_outlier = syan.add_points(
        telemetry=tm_generated, points=point, time_points=time_point
    )
    assert not pd.Series.equals(tm_generated, tm_with_outlier)
    assert np.array_equal(tm_with_outlier.iloc[time_point].values, point)


def test_add_points_random():
    """add points to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    points = [2, 3, 4]
    tm_with_points, labels_with_points = syan.add_points_random(
        tm_generated, points, None, None
    )
    assert not pd.DataFrame.equals(labels, labels_with_points)
    assert labels_with_points.index.size == 3
    assert not pd.DataFrame.equals(labels, labels_with_points)
    assert labels_with_points.loc[0].anomaly_type == "point"
    assert labels_with_points.loc[0].start in tm_generated.index
    assert labels_with_points.loc[0].end is None
    assert labels_with_points.loc[0].parameter == str({"points": 2})
    assert not pd.Series.equals(tm_generated, tm_with_points)
    assert (
        tm_with_points[labels_with_points.loc[0].start]
        != tm_generated[labels_with_points.loc[0].start]
    )


def test_add_outliers_random():
    """add outlier to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    outlier_factor = 100
    count = 1
    tm_with_outlier, labels_with_outlier = syan.add_outliers_random(
        tm_generated, outlier_factor, count, None, labels
    )
    assert not pd.DataFrame.equals(labels, labels_with_outlier)
    assert labels_with_outlier.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_outlier)
    assert labels_with_outlier.loc[0].anomaly_type == "outlier"
    assert labels_with_outlier.loc[0].start in tm_generated.index
    assert labels_with_outlier.loc[0].end is None
    assert labels_with_outlier.loc[0].parameter == str({"factor": outlier_factor})
    assert not pd.Series.equals(tm_generated, tm_with_outlier)
    assert (
        tm_with_outlier[labels_with_outlier.loc[0].start]
        != tm_generated[labels_with_outlier.loc[0].start]
    )


def test_add_gap():
    """add a gap to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    gap_start = tm_generated.index[1]
    gap_end = tm_generated.index[3]
    seed = 1
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_gap, labels_with_gap = syan.add_gap(
        telemetry=tm_generated, start=gap_start, end=gap_end, seed=seed, labels=None
    )
    assert not pd.DataFrame.equals(labels, labels_with_gap)
    assert labels_with_gap.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_gap)
    assert labels_with_gap.loc[0].anomaly_type == "gap"
    assert labels_with_gap.loc[0].start in tm_generated.index
    assert labels_with_gap.loc[0].end in tm_generated.index
    assert pd.isna(labels_with_gap.parameter.values)
    assert labels_with_gap.loc[0].random_seed == seed
    assert not pd.Series.equals(tm_generated, tm_with_gap)
    assert (
        tm_generated.index.size - tm_generated[gap_start:gap_end].index.size
        == tm_with_gap.index.size
    )


def test_add_gap_random():
    """add one gap to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    gap_duration = tm_generated.index[3] - tm_generated.index[1]
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_gap, labels_with_gap = syan.add_gaps_random(
        telemetry=tm_generated, duration=gap_duration, count=1, seed=None, labels=labels
    )
    assert not pd.DataFrame.equals(labels, labels_with_gap)
    assert labels_with_gap.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_gap)
    assert labels_with_gap.loc[0].anomaly_type == "gap"
    assert labels_with_gap.loc[0].start in tm_generated.index
    assert labels_with_gap.loc[0].end in tm_generated.index
    assert pd.isna(labels_with_gap.parameter.values)
    assert not pd.Series.equals(tm_generated, tm_with_gap)
    assert (
        tm_generated.index.size
        - tm_generated[
            labels_with_gap.loc[0].start : labels_with_gap.loc[0].end
        ].index.size
        == tm_with_gap.index.size
    )


def test_add_gaps_random():
    """add a gap to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    gap_duration = tm_generated.index[3] - tm_generated.index[1]
    gaps_count = 1
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_gap, labels_with_gap = syan.add_gaps_random(
        telemetry=tm_generated,
        duration=gap_duration,
        count=gaps_count,
        seed=None,
        labels=labels,
    )
    assert not pd.DataFrame.equals(labels, labels_with_gap)
    assert labels_with_gap.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_gap)
    assert labels_with_gap.loc[0].anomaly_type == "gap"
    assert labels_with_gap.loc[0].start in tm_generated.index
    assert labels_with_gap.loc[0].end in tm_generated.index
    assert pd.isna(labels_with_gap.parameter.values)
    assert not pd.Series.equals(tm_generated, tm_with_gap)
    assert (
        tm_generated.index.size
        - tm_generated[
            labels_with_gap.loc[0].start : labels_with_gap.loc[0].end
        ].index.size
        == tm_with_gap.index.size
    )


def test_add_white_noise():
    """add white noise to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_noise, labels_with_noise = syan.add_white_noise(
        telemetry=tm_generated, noise=None, seed=None, labels=None
    )
    assert not pd.DataFrame.equals(labels, labels_with_noise)
    assert labels_with_noise.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_noise)
    assert labels_with_noise.loc[0].anomaly_type == "white noise"
    assert labels_with_noise.loc[0].start == tm_generated.index[0]
    assert labels_with_noise.loc[0].end == tm_generated.index[-1]
    assert labels_with_noise.loc[0].parameter[:9] == str({"noise": 0})[:9]
    assert not pd.Series.equals(tm_generated, tm_with_noise)


def test_add_white_noise_random():
    """add white noise to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    noise_max = 0.9
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_noise, labels_with_noise = syan.add_white_noise_random(
        telemetry=tm_generated,
        noise_min=None,
        noise_max=noise_max,
        seed=None,
        labels=labels,
    )
    assert not pd.DataFrame.equals(labels, labels_with_noise)
    assert labels_with_noise.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_noise)
    assert labels_with_noise.loc[0].anomaly_type == "white noise"
    assert labels_with_noise.loc[0].start == tm_generated.index[0]
    assert labels_with_noise.loc[0].end == tm_generated.index[-1]
    assert labels_with_noise.loc[0].parameter[:9] == str({"noise": noise_max})[:9]
    assert not pd.Series.equals(tm_generated, tm_with_noise)


def test_add_white_noises_random():
    """add white noise to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    count = 1
    noise_min = 0.1
    noise_max = 0.9
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_noise, labels_with_noise = syan.add_white_noises_random(
        telemetry=tm_generated,
        count=count,
        noise_min=noise_min,
        noise_max=noise_max,
        seed=None,
        labels=labels,
    )
    assert not pd.DataFrame.equals(labels, labels_with_noise)
    assert labels_with_noise.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_noise)
    assert labels_with_noise.loc[0].anomaly_type == "white noise"
    assert labels_with_noise.loc[0].start in tm_generated.index
    assert labels_with_noise.loc[0].end in tm_generated.index
    assert labels_with_noise.loc[0].parameter[:9] == str({"noise": noise_min})[:9]
    assert not pd.Series.equals(tm_generated, tm_with_noise)


def test_trend():
    """add a trend to telemetry"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    slope = 0.01
    tm_with_trend = syan.trend(telemetry=tm_generated, slope=slope)
    assert not pd.Series.equals(tm_generated, tm_with_trend)
    assert tm_generated.index.size == tm_with_trend.index.size
    assert tm_generated.iloc[0] == tm_with_trend.iloc[0]
    assert (
        tm_generated.iloc[tm_generated.index.size // 2]
        < tm_with_trend.iloc[tm_generated.index.size // 2]
    )
    assert tm_generated.iloc[-1] < tm_with_trend.iloc[-1]


def test_add_trend():
    """add a trend to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    trend_start = tm_generated.index[1]
    trend_end = tm_generated.index[3]
    slope = 0.01
    seed = 1
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_trend, labels_with_trend = syan.add_trend(
        telemetry=tm_generated,
        start=trend_start,
        end=trend_end,
        slope=slope,
        seed=seed,
        labels=None,
    )
    assert not pd.DataFrame.equals(labels, labels_with_trend)
    assert labels_with_trend.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_trend)
    assert labels_with_trend.loc[0].anomaly_type == "trend"
    assert labels_with_trend.loc[0].start in tm_generated.index
    assert labels_with_trend.loc[0].end in tm_generated.index
    assert labels_with_trend.loc[0].parameter == str({"slope": slope})
    assert labels_with_trend.loc[0].random_seed == seed
    assert not pd.Series.equals(tm_generated, tm_with_trend)
    assert tm_generated.index.size == tm_with_trend.index.size
    assert tm_generated.iloc[0] == tm_with_trend.iloc[0]
    assert (
        tm_generated[labels_with_trend.loc[0].start]
        == tm_with_trend[labels_with_trend.loc[0].start]
    )
    assert (
        tm_generated[labels_with_trend.loc[0].end]
        < tm_with_trend[labels_with_trend.loc[0].end]
    )


def test_add_trends_random():
    """add a trend to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    trend_duration = tm_generated.index[3] - tm_generated.index[1]
    slope = 0.01
    trends_count = 1
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_trend, labels_with_trend = syan.add_trends_random(
        telemetry=tm_generated,
        duration=trend_duration,
        slope=slope,
        count=trends_count,
        seed=None,
        labels=labels,
    )
    assert not pd.DataFrame.equals(labels, labels_with_trend)
    assert labels_with_trend.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_trend)
    assert labels_with_trend.loc[0].anomaly_type == "trend"
    assert labels_with_trend.loc[0].start in tm_generated.index
    assert labels_with_trend.loc[0].end in tm_generated.index
    assert labels_with_trend.loc[0].parameter == str({"slope": slope})
    assert not pd.Series.equals(tm_generated, tm_with_trend)
    assert tm_generated.index.size == tm_with_trend.index.size
    assert tm_generated.iloc[0] == tm_with_trend.iloc[0]
    assert (
        tm_generated[labels_with_trend.loc[0].start]
        == tm_with_trend[labels_with_trend.loc[0].start]
    )
    assert (
        tm_generated[labels_with_trend.loc[0].end]
        < tm_with_trend[labels_with_trend.loc[0].end]
    )


def test_shift():
    """add a shift to telemetry"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    shift = 1.5
    tm_with_shift = syan.shift(telemetry=tm_generated, shift=shift)
    assert not pd.Series.equals(tm_generated, tm_with_shift)
    assert tm_generated.index.size == tm_with_shift.index.size
    assert tm_generated.iloc[0] < tm_with_shift.iloc[0]
    assert (
        tm_generated.iloc[tm_generated.index.size // 2]
        < tm_with_shift.iloc[tm_generated.index.size // 2]
    )
    assert tm_generated.iloc[-1] < tm_with_shift.iloc[-1]


def test_add_shift():
    """add a shift to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    shift = 1.5
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_shift, labels_with_shift = syan.add_shift(
        telemetry=tm_generated,
        start=None,
        end=None,
        shift=shift,
        seed=None,
        labels=None,
    )
    assert not pd.DataFrame.equals(labels, labels_with_shift)
    assert labels_with_shift.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_shift)
    assert labels_with_shift.loc[0].anomaly_type == "freq_shift"
    assert labels_with_shift.loc[0].parameter == str({"shift": shift})
    assert not pd.Series.equals(tm_generated, tm_with_shift)
    assert tm_generated.index.size == tm_with_shift.index.size
    assert (
        tm_generated[labels_with_shift.loc[0].start]
        < tm_with_shift[labels_with_shift.loc[0].start]
    )


def test_add_shifts_random():
    """add a shift to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    shift_duration = tm_generated.index[3] - tm_generated.index[1]
    shift = 1.5
    shifts_count = 1
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_shift, labels_with_shift = syan.add_shifts_random(
        telemetry=tm_generated,
        duration=shift_duration,
        shift=shift,
        count=shifts_count,
        seed=None,
        labels=labels,
    )
    assert not pd.DataFrame.equals(labels, labels_with_shift)
    assert labels_with_shift.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_shift)
    assert labels_with_shift.loc[0].anomaly_type == "freq_shift"
    assert labels_with_shift.loc[0].start in tm_generated.index
    assert labels_with_shift.loc[0].end in tm_generated.index
    assert labels_with_shift.loc[0].parameter == str({"shift": shift})
    assert not pd.Series.equals(tm_generated, tm_with_shift)
    assert tm_generated.index.size == tm_with_shift.index.size
    assert (
        tm_generated[labels_with_shift.loc[0].start]
        < tm_with_shift[labels_with_shift.loc[0].start]
    )
    assert (
        tm_generated[labels_with_shift.loc[0].end]
        < tm_with_shift[labels_with_shift.loc[0].end]
    )


def test_add_resolution_change():
    """add a resolution change to telemetry"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    res_start = tm_generated.index[1]
    res_end = tm_generated.index[8]
    res = 0.1
    seed = 1
    labels = None
    tm_with_res, labels_with_res = syan.add_resolution_change(
        telemetry=tm_generated,
        start=res_start,
        end=res_end,
        resolution=res,
        seed=seed,
        labels=labels,
    )
    assert not pd.DataFrame.equals(labels, labels_with_res)
    assert labels_with_res.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_res)
    assert labels_with_res.loc[0].anomaly_type == "resolution_change"
    assert labels_with_res.loc[0].start in tm_generated.index
    assert labels_with_res.loc[0].end in tm_generated.index
    assert labels_with_res.loc[0].parameter == str({"resolution": res})
    assert labels_with_res.loc[0].random_seed == seed
    assert not pd.Series.equals(tm_generated, tm_with_res)
    assert tm_generated.index.size < tm_with_res.index.size


def test_add_resolution_changes_random():
    """add a resolution change to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    res_duration = tm_generated.index[3] - tm_generated.index[1]
    res_count = 1
    res = 0.01
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_res, labels_with_res = syan.add_resolution_changes_random(
        telemetry=tm_generated,
        duration=res_duration,
        count=res_count,
        resolution=res,
        seed=None,
        labels=labels,
    )
    assert not pd.DataFrame.equals(labels, labels_with_res)
    assert labels_with_res.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_res)
    assert labels_with_res.loc[0].anomaly_type == "resolution_change"
    assert labels_with_res.loc[0].start in tm_generated.index
    assert labels_with_res.loc[0].end in tm_generated.index
    assert labels_with_res.loc[0].parameter == str({"resolution": res})
    assert not pd.Series.equals(tm_generated, tm_with_res)
    assert tm_generated.index.size < tm_with_res.index.size


def test_change_frequency():
    """add a frequency change to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    freq_factor = 2
    seed = 1
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_freq, labels_with_freq = syan.change_frequency(
        telemetry=tm_generated, factor=freq_factor, seed=seed, labels=labels
    )
    assert not pd.DataFrame.equals(labels, labels_with_freq)
    assert labels_with_freq.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_freq)
    assert labels_with_freq.loc[0].anomaly_type == "freq_change"
    assert labels_with_freq.loc[0].start in tm_generated.index
    assert labels_with_freq.loc[0].end in tm_generated.index
    assert labels_with_freq.loc[0].parameter == str({"factor": freq_factor})
    assert labels_with_freq.loc[0].random_seed == seed
    assert not pd.Series.equals(tm_generated, tm_with_freq)
    assert tm_generated.index.size < tm_with_freq.index.size


def test_add_frequency_change():
    """add a frequency change to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    freq_start = tm_generated.index[1]
    freq_end = tm_generated.index[3]
    freq_factor = 2
    seed = 1
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_freq, labels_with_freq = syan.add_frequency_change(
        telemetry=tm_generated,
        start=freq_start,
        end=freq_end,
        factor=freq_factor,
        seed=seed,
        labels=labels,
    )
    assert not pd.DataFrame.equals(labels, labels_with_freq)
    assert labels_with_freq.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_freq)
    assert labels_with_freq.loc[0].anomaly_type == "freq_change"
    assert labels_with_freq.loc[0].start in tm_generated.index
    assert labels_with_freq.loc[0].end in tm_generated.index
    assert labels_with_freq.loc[0].parameter == str({"factor": freq_factor})
    assert labels_with_freq.loc[0].random_seed == seed
    assert not pd.Series.equals(tm_generated, tm_with_freq)
    assert tm_generated.index.size < tm_with_freq.index.size


def test_add_frequency_changes_random():
    """add a frequency change to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    freq_duration = tm_generated.index[3] - tm_generated.index[1]
    freq_factor = 2
    freq_count = 1
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_freq, labels_with_freq = syan.add_frequency_changes_random(
        telemetry=tm_generated,
        duration=freq_duration,
        factor=freq_factor,
        count=freq_count,
        seed=None,
        labels=labels,
    )
    assert not pd.DataFrame.equals(labels, labels_with_freq)
    assert labels_with_freq.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_freq)
    assert labels_with_freq.loc[0].anomaly_type == "freq_change"
    assert labels_with_freq.loc[0].start in tm_generated.index
    assert labels_with_freq.loc[0].end in tm_generated.index
    assert labels_with_freq.loc[0].parameter == str({"factor": freq_factor})
    assert not pd.Series.equals(tm_generated, tm_with_freq)
    assert tm_generated.index.size < tm_with_freq.index.size


def test_amplification():
    """add a amplification to telemetry"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    amp_factor = 2
    tm_with_amp = syan.amplification(telemetry=tm_generated, factor=amp_factor)
    assert not pd.Series.equals(tm_generated, tm_with_amp)
    assert tm_generated.values[5] < tm_with_amp.values[5]
    assert tm_generated.values.std() < tm_with_amp.values.std()


def test_add_amplification():
    """add a amplification to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    amp_start = tm_generated.index[1]
    amp_end = tm_generated.index[3]
    amp_factor = 2
    seed = 1
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_amp, labels_with_amp = syan.add_amplification(
        telemetry=tm_generated,
        start=amp_start,
        end=amp_end,
        factor=amp_factor,
        seed=seed,
        labels=labels,
    )
    assert not pd.DataFrame.equals(labels, labels_with_amp)
    assert labels_with_amp.index.size == 1
    assert not pd.DataFrame.equals(labels, labels_with_amp)
    assert labels_with_amp.loc[0].anomaly_type == "amplification"
    assert labels_with_amp.loc[0].start in tm_generated.index
    assert labels_with_amp.loc[0].end in tm_generated.index
    assert labels_with_amp.loc[0].parameter == str({"factor": amp_factor})
    assert labels_with_amp.loc[0].random_seed == seed
    assert not pd.Series.equals(tm_generated, tm_with_amp)
    assert (
        tm_generated[labels_with_amp.loc[0].end]
        < tm_with_amp[labels_with_amp.loc[0].end]
    ), tm_with_amp
    assert tm_generated.values.std() < tm_with_amp.values.std()


def test_add_amplifications_random():
    """add an amplification to telemetry and write it to the labels"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    amp_duration = tm_generated.index[3] - tm_generated.index[1]
    amp_factor = 2
    amp_count = 1
    seed = 1
    labels = pd.DataFrame(
        columns=["anomaly_type", "start", "end", "parameter", "random_seed"]
    )
    tm_with_amp, labels_with_amp = syan.add_amplifications_random(
        telemetry=tm_generated,
        duration=amp_duration,
        factor=amp_factor,
        count=amp_count,
        seed=seed,
        labels=labels,
    )
    assert not pd.DataFrame.equals(labels, labels_with_amp)
    assert labels_with_amp.index.size == 1
    assert labels_with_amp.loc[0].anomaly_type == "amplification"
    assert labels_with_amp.loc[0].start in tm_generated.index
    assert labels_with_amp.loc[0].end in tm_generated.index
    assert labels_with_amp.loc[0].parameter == str({"factor": amp_factor})
    assert labels_with_amp.loc[0].random_seed == seed
    assert not pd.Series.equals(tm_generated, tm_with_amp)
    assert (
        tm_generated[labels_with_amp.loc[0].end]
        < tm_with_amp[labels_with_amp.loc[0].end]
    ), tm_with_amp
    assert tm_generated.values.std() < tm_with_amp.values.std()


def test_add_amplifications_random_no_seed():
    """add an amplification to telemetry and write it to new labels without random seed"""
    tm_generated = pd.Series(
        np.arange(0, 10),
        index=pd.date_range(start=pd.Timestamp("2022-01-01"), periods=10, freq="s"),
    )
    amp_duration = tm_generated.index[3] - tm_generated.index[1]
    amp_factor = 2
    amp_count = 1
    tm_with_amp, labels_with_amp = syan.add_amplifications_random(
        telemetry=tm_generated,
        duration=amp_duration,
        factor=amp_factor,
        count=amp_count,
        seed=None,
        labels=None,
    )
    assert labels_with_amp.index.size == 1
    assert labels_with_amp.loc[0].anomaly_type == "amplification"
    assert labels_with_amp.loc[0].start in tm_generated.index
    assert labels_with_amp.loc[0].end in tm_generated.index
    assert labels_with_amp.loc[0].parameter == str({"factor": amp_factor})
    assert not pd.Series.equals(tm_generated, tm_with_amp)
    assert (
        tm_generated[labels_with_amp.loc[0].end]
        < tm_with_amp[labels_with_amp.loc[0].end]
    ), tm_with_amp
    assert tm_generated.values.std() < tm_with_amp.values.std()
