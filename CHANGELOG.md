# Synthetic Satellite Telemetry - Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - unreleased

- First version publicly available on GitHub

## [0.0.1] - 2023-12-01

### Features

- Signal-Types: flat, sine, cosine, square, triangle, step, steps, steps_random, binary, modes, modes_random, ramp, real, combined
- Anomaly-Types: outliers, gaps, white-noise, trends, signal-shifts, resolution changes, frequency changes, signal amplifications

### Fixes

- Utils: find pos: fix putting an anomaly always at start of the time series
