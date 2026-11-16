# Synthetic Satellite Telemetry
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

__author__ = "Clemens Schefels"
__email__ = "clemens.schefels@dlr.de"
__copyright__ = "Copyright 2022, Deutsches Zentrum fuer Luft- und Raumfahrt e.V. (DLR)"

from synthetic_satellite_telemetry.signals.synthetic_signals import SignalGenerators
from synthetic_satellite_telemetry.signals.synthetic_signals_anomalies import (
    AnomalyGenerators,
)
from synthetic_satellite_telemetry.signals.synthetic_signals_utilities import Utilities

# TG: die meisten der gelisteten Bezeichner sind hier nicht vorhanden/importiert -> unresolved
# und werden von meinem PyCharm rot geflaggt
# Use __all__ to let type checkers know what is part of the public API.
__all__ = [
    # AnomalyGenerators
    "AnomalyGenerators",
    # SignalGenerators
    "SignalGenerators",
    # Utilities
    "Utilities",
    "binary_signal",  # unresolved
    "combiner",  # unresolved
    "config_change_random",  # unresolved
    "cosine_signal",  # unresolved
    # "function_to_signal",
    "flat_signal",  # unresolved
    "gap_random",  # unresolved
    "generate_signal",  # unresolved
    "ischangeable",  # unresolved
    "modes_changes",  # unresolved
    "modes_changes_random",  # unresolved
    "multiplied_signal",  # unresolved
    "outlier_random",  # unresolved
    "ramp_signal",  # unresolved
    "settings",  # unresolved
    "shift_random",  # unresolved
    "sine_signal",  # unresolved
    "square_signal",  # unresolved
    "step_signal",  # unresolved
    "steps_signal",  # unresolved
    "steps_signal_random",  # unresolved
    "trend",  # unresolved
    "triangle_signal",  # unresolved
    "white_noise_random",  # unresolved
]
