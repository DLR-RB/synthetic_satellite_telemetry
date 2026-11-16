# Synthetic Satellite Telemetry
# SPDX-License-Identifier: LGPL-3.0-or-later
# SPDX-FileCopyrightText: 2022 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.

__author__ = "Clemens Schefels"
__email__ = "clemens.schefels@dlr.de"
__copyright__ = "Copyright 2022, Deutsches Zentrum fuer Luft- und Raumfahrt e.V. (DLR)"

from synthetic_satellite_telemetry.telemetry.synthetic_telemetry import Telemetry
from synthetic_satellite_telemetry.telemetry.synthetic_telemetry_anomalies import (
    Anomalies,
)
from synthetic_satellite_telemetry.telemetry.synthetic_telemetry_utilities import (
    Utilities,
)

# TG: die meisten der gelisteten Bezeichner sind hier nicht vorhanden/importiert -> unresolved
# und werden von meinem PyCharm rot geflaggt

# Use __all__ to let type checkers know what is part of the public API.
__all__ = [
    "Anomalies",
    "Telemetry",
    "Utilities",
    "add_amplification",  # unresolved
    "add_amplifications_random",  # unresolved
    "add_frequency_change",  # unresolved
    "add_frequency_changes_random",  # unresolved
    "add_gap",  # unresolved
    "add_gaps_random",  # unresolved
    "add_outliers_random",  # unresolved
    "add_points",  # unresolved
    "add_points_random",  # unresolved
    "concat_telemetry",  # unresolved
    "generate_telemetry",  # unresolved
    "labels_from_csv",  # unresolved
    "multiply_telemetry",  # unresolved
    "plot_telemetry",  # unresolved
    "select_telemetry",  # unresolved
    "telemetry_from_csv",  # unresolved
    "telemetry_from_numpy",  # unresolved
    "telemetry_from_pickle",  # unresolved
]
