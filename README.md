# Library for Synthetic Satellite Telemetry

## Overview

The library facilitates the generation of synthetic satellite telemetry datasets including labeled anomalies.

It provides various signal generators for synthetic telemetry data and different kinds of anomalies:

* Signal-Types:  flat, sine, cosine, square, triangle, step, modes, modes_random, ramp, real, combined
* Anomaly-Types: outliers, gaps, white-noise, trends, signal-shifts, sampling-rate-changes, frequency-changes,
  signal-amplifications

First, a signal has to be generated, i.e., the plain data points without any time information.
This is done by Python Generators provided by the synthetic_signal module.
To the signal, time information can be added by the synthetic_telemetry module which results in telemetry data.

Different types of anomalies can be added: during the signal generation (e.g., for stream data)
and during the telemetry generation including labels (e.g., for ML tasks).

## Quick Start

The library is explained more detailed by examples in the
[tutorial](tutorials/synthetic_satellite_telemetry.ipynb) Jupyter notebook.

### Synthetic Signal

#### Generate Sine Signal

```python-repl
>>> import synthetic_satellite_telemetry.signals as sysi

>>> signal_settings = sysi.Utilities.settings(
>>>     signal_type="sine",  # signal types: flat, sine, cosine, square, triangle, step, modes, modes_random, ramp, real
>>>     frequency=0.5,         # amount of full cycles of the wave/time period of one wave
>>>     amplitude=1,          # amplitude of the signal
>>>     points=5,             # amount of data points
>>>     resolution=30,        # signal's sampling rate
>>> )

>>> param_sine = sysi.Utilities.generate_signal(**signal_settings) 
>>> param_sine
array([ 0.        ,  0.65028784, -0.98803162,  0.85090352, -0.30481062])
```

#### Build Signal Generator (e.g., Sine)

```python-repl
>>> sg_sine = sysi.SignalGenerators.sine_signal(
>>>      frequency=signal_settings["frequency"],
>>>      amplitude=signal_settings["amplitude"],
>>>      resolution=signal_settings["resolution"]
>>> )
```

#### Build Anomalies Generator (e.g., Outlier)

```python-repl
>>> ag_sine_outlier = sysi.AnomalyGenerators.outlier_random(
>>>      data_generator=sg_sine,
>>>      std=2,
>>>      likelihood=300,
>>>      seed=2
>>> )
```

### Synthetic Telemetry

#### Generate Sine Telemetry

```python-repl
>>> import synthetic_satellite_telemetry.telemetry as sytm

>>> tm_sine = sytm.Telemetry.generate_telemetry(
>>>      signal=sysi.Utilities.generate_signal(**signal_settings),
>>>      resolution=signal_settings["resolution"]
>>> )
>>> tm_sine
2026-11-16 15:21:40.303632    0.000000
2026-11-16 15:22:10.303632    0.650288
2026-11-16 15:22:40.303632   -0.988032
2026-11-16 15:23:10.303632    0.850904
2026-11-16 15:23:40.303632   -0.304811
Freq: 30s, dtype: float64
```

#### Add Anomalies (e.g., Outlier)

```python-repl
>>> tm_sine_outliers, labels_sine_outliers = sytm.Anomalies.add_outliers_random(
>>>      telemetry=tm_sine,
>>>      factor=2,
>>>      count=3
>>> )
>>> tm_sine_outliers
2026-11-16 15:21:40.303632    2.107225
2026-11-16 15:22:10.303632   -1.892165
2026-11-16 15:22:40.303632    2.505955
2026-11-16 15:23:10.303632    0.850904
2026-11-16 15:23:40.303632   -0.304811
Freq: 30s, dtype: float64
>>> labels_outliers
  anomaly_type                      start      parameter  random_seed   end
0      outlier 2026-11-16 15:22:40.303632  {'factor': 2}   1794839127  None
1      outlier 2026-11-16 15:22:10.303632  {'factor': 2}   1794839127  None
2      outlier 2026-11-16 15:21:40.303632  {'factor': 2}   1794839127  None
```

## Contributing

Contributions to this project are welcome. You may open issues, fix or expand documentation, provide new functionality or create more and better tests. If you have a minor contribution you can open a pull request right away. For any major contribution please open an issue first or discuss with the repository maintainer. Please also note that you need to fill out and sign a [contributor license agreement](Individual_Contributor_Agreement.pdf)

## Copyright and license

### Copyright

Copyright 2023 DLR - Deutsches Zentrum für Luft- und Raumfahrt e.V.   
This product was developed at DLR - GSOC (German Space Operations Center at the German Aerospace Center DLR, https://www.dlr.de/).

### License

The library Synthetic Satellite Telemetry is licensed under the [GNU Lesser General Public License, Version 3](LICENSES/LGPL-3.0-or-later.txt).

## Literature
 - ***Synthetic Satellite Telemetry Data for Machine Learning***,   
   Clemens Schefels, Leonard Schlag, and Kathrin Helmsauer,   
   In: CEAS Space Journal (An Official Journal of the Council of European Aerospace Societies),   
   2025,   
   [https://doi.org/10.1007/s12567-024-00589-1](https://doi.org/10.1007/s12567-024-00589-1) | [bibtex](synthetic_satellite_telemetry_data_for_machine_learning-ceas.bib)   
 - ***Embedded Spacecraft Fault Detection***   
   Austin Phillips,   
   Master thesis at Electrical Engineering, Mathematics and Computer Science, Delft University of Technology (TU Delft),   
   2026,   
   [https://resolver.tudelft.nl/uuid:0c433bee-4571-4302-8a9d-674b8b143b06](https://resolver.tudelft.nl/uuid:0c433bee-4571-4302-8a9d-674b8b143b06) | [bibtex](embedded_spacecraft_fault_detection-masterthesis.bib)   
