"""Voltage calibration and explicit ADC-to-dBm conversion for session data."""

from copy import deepcopy

import numpy as np


# Approximate 2 GHz calibration supplied in Endpoint/test.py.
POWER_DBM = np.array([-16, -12, -8, -4, 0, 4, 8, 12])
VOLTAGE_MV = np.array([340, 450, 565, 675, 790, 1000, 1370, 1880])


def voltage_to_power(voltage):
    """Convert mV to dBm using the supplied log-voltage interpolation.

    Nonpositive/nonfinite voltages and values outside 340-1880 mV return NaN.
    This is the approximate 2 GHz calibration, applied at every frequency point.
    """
    voltage = np.asarray(voltage, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.interp(
            np.log10(voltage), np.log10(VOLTAGE_MV), POWER_DBM,
            left=np.nan, right=np.nan,
        )


def convert_endpoint_to_power(raw_data: dict, *, adc_to_mv) -> dict:
    """Return filename-keyed sessions with each ADC reading converted to dBm.

    adc_to_mv must be a callable implementing the device's actual ADC-to-mV
    formula and preserving the input array shape. No ADC scale is assumed.
    Original readings and metadata are unchanged. Converted sessions are marked
    data_unit='dBm' so the plotting functions label them correctly. Conversion
    precedes averaging: plots show the mean and SD of the individual dBm readings.
    Out-of-calibration values remain NaN and propagate as gaps in mean/SD plots.
    """
    if not callable(adc_to_mv):
        raise ValueError("Provide an adc_to_mv callable using the device's ADC conversion")
    converted = {}
    for filename, session in raw_data.items():
        if session.get("data_unit", "raw units") not in ("raw units", "ADC counts"):
            raise ValueError(f"{filename}: expected raw ADC readings, not {session['data_unit']}")
        voltage_mv = np.asarray(adc_to_mv(session["data"]), dtype=float)
        if voltage_mv.shape != session["data"].shape:
            raise ValueError(f"{filename}: adc_to_mv must preserve the measurement array shape")
        result = deepcopy({key: value for key, value in session.items() if key != "data"})
        result["data"] = voltage_to_power(voltage_mv)
        result["data_unit"] = "dBm"
        converted[filename] = result
    return converted
