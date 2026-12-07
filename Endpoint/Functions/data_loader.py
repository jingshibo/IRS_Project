"""Read ENDPOINT session JSON without filtering, averaging, or dropping sweeps."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import numpy as np


def _load_session(file_path: Path) -> dict:
    with file_path.open(encoding="utf-8-sig") as handle:
        document = json.load(handle)
    if not isinstance(document, dict):
        raise ValueError(f"{file_path.name}: expected a JSON object")

    try:
        patient_code = document["patient"]["patientCode"]
        sweeps = document["sweeps"]
        expected_points = document["measurement"]["pointsPerSweep"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"{file_path.name}: expected patient.patientCode, measurement.pointsPerSweep, and sweeps"
        ) from error
    if not isinstance(patient_code, str) or not patient_code.strip():
        raise ValueError(f"{file_path.name}: patientCode must be a nonempty string")
    if type(expected_points) is not int or expected_points < 1:
        raise ValueError(f"{file_path.name}: pointsPerSweep must be a positive integer")
    if not isinstance(sweeps, list) or not sweeps:
        raise ValueError(f"{file_path.name}: sweeps must be a nonempty list")
    if type(document.get("totalSweeps")) is not int or document["totalSweeps"] != len(sweeps):
        raise ValueError(f"{file_path.name}: totalSweeps does not match the actual sweep count")

    arrays = []
    indices = []
    timestamps = []
    sweep_metadata = []
    for position, sweep in enumerate(sweeps, start=1):
        context = f"{file_path.name}, sweep at position {position}"
        if not isinstance(sweep, dict):
            raise ValueError(f"{context}: expected a sweep object")
        index = sweep.get("sweepIndex")
        if type(index) is not int or index < 1:
            raise ValueError(f"{context}: sweepIndex must be a positive integer")
        values = sweep.get("dataPoints")
        if not isinstance(values, list) or len(values) != expected_points:
            raise ValueError(f"{context}: expected {expected_points} dataPoints")
        if any(type(value) not in (int, float) for value in values):
            raise ValueError(f"{context}: dataPoints must contain only numbers")
        array = np.asarray(values)
        if array.ndim != 1 or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError(f"{context}: dataPoints must be a finite numeric vector")
        try:
            # The exported strings can contain two spaces between date and time.
            timestamp = datetime.fromisoformat(" ".join(sweep["timestamp"].split()))
            if timestamp.tzinfo is not None:
                raise ValueError("timezone-aware timestamps are not supported")
            timestamps.append(np.datetime64(timestamp, "us"))
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            raise ValueError(f"{context}: invalid or unsupported timestamp") from error
        arrays.append(array)
        indices.append(index)
        # Preserve the original timestamp string and any additional sweep fields.
        sweep_metadata.append({key: value for key, value in sweep.items() if key != "dataPoints"})

    if len(set(indices)) != len(indices):
        raise ValueError(f"{file_path.name}: duplicate sweepIndex values")

    metadata = {key: value for key, value in document.items() if key != "sweeps"}
    measurement = metadata["measurement"]
    start = measurement.get("frequencyStartHz")
    end = measurement.get("frequencyEndHz")
    frequency_hz = None
    if start is not None and end is not None:
        if (
            type(start) not in (int, float) or type(end) not in (int, float)
            or not np.isfinite(start) or not np.isfinite(end) or end <= start
        ):
            raise ValueError(f"{file_path.name}: invalid frequency endpoints")
        # Derived axis: assumes uniform spacing and includes both supplied endpoints.
        frequency_hz = np.linspace(start, end, expected_points)

    return {
        "source_file": file_path,
        "metadata": metadata,
        "sweep_metadata": sweep_metadata,
        "sweep_indices": np.asarray(indices, dtype=np.int64),
        "timestamps": np.asarray(timestamps, dtype="datetime64[us]"),
        "frequency_hz": frequency_hz,
        "data": np.stack(arrays),
    }


def load_endpoint_folder(folder_path: str | Path) -> dict[str, dict]:
    """Load every .json file directly inside folder_path, keyed by full filename.

    raw_data[filename] contains:
        metadata: every original top-level field except sweeps, retaining nesting.
        sweep_metadata: original per-sweep fields except dataPoints, in file order.
        sweep_indices: integer IDs, shape [n_sweeps]; IDs need not be consecutive.
        timestamps: parsed datetime64 values, shape [n_sweeps], without a timezone.
        frequency_hz: uniform grid derived from the supplied endpoints, or None.
        data: numeric ndarray, shape [n_sweeps, pointsPerSweep], in file order.
        source_file: original JSON path.

    filename includes .json. Patient identity and recording date stay in metadata,
    so multiple recordings of the same patient remain separate entries.
    No repeats are inferred, and no padding or resampling is done.
    Invalid counts or readings raise an error identifying the file/sweep.
    """
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    files = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".json")
    if not files:
        raise FileNotFoundError(f"No JSON files found in: {folder}")

    output = {}
    for file_path in files:
        output[file_path.name] = _load_session(file_path)
    return output


def print_endpoint_summary(data: dict[str, dict]) -> None:
    """Print one compact row per session for console inspection."""
    print(f"{'Patient':<10} {'Date':<12} {'Study group':<26} {'Shape (sweeps, points)':<24} File")
    for filename, session in data.items():
        metadata = session["metadata"]
        patient_code = metadata["patient"]["patientCode"]
        date = metadata.get("sessionConditions", {}).get("recordingDate", "Unknown")
        group = metadata["patient"].get("studyGroup", "Unknown")
        print(f"{patient_code:<10} {date:<12} {group:<26} {str(session['data'].shape):<24} {filename}")
