"""Interactive plots of in-memory sessions; these functions do not save files."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def _plot_axis(session: dict) -> tuple[np.ndarray, str]:
    frequency = session["frequency_hz"]
    if frequency is not None:
        return frequency / 1e9, "Frequency (GHz; uniform grid from metadata)"
    return np.arange(1, session["data"].shape[1] + 1), "Sample number within sweep"


def _plot_y_label(sessions, *, mean: bool = False) -> str:
    units = {session.get("data_unit", "raw units") for session in sessions}
    if len(units) != 1:
        raise ValueError("Cannot compare raw readings and converted power on the same plot")
    unit = next(iter(units))
    quantity = "power" if unit == "dBm" else "recorded value"
    label = f"Mean {quantity}" if mean else quantity.capitalize()
    return f"{label} ({unit})"


def _sweep_positions(session: dict, sweep_indices, max_sweeps: int | None) -> list[int]:
    if sweep_indices is None:
        if max_sweeps is not None and (type(max_sweeps) is not int or max_sweeps < 1):
            raise ValueError("max_sweeps must be a positive integer or None")
        count = len(session["sweep_indices"])
        return list(range(count if max_sweeps is None else min(count, max_sweeps)))
    if isinstance(sweep_indices, (int, np.integer)):
        sweep_indices = [sweep_indices]
    lookup = {int(index): row for row, index in enumerate(session["sweep_indices"])}
    requested = list(sweep_indices)
    if not requested:
        raise ValueError("Select at least one sweep")
    missing = [index for index in requested if index not in lookup]
    if missing:
        raise ValueError(f"Sweep indices not found in {session['source_file'].name}: {missing}")
    return [lookup[index] for index in requested]


def _session_label(session: dict) -> str:
    metadata = session["metadata"]
    return " | ".join([
        metadata["patient"]["patientCode"],
        metadata.get("sessionConditions", {}).get("recordingDate", "Unknown date"),
        metadata.get("device", {}).get("deviceName", "Unknown device"),
    ])


def _sweep_range_positions(session: dict, sweep_range) -> np.ndarray:
    """Select stored sweep IDs inside an inclusive interval, preserving row order."""
    indices = session["sweep_indices"]
    if sweep_range is None:
        return np.arange(len(indices))
    if (
        not isinstance(sweep_range, (tuple, list)) or len(sweep_range) != 2
        or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) for value in sweep_range)
    ):
        raise ValueError("sweep_range must contain two integer sweep IDs, e.g. (1, 53)")
    start, end = sweep_range
    if start < 1 or end < start:
        raise ValueError("sweep_range must satisfy 1 <= start <= end")
    positions = np.flatnonzero((indices >= start) & (indices <= end))
    if positions.size == 0:
        raise ValueError(
            f"{session['source_file'].name}: no sweeps found in inclusive ID range {start}-{end}"
        )
    return positions


def plot_session_sweeps(
    session: dict,
    sweep_indices=None,
    *,
    max_sweeps: int | None = 10,
    ax=None,
    show: bool = True,
):
    """Overlay chosen actual sweep IDs; default to the first ten stored sweeps.

    Set max_sweeps=None to show all sweeps. Explicit sweep_indices take priority.
    Up to ten curves use timestamp legends. Larger selections use a color bar
    keyed to the actual sweep IDs, keeping the plot area readable.
    Return (fig, ax) so the console can further edit the figure.
    """
    positions = _sweep_positions(session, sweep_indices, max_sweeps)
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    else:
        fig = ax.figure
    x, xlabel = _plot_axis(session)
    use_legend = len(positions) <= 10
    if not use_legend:
        selected_indices = session["sweep_indices"][positions]
        norm = plt.Normalize(vmin=selected_indices.min(), vmax=selected_indices.max())
        cmap = plt.get_cmap("viridis")
    for row in positions:
        index = session["sweep_indices"][row]
        timestamp = np.datetime_as_string(session["timestamps"][row], unit="s").replace("T", " ")
        ax.plot(
            x, session["data"][row], linewidth=1, alpha=0.7,
            color=None if use_legend else cmap(norm(index)),
            label=f"Sweep {index} | {timestamp}" if use_legend else None,
        )
    ax.set(title=_session_label(session), xlabel=xlabel, ylabel=_plot_y_label([session]))
    ax.grid(alpha=0.25)
    if use_legend:
        ax.legend(fontsize="small")
    else:
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="Sweep index", pad=0.02)
    fig.tight_layout()
    if show:
        plt.show(block=False)
    return fig, ax


def plot_session_comparison(sessions, *, sweep_index: int = 1, show: bool = True):
    """Overlay one actual sweep ID from each supplied session on a single plot."""
    sessions = list(sessions)
    if not sessions:
        raise ValueError("Select at least one session")
    # Validate selections and axes before opening the figure.
    positions = [_sweep_positions(session, [sweep_index], None)[0] for session in sessions]
    axes = [_plot_axis(session) for session in sessions]
    if len({xlabel for _, xlabel in axes}) != 1:
        raise ValueError("Cannot compare frequency axes and sample-number axes on one plot")
    ylabel = _plot_y_label(sessions)
    fig, ax = plt.subplots(figsize=(12, 6))
    for session, row, (x, _) in zip(sessions, positions, axes):
        ax.plot(x, session["data"][row], linewidth=1, alpha=0.8, label=_session_label(session))
    ax.set(title=f"Sweep {sweep_index}: session comparison", xlabel=axes[0][1], ylabel=ylabel)
    ax.grid(alpha=0.25)
    ax.legend(fontsize="small")
    fig.tight_layout()
    if show:
        plt.show(block=False)
    return fig, ax


def plot_session_mean_comparison(
    sessions, *, sweep_range=None, show_std: bool = True, show: bool = True,
):
    """Overlay session mean curves with optional mean +/- one SD shading.

    A session's [n_sweeps, n_points] array is averaged along axis 0, producing
    one [n_points] curve. Each session uses its own frequency/sample axis and
    sweep count. sweep_range=(start, end) selects existing sweep IDs in that
    inclusive interval, not zero-based row positions. None selects all sweeps.
    Missing IDs are not filled; a session with no sweeps in the range raises
    an error. Legend counts show how many sweeps actually contribute.
    Shading uses the population SD across selected sweeps (axis=0, ddof=0),
    so a single-sweep session has a zero-width band. Set show_std=False for
    mean curves alone. Original measurement arrays are unchanged.
    """
    sessions = list(sessions)
    if not sessions:
        raise ValueError("Select at least one session")
    axes = [_plot_axis(session) for session in sessions]
    if len({xlabel for _, xlabel in axes}) != 1:
        raise ValueError("Cannot compare frequency axes and sample-number axes on one plot")
    ylabel = _plot_y_label(sessions, mean=True)
    selections = [_sweep_range_positions(session, sweep_range) for session in sessions]
    range_label = f" (IDs {sweep_range[0]}-{sweep_range[1]})" if sweep_range is not None else ""
    fig, ax = plt.subplots(figsize=(12, 6))
    for session, (x, _), positions in zip(sessions, axes, selections):
        values = session["data"][positions]
        mean = values.mean(axis=0)
        line, = ax.plot(
            x, mean, linewidth=1.5,
            label=f"{_session_label(session)} | mean of {values.shape[0]} sweeps{range_label}",
        )
        if show_std:
            std = values.std(axis=0, ddof=0)
            ax.fill_between(
                x, mean - std, mean + std,
                color=line.get_color(), alpha=0.2, linewidth=0,
            )
    ax.set(
        title=(
            "Mean across all sweeps: session comparison" if sweep_range is None
            else f"Mean across sweep IDs {sweep_range[0]}-{sweep_range[1]}: session comparison"
        ) + (" (shading: +/- 1 SD)" if show_std else ""),
        xlabel=axes[0][1], ylabel=ylabel,
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize="small")
    fig.tight_layout()
    if show:
        plt.show(block=False)
    return fig, ax


def plot_sensor_day_comparison(
    raw_data: dict,
    device_name: str,
    *,
    recording_dates=None,
    sweep_range=None,
    show_std: bool = True,
    show: bool = True,
):
    """Compare one sensor's session mean curves across recording dates.

    Pass the filename-keyed dictionary returned by load_endpoint_folder.
    device_name matches the complete metadata deviceName, ignoring case.
    recording_dates can be None (all dates), one YYYY-MM-DD string, or a list.
    Sessions are ordered by metadata recordingDate, then filename; multiple
    sessions on the same day remain separate curves with patient/date labels.
    Each curve averages its session's sweeps, with optional +/- one SD.
    sweep_range=(start, end) restricts both mean and SD to existing sweep IDs
    in that inclusive range. None selects all sweeps.
    """
    if not isinstance(device_name, str) or not device_name.strip():
        raise ValueError("device_name must be a nonempty sensor name")
    sensor_name = device_name.strip().casefold()
    dates = None
    if recording_dates is not None:
        dates = {recording_dates} if isinstance(recording_dates, str) else set(recording_dates)

    selected = []
    for session in raw_data.values():
        metadata = session["metadata"]
        sensor = metadata.get("device", {}).get("deviceName", "")
        date = metadata.get("sessionConditions", {}).get("recordingDate", "")
        if sensor.casefold() == sensor_name and (dates is None or date in dates):
            selected.append(session)
    if not selected:
        available = sorted({
            session["metadata"].get("device", {}).get("deviceName", "Unknown")
            for session in raw_data.values()
        })
        raise ValueError(
            f"No sessions found for sensor {device_name!r}"
            + (f" on dates {sorted(dates)}" if dates is not None else "")
            + f". Available sensors: {available}"
        )
    selected.sort(key=lambda session: (
        session["metadata"].get("sessionConditions", {}).get("recordingDate", ""),
        session["source_file"].name,
    ))
    fig, ax = plot_session_mean_comparison(selected, sweep_range=sweep_range, show_std=show_std, show=False)
    sensor = selected[0]["metadata"]["device"]["deviceName"]
    range_label = f" (sweep IDs {sweep_range[0]}-{sweep_range[1]})" if sweep_range is not None else ""
    ax.set_title(f"{sensor}: session means by recording day{range_label}" + (" (shading: +/- 1 SD)" if show_std else ""))
    fig.tight_layout()
    if show:
        plt.show(block=False)
    return fig, ax
