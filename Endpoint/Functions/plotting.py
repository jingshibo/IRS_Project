"""Interactive plots of in-memory sessions; these functions do not save files."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def _plot_axis(session: dict) -> tuple[np.ndarray, str]:
    frequency = session["frequency_hz"]
    if frequency is not None:
        return frequency / 1e9, "Frequency (GHz; uniform grid from metadata)"
    return np.arange(1, session["data"].shape[1] + 1), "Sample number within sweep"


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
    ax.set(title=_session_label(session), xlabel=xlabel, ylabel="Recorded value (raw units)")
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
    fig, ax = plt.subplots(figsize=(12, 6))
    for session, row, (x, _) in zip(sessions, positions, axes):
        ax.plot(x, session["data"][row], linewidth=1, alpha=0.8, label=_session_label(session))
    ax.set(title=f"Sweep {sweep_index}: session comparison", xlabel=axes[0][1], ylabel="Recorded value (raw units)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize="small")
    fig.tight_layout()
    if show:
        plt.show(block=False)
    return fig, ax


def plot_session_mean_comparison(sessions, *, show_std: bool = True, show: bool = True):
    """Overlay session mean curves with optional mean +/- one SD shading.

    A session's [n_sweeps, n_points] array is averaged along axis 0, producing
    one [n_points] curve. Each session uses its own frequency/sample axis and
    sweep count. Shading uses the population SD across sweeps (axis=0, ddof=0),
    so a single-sweep session has a zero-width band. Set show_std=False for
    mean curves alone. Original measurement arrays are unchanged.
    """
    sessions = list(sessions)
    if not sessions:
        raise ValueError("Select at least one session")
    axes = [_plot_axis(session) for session in sessions]
    if len({xlabel for _, xlabel in axes}) != 1:
        raise ValueError("Cannot compare frequency axes and sample-number axes on one plot")
    fig, ax = plt.subplots(figsize=(12, 6))
    for session, (x, _) in zip(sessions, axes):
        values = session["data"]
        mean = values.mean(axis=0)
        line, = ax.plot(
            x, mean, linewidth=1.5,
            label=f"{_session_label(session)} | mean of {values.shape[0]} sweeps",
        )
        if show_std:
            std = values.std(axis=0, ddof=0)
            ax.fill_between(
                x, mean - std, mean + std,
                color=line.get_color(), alpha=0.2, linewidth=0,
            )
    ax.set(
        title="Mean across all sweeps: session comparison" + (" (shading: +/- 1 SD)" if show_std else ""),
        xlabel=axes[0][1], ylabel="Mean recorded value (raw units)",
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize="small")
    fig.tight_layout()
    if show:
        plt.show(block=False)
    return fig, ax
