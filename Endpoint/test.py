## imports
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

# Use the package name so Adam_Wellcome's Functions module cannot be reused by
# mistake in a shared console. Direct execution also needs the project root.
if "__file__" in globals():
    project_dir = str(Path(__file__).resolve().parents[1])
    if project_dir not in sys.path:
        sys.path.insert(0, project_dir)

from Endpoint.Functions import (
    load_endpoint_folder,
    plot_session_comparison,
    plot_session_mean_comparison,
    plot_session_sweeps,
    print_endpoint_summary,
)


## load raw JSON data
DATA_DIR = (
    Path(r"\\wsl.localhost\Ubuntu\home\shibojing\data\Endpoint_LSTM")
    if sys.platform == "win32"
    else Path("/home/shibojing/data/Endpoint_LSTM")
)
raw_data = load_endpoint_folder(DATA_DIR)
print_endpoint_summary(raw_data)

# Structure: raw_data[filename]
# The key is the full JSON filename, including its .json extension.
# Each session keeps all metadata and one array of shape [sweeps, points].


## select a file for inspection
FILE_NAME = next(iter(raw_data))
# Or select explicitly:
# FILE_NAME = "session_P001_2026-11-30_ENDPOINT_v2.1_1.json"
session = raw_data[FILE_NAME]

metadata = session["metadata"]
patient_metadata = metadata["patient"]
device_metadata = metadata["device"]
session_conditions = metadata["sessionConditions"]
measurement_metadata = metadata["measurement"]

measurement_data = session["data"]          # [n_sweeps, pointsPerSweep]
frequency_hz = session["frequency_hz"]      # [pointsPerSweep], or None
sweep_indices = session["sweep_indices"]    # original sweep IDs, not row positions
timestamps = session["timestamps"]          # datetime64 array, one per sweep
sweep_metadata = session["sweep_metadata"]  # original strings and extra sweep fields

# Array rows are zero-based; the original sweep numbering is preserved separately.
first_sweep = measurement_data[0]
mean_sweep = measurement_data.mean(axis=0)


## plot selected sweeps interactively (uncomment the calls you want)
fig, ax = plot_session_sweeps(session, sweep_indices=[1])
fig, ax = plot_session_sweeps(session, sweep_indices=[1, 10, 20])
fig, ax = plot_session_sweeps(session, max_sweeps=None)  # all sweeps
ax.set_ylim(1000, 3500)
fig.canvas.draw_idle()


## compare the first sweep from all loaded patients/sessions
all_sessions = list(raw_data.values())
fig, ax = plot_session_comparison(all_sessions, sweep_index=1)


## compare each session's average curve across all its sweeps
all_sessions = list(raw_data.values())
# Average at each frequency point: [sweeps, points] -> [points].
# Shading shows mean +/- one standard deviation across sweeps at each point.
fig, ax = plot_session_mean_comparison(all_sessions, show_std=True)
# fig, ax = plot_session_mean_comparison(all_sessions, show_std=False)  # mean curves only

# Figures stay in memory and are displayed by the plotting functions.
# To close them when finished: plt.close("all")
