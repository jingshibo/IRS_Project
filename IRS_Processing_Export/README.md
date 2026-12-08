# IRS Processing: Standalone Raw-Data Retraining Package

The `IRS_Processing` package contains the Python code required to retrain and evaluate the established raw-signal CNN. It has no imports from the parent project. Grid search, exploratory plots, alternate model families, and embedded conversion are intentionally excluded.

## Model contract

The model is `OneDCNNClassifier` with input shape `[batch, 3, 540]`. Channels must be supplied in this order:

1. Filtered original signal
2. Filtered first central difference
3. Filtered second central difference

The class order is fixed:

```text
LOW=0, TARGET=1, HIGH=2
```

For exact compatibility with the original algorithm, samples are concatenated internally in pandas' sorted group order: `HIGH, LOW, TARGET`. This affects seeded holdout/CV sample selection but does not change the class-to-index mapping above.

Do not change the channel order, input length, class order, or preprocessing parameters without retraining and revalidating the model.

## Input workbook

Provide an `.xlsx` workbook with:

- A header row.
- The first column containing exactly `LOW`, `TARGET`, or `HIGH`.
- No leading or trailing whitespace in labels.
- At least 3,500 signal columns after the label column.
- Only finite, numeric, nonnegative signal values.
- No `NaN` or infinite values.
- Enough samples from every class for the holdout split and requested CV folds.

All-zero samples are removed automatically and their original row indices are recorded in `run_summary.json`.

With the default `batch-size=32`, every CV training fold must contain at least 32 samples. Batch size must be at least 2 because the model uses batch normalization. For a small dataset, reduce `--batch-size`.

## Fixed preprocessing

The exact preprocessing contract is also written to every metadata JSON file:

1. Keep signal ranges `0:1000` and `1800:3500`; concatenate them.
2. Apply the fast local-median spike filter with radius `3`, `k=4`, and minimum threshold `1000`.
3. Apply a square-root transform.
4. Apply Savitzky-Golay filtering with window `31`, polynomial order `3`, derivative `0`, and mirror mode.
5. Downsample with step `5` and offset `0`.
6. Calculate first and second central differences.
7. Apply the same Savitzky-Golay filter to both difference channels.
8. Stack channels in the order listed under **Model contract**.
9. Normalize each channel and signal position using the matching fold scaler.

Normalization uses:

```text
normalized = (value - mean) / scale
```

Each scaler file therefore contains arrays shaped `[3, 540]`, not one scalar mean and standard deviation per channel.

## Installation

Python 3.10 or newer is recommended.

```powershell
cd IRS_Processing
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`.

The package was validated with Python `3.12.3`, PyTorch `2.12.1`, and scikit-learn `1.9.0`. The exact runtime versions used for each training run are saved in its JSON metadata. CUDA users may need a platform-specific PyTorch installation from the [official PyTorch installation page](https://pytorch.org/get-started/locally/) before installing the remaining requirements.

## Retraining

Run from the `IRS_Processing` directory:

```powershell
python run_algorithm.py --input "C:\path\to\Stage3a_all_mixed.xlsx" --output "runs\experiment_01"
```

Available options:

```text
--sheet SHEET              Excel sheet index or name
--epochs N                 Training epochs (default: 100)
--batch-size N             Batch size (default: 32)
--learning-rate RATE       AdamW learning rate (default: 0.0001)
--patience N               Early-stopping patience (default: 25)
--folds N                  Stratified CV folds (default: 5)
--device cpu|cuda|mps      Force a training device
--num-workers N            DataLoader worker count (default: 0)
--overwrite                Allow a non-empty output directory
--quiet                    Suppress epoch output
```

By default, training refuses to write into a non-empty output directory. Use a new directory for every experiment. `--overwrite` permits overwriting matching filenames but does not remove stale files left by an earlier run.

## Reference validation result

The standalone package was run directly from `IRS_Processing` on 1 October 2026 using the complete `Stage3a_all_mixed.xlsx` dataset. The run used the default five-fold configuration, seed `42`, CUDA, Python `3.12.3`, PyTorch `2.12.1+cu130`, and scikit-learn `1.9.0`. After automatic removal of all-zero rows, 2,468 samples were available and 371 samples were reserved for the holdout set.

| Metric | Accuracy |
| --- | ---: |
| Mean best cross-validation accuracy | 94.8973% |
| Mean individual-fold holdout accuracy | 94.5553% |
| Individual-fold holdout range | 93.8005%-95.4178% |
| Five-model ensemble holdout accuracy | 96.7655% (359/371) |
| Recommended fold 0 validation accuracy | 96.4286% |
| Recommended fold 0 holdout accuracy | 94.6092% |

The ensemble result averages probabilities from all five fold models and must not be interpreted as the accuracy of a single exported checkpoint. The recommended checkpoint is selected using validation accuracy only; holdout accuracy is reported for final evaluation and must not be used for model selection. Exact values can vary across hardware and software versions, as described under **Reproducibility**.

## Outputs

Each default five-fold run writes:

```text
run_summary.json
holdout_predictions.csv
fold_0_model_state.pt
fold_0_scalers.npz
fold_0_metadata.json
...
fold_4_model_state.pt
fold_4_scalers.npz
fold_4_metadata.json
```

Model files contain only CPU tensors from `state_dict`, allowing safe loading with `weights_only=True`. Scaler arrays are stored separately under the keys `mean`, `scale`, and `variance`.

Every model must be paired with the scaler and metadata files having the same fold number. Mixing files from different folds produces incorrect normalization.

`ensemble_holdout_accuracy` in `run_summary.json` is calculated by averaging probabilities from every fold model. It is not the accuracy of an individual checkpoint. Per-fold holdout and validation metrics are also recorded. The fold with the best validation accuracy is listed as `recommended_fold` and marked with `recommended_for_conversion=true`; this is the suggested single checkpoint for downstream conversion.

The summary records only the workbook filename, not its absolute path, to avoid exposing local directory or username information.

## Loading one fold

The following example safely loads a model and its matching normalization arrays:

```python
from pathlib import Path

import numpy as np
import torch

from raw_data_algorithm.models.model_structure import OneDCNNClassifier

artifact_dir = Path("runs/experiment_01")
fold = 0  # Prefer run_summary.json["recommended_fold"].

state_dict = torch.load(
    artifact_dir / f"fold_{fold}_model_state.pt",
    map_location="cpu",
    weights_only=True,
)
model = OneDCNNClassifier(in_channels=3, num_classes=3)
model.load_state_dict(state_dict)
model.eval()

scalers = np.load(artifact_dir / f"fold_{fold}_scalers.npz")
mean = scalers["mean"]       # [3, 540]
scale = scalers["scale"]     # [3, 540]

# x_preprocessed must have shape [N, 3, 540] and follow the fixed steps above.
x_normalized = (x_preprocessed.astype(np.float32) - mean[None, :, :]) / scale[None, :, :]

with torch.no_grad():
    logits = model(torch.from_numpy(x_normalized))
    probabilities = torch.softmax(logits, dim=1).numpy()
```

Only load artifacts produced by a trusted source. The model files are weights-only, but recipients should still validate file origin and integrity.

## Reproducibility

The pipeline seeds Python, NumPy, and PyTorch with `42` and configures deterministic cuDNN behavior when CUDA is used. Exact results can still differ across hardware, operating systems, library versions, and some GPU operations. Preserve `run_summary.json` with every model release.

## Distribution and intended use

- Embedded conversion is deliberately left to the recipient.
- Validate converted-model accuracy and output parity before deployment.
- Do not include private source workbooks or sensitive prediction files when distributing this package.
- No license file is currently included. Add the appropriate project license or distribution terms before sharing outside the authorized team.

## Package layout

```text
IRS_Processing/
|-- run_algorithm.py
|-- requirements.txt
|-- README.md
`-- raw_data_algorithm/
    |-- pipeline.py
    |-- preprocessing.py
    |-- __init__.py
    `-- models/
        |-- model_structure.py
        |-- model_training.py
        `-- __init__.py
```
