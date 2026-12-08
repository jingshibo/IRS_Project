import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler


FLOAT_DTYPE = np.float32


def remove_zero_samples(
    dataframe: pd.DataFrame,
    label_col=None,
    reset_index: bool = False,
):
    value_frame = dataframe.drop(columns=[label_col]) if label_col is not None else dataframe
    zero_mask = value_frame.eq(0).all(axis=1)
    removed_indices = dataframe.index[zero_mask].tolist()
    cleaned = dataframe.loc[~zero_mask].copy()
    if reset_index:
        cleaned = cleaned.reset_index(drop=True)
    return cleaned, removed_indices


def compute_central_diff_dict(data_by_class):
    result = {}
    for label, dataframe in data_by_class.items():
        values = dataframe.to_numpy(dtype=FLOAT_DTYPE, copy=False)
        central_difference = values.copy()
        central_difference[:, 1:-1] = (values[:, 2:] - values[:, :-2]) / FLOAT_DTYPE(2.0)
        central_difference[:, 0] = values[:, 1] - values[:, 0]
        central_difference[:, -1] = values[:, -1] - values[:, -2]
        result[label] = pd.DataFrame(
            central_difference,
            columns=dataframe.columns,
            index=dataframe.index,
        )
    return result


def compute_second_central_diff_dict(data_by_class):
    result = {}
    for label, dataframe in data_by_class.items():
        values = dataframe.to_numpy(dtype=FLOAT_DTYPE, copy=False)
        if values.shape[1] < 3:
            raise ValueError("At least three signal points are required for second differences.")
        second_difference = np.zeros_like(values, dtype=FLOAT_DTYPE)
        second_difference[:, 1:-1] = (
            values[:, 2:] - 2 * values[:, 1:-1] + values[:, :-2]
        )
        second_difference[:, 0] = values[:, 2] - 2 * values[:, 1] + values[:, 0]
        second_difference[:, -1] = values[:, -1] - 2 * values[:, -2] + values[:, -3]
        result[label] = pd.DataFrame(
            second_difference,
            columns=dataframe.columns,
            index=dataframe.index,
        )
    return result


def apply_savgol_filter_dict(
    data_by_class,
    window_length: int = 11,
    polyorder: int = 3,
    deriv: int = 0,
    mode: str = "interp",
):
    result = {}
    for label, dataframe in data_by_class.items():
        feature_count = dataframe.shape[1]
        safe_window = (
            window_length
            if feature_count >= window_length
            else feature_count if feature_count % 2 == 1 else feature_count - 1
        )
        values = dataframe.to_numpy(dtype=FLOAT_DTYPE, copy=False)
        if safe_window > polyorder and safe_window >= 3:
            filtered = savgol_filter(
                values,
                window_length=safe_window,
                polyorder=polyorder,
                deriv=deriv,
                mode=mode,
            ).astype(FLOAT_DTYPE, copy=False)
        else:
            filtered = values.copy()
        result[label] = pd.DataFrame(
            filtered,
            columns=dataframe.columns,
            index=dataframe.index,
        )
    return result


def fast_spike_filter(
    values,
    radius: int = 3,
    k: float = 5.0,
    min_threshold: float = 1000.0,
):
    values = np.asarray(values, dtype=FLOAT_DTYPE)
    original_dimension_count = values.ndim
    if original_dimension_count == 1:
        values = values[np.newaxis, :]
    elif original_dimension_count != 2:
        raise ValueError(f"values must be one- or two-dimensional, got {values.shape}")
    if radius < 1 or int(radius) != radius:
        raise ValueError("radius must be a positive integer.")
    if k < 0 or min_threshold < 0:
        raise ValueError("k and min_threshold must be non-negative.")
    if np.isnan(values).any():
        raise ValueError("fast_spike_filter does not support NaN values.")
    if values.shape[1] < 3:
        return values[0] if original_dimension_count == 1 else values.copy()

    local_mean = 0.5 * (values[:, :-2] + values[:, 2:])
    threshold = np.maximum(min_threshold, k * np.abs(local_mean))
    suspect_mask = np.zeros_like(values, dtype=bool)
    suspect_mask[:, 1:-1] = np.abs(values[:, 1:-1] - local_mean) > threshold

    radius = int(radius)
    padded = np.pad(values, ((0, 0), (radius, radius)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        2 * radius + 1,
        axis=1,
    )
    medians = np.median(windows, axis=-1)
    filtered = values.copy()
    filtered[suspect_mask] = medians[suspect_mask]
    output = filtered[0] if original_dimension_count == 1 else filtered
    return np.asarray(output, dtype=FLOAT_DTYPE)


def fast_spike_filter_dict(
    data_by_class,
    radius: int = 3,
    transform: str = "none",
    k: float = 5.0,
    min_threshold: float = 1000.0,
):
    transform = transform.lower()
    if transform not in {"none", "log", "sqrt"}:
        raise ValueError("transform must be 'none', 'log', or 'sqrt'.")

    result = {}
    for label, dataframe in data_by_class.items():
        filtered = fast_spike_filter(
            dataframe.to_numpy(dtype=FLOAT_DTYPE, copy=False),
            radius=radius,
            k=k,
            min_threshold=min_threshold,
        )
        if transform in {"log", "sqrt"} and np.any(filtered < 0):
            raise ValueError(f"{transform} transform requires non-negative values for {label!r}.")
        if transform == "log":
            filtered = np.log1p(filtered).astype(FLOAT_DTYPE, copy=False)
        elif transform == "sqrt":
            filtered = np.sqrt(filtered).astype(FLOAT_DTYPE, copy=False)
        result[label] = pd.DataFrame(
            filtered,
            columns=dataframe.columns,
            index=dataframe.index,
        )
    return result


def slice_and_concat_signal_segments(inputs, segments):
    inputs = np.asarray(inputs)
    if inputs.ndim != 3:
        raise ValueError(f"inputs must have shape [N, C, L], got {inputs.shape}")
    signal_length = inputs.shape[-1]
    pieces = []
    for start, end in segments:
        if not 0 <= start < end <= signal_length:
            raise ValueError(f"Invalid segment ({start}, {end}) for length {signal_length}.")
        pieces.append(inputs[:, :, start:end])
    return np.concatenate(pieces, axis=-1)


def slice_dict_signal_segments(data_by_class, segments):
    result = {}
    for label, dataframe in data_by_class.items():
        values = dataframe.to_numpy(dtype=FLOAT_DTYPE, copy=True)
        sliced = slice_and_concat_signal_segments(
            values[:, np.newaxis, :],
            segments,
        )[:, 0, :]
        selected_columns = []
        for start, end in segments:
            selected_columns.extend(dataframe.columns[start:end].tolist())
        result[label] = pd.DataFrame(
            sliced,
            columns=selected_columns,
            index=dataframe.index,
        )
    return result


def downsample_dict_signals(data_by_class, step: int = 2, offset: int = 0):
    if step < 1:
        raise ValueError("step must be at least one.")
    if not 0 <= offset < step:
        raise ValueError("offset must satisfy 0 <= offset < step.")
    return {
        label: pd.DataFrame(
            dataframe.iloc[:, offset::step].to_numpy(dtype=FLOAT_DTYPE, copy=True),
            columns=dataframe.columns[offset::step],
            index=dataframe.index,
        )
        for label, dataframe in data_by_class.items()
    }


def build_multi_channel_dataset(data_dict_map, selected_types):
    selected_types = tuple(selected_types)
    if not selected_types:
        raise ValueError("selected_types must not be empty.")
    missing_types = [name for name in selected_types if name not in data_dict_map]
    if missing_types:
        raise KeyError(f"Unknown selected value types: {missing_types}")

    selected_dictionaries = [data_dict_map[name] for name in selected_types]
    class_keys = set(selected_dictionaries[0])
    if any(set(dictionary) != class_keys for dictionary in selected_dictionaries[1:]):
        raise ValueError("Selected value types have different class labels.")

    all_inputs = []
    all_labels = []
    for label in selected_dictionaries[0]:
        channels = [
            dictionary[label].to_numpy(dtype=FLOAT_DTYPE, copy=False)
            for dictionary in selected_dictionaries
        ]
        if any(channel.shape != channels[0].shape for channel in channels[1:]):
            raise ValueError(f"Channel shape mismatch for class {label!r}.")
        all_inputs.append(np.stack(channels, axis=1).astype(FLOAT_DTYPE, copy=False))
        all_labels.append(np.full(channels[0].shape[0], label))

    return (
        np.concatenate(all_inputs).astype(FLOAT_DTYPE, copy=False),
        np.concatenate(all_labels),
    )


def split_holdout(inputs, labels, test_size: float = 0.15, random_seed: int = 42):
    return train_test_split(
        inputs,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=random_seed,
    )


def build_stratified_cv_indices(labels, n_splits: int = 5, random_seed: int = 42):
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_seed,
    )
    return list(splitter.split(np.zeros(len(labels)), labels))


def normalize_fold_channels(x_train, x_val):
    x_train_normalized = np.asarray(x_train, dtype=FLOAT_DTYPE).copy()
    x_val_normalized = np.asarray(x_val, dtype=FLOAT_DTYPE).copy()
    scalers = []
    for channel_index in range(x_train_normalized.shape[1]):
        scaler = StandardScaler()
        scaler.fit(x_train_normalized[:, channel_index, :])
        x_train_normalized[:, channel_index, :] = scaler.transform(
            x_train_normalized[:, channel_index, :]
        ).astype(FLOAT_DTYPE, copy=False)
        x_val_normalized[:, channel_index, :] = scaler.transform(
            x_val_normalized[:, channel_index, :]
        ).astype(FLOAT_DTYPE, copy=False)
        scalers.append(scaler)
    return x_train_normalized, x_val_normalized, scalers


def build_normalized_cv_folds(
    inputs,
    labels,
    n_splits: int = 5,
    random_seed: int = 42,
):
    folds = []
    for fold_id, (train_indices, validation_indices) in enumerate(
        build_stratified_cv_indices(labels, n_splits, random_seed)
    ):
        x_train, x_val, scalers = normalize_fold_channels(
            inputs[train_indices],
            inputs[validation_indices],
        )
        folds.append(
            {
                "fold": fold_id,
                "train_idx": train_indices,
                "val_idx": validation_indices,
                "X_train": x_train,
                "y_train": labels[train_indices],
                "X_val": x_val,
                "y_val": labels[validation_indices],
                "scalers": scalers,
            }
        )
    return folds
