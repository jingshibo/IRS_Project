from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys
from typing import Optional, Union

import numpy as np
import pandas as pd
import torch

from . import preprocessing
from .models import model_training
from .models.model_structure import INPUT_CHANNELS, INPUT_LENGTH


FIXED_CLASS_ORDER = ("LOW", "TARGET", "HIGH")
FIXED_SIGNAL_SEGMENTS = ((0, 1000), (1800, 3500))
FIXED_VALUE_TYPES = (
    "original",
    "first_diff_filtered",
    "second_diff_filtered",
)
ARTIFACT_FORMAT_VERSION = 1


def _runtime_versions() -> dict:
    return {
        "python": sys.version.split()[0],
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "scikit_learn": version("scikit-learn"),
        "scipy": version("scipy"),
        "torch": version("torch"),
    }


@dataclass(frozen=True)
class PipelineConfig:
    class_order: tuple[str, ...] = FIXED_CLASS_ORDER
    signal_segments: tuple[tuple[int, int], ...] = FIXED_SIGNAL_SEGMENTS
    selected_value_types: tuple[str, ...] = FIXED_VALUE_TYPES
    spike_radius: int = 3
    spike_transform: str = "sqrt"
    spike_k: float = 4.0
    spike_min_threshold: float = 1000.0
    savgol_window_length: int = 31
    savgol_polyorder: int = 3
    savgol_mode: str = "mirror"
    downsample_step: int = 5
    downsample_offset: int = 0
    random_seed: int = 42
    test_size: float = 0.15
    n_splits: int = 5
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.3
    patience: int = 25
    random_shift_max_points: int = 5
    random_shift_fill_mode: str = "wrap"
    device: Optional[str] = None
    num_workers: int = 0
    verbose: bool = True

    def validate(self) -> None:
        if self.class_order != FIXED_CLASS_ORDER:
            raise ValueError(f"class_order must remain {FIXED_CLASS_ORDER} for this established model.")
        if self.signal_segments != FIXED_SIGNAL_SEGMENTS:
            raise ValueError(
                f"signal_segments must remain {FIXED_SIGNAL_SEGMENTS} for the [3, 540] model input."
            )
        if self.selected_value_types != FIXED_VALUE_TYPES:
            raise ValueError(
                f"selected_value_types must remain {FIXED_VALUE_TYPES} for the three-channel model."
            )
        preprocessing_values = (
            self.spike_radius,
            self.spike_transform,
            self.spike_k,
            self.spike_min_threshold,
            self.savgol_window_length,
            self.savgol_polyorder,
            self.savgol_mode,
            self.downsample_step,
            self.downsample_offset,
        )
        fixed_preprocessing_values = (3, "sqrt", 4.0, 1000.0, 31, 3, "mirror", 5, 0)
        if preprocessing_values != fixed_preprocessing_values:
            raise ValueError(
                "The established preprocessing parameters are fixed at "
                f"{fixed_preprocessing_values}; received {preprocessing_values}."
            )
        if self.spike_radius < 1:
            raise ValueError("spike_radius must be at least 1.")
        if self.spike_k < 0 or self.spike_min_threshold < 0:
            raise ValueError("spike_k and spike_min_threshold must be non-negative.")
        if self.savgol_window_length < 3 or self.savgol_window_length % 2 == 0:
            raise ValueError("savgol_window_length must be an odd integer of at least 3.")
        if not 0 <= self.savgol_polyorder < self.savgol_window_length:
            raise ValueError("savgol_polyorder must be smaller than savgol_window_length.")
        if self.downsample_step < 1:
            raise ValueError("downsample_step must be at least 1.")
        if not 0 <= self.downsample_offset < self.downsample_step:
            raise ValueError("downsample_offset must satisfy 0 <= offset < step.")
        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must satisfy 0 < value < 1.")
        if self.batch_size < 2:
            raise ValueError("batch_size must be at least 2 because the model uses batch normalization.")
        if self.epochs < 1 or self.patience < 1:
            raise ValueError("epochs and patience must both be at least 1.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        if not 0 <= self.label_smoothing < 1:
            raise ValueError("label_smoothing must satisfy 0 <= value < 1.")
        if self.random_shift_max_points < 0:
            raise ValueError("random_shift_max_points must be non-negative.")
        if self.random_shift_fill_mode not in {"zero", "edge", "wrap"}:
            raise ValueError("random_shift_fill_mode must be 'zero', 'edge', or 'wrap'.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")


def _set_random_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_workbook(
    input_path: Union[str, Path],
    sheet_name: Union[int, str] = 0,
) -> tuple[pd.DataFrame, object, list[int]]:
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input workbook not found: {input_path}")

    dataframe = pd.read_excel(input_path, sheet_name=sheet_name)
    if dataframe.shape[1] < 2:
        raise ValueError("The workbook must contain a label column and signal columns.")

    label_column = dataframe.columns[0]
    dataframe, removed_indices = preprocessing.remove_zero_samples(
        dataframe,
        label_col=dataframe.columns[0],
        reset_index=True,
    )
    if dataframe.empty:
        raise ValueError("No samples remain after removing all-zero signals.")

    dataframe[label_column] = dataframe[label_column].astype(str)
    labels_with_whitespace = sorted(
        set(
            label
            for label in dataframe[label_column]
            if label != label.strip()
        )
    )
    if labels_with_whitespace:
        raise ValueError(
            "Class labels must not contain leading or trailing whitespace: "
            f"{labels_with_whitespace}"
        )

    signal_frame = dataframe.drop(columns=[dataframe.columns[0]])
    try:
        signal_values = signal_frame.to_numpy(dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("Every signal column must contain numeric values.") from exc
    if not np.isfinite(signal_values).all():
        raise ValueError("Signal values must be finite and must not contain NaN or infinity.")
    if np.any(signal_values < 0):
        raise ValueError("Signal values must be non-negative because preprocessing applies sqrt.")

    return dataframe, label_column, removed_indices


def prepare_dataset(
    input_path: Union[str, Path],
    sheet_name: Union[int, str] = 0,
    config: Optional[PipelineConfig] = None,
) -> dict:
    config = config or PipelineConfig()
    config.validate()
    dataframe, label_column, removed_indices = load_workbook(input_path, sheet_name)

    required_signal_length = max(end for _, end in config.signal_segments)
    signal_length = dataframe.shape[1] - 1
    if signal_length < required_signal_length:
        raise ValueError(
            f"Each sample requires at least {required_signal_length} signal points; "
            f"the workbook contains {signal_length}."
        )

    present_classes = set(dataframe[label_column].astype(str))
    missing_classes = [label for label in config.class_order if label not in present_classes]
    if missing_classes:
        raise ValueError(f"Input workbook is missing required classes: {missing_classes}")

    unexpected_classes = sorted(present_classes.difference(config.class_order))
    if unexpected_classes:
        raise ValueError(f"Input workbook contains unexpected classes: {unexpected_classes}")
    class_counts = dataframe[label_column].value_counts()
    undersized_classes = {
        label: int(class_counts.get(label, 0))
        for label in config.class_order
        if int(class_counts.get(label, 0)) < 2
    }
    if undersized_classes:
        raise ValueError(
            "Each class needs at least two samples for a stratified holdout split; "
            f"observed {undersized_classes}."
        )
    holdout_sample_count = int(np.ceil(len(dataframe) * config.test_size))
    if holdout_sample_count < len(config.class_order):
        raise ValueError(
            f"test_size={config.test_size} produces only {holdout_sample_count} holdout samples; "
            f"at least {len(config.class_order)} are required for stratification."
        )

    categorized = {
        label: group.drop(columns=[label_column]).reset_index(drop=True)
        for label, group in dataframe.groupby(label_column)
    }

    sliced = preprocessing.slice_dict_signal_segments(
        categorized,
        segments=config.signal_segments,
    )
    spike_filtered = preprocessing.fast_spike_filter_dict(
        sliced,
        radius=config.spike_radius,
        transform=config.spike_transform,
        k=config.spike_k,
        min_threshold=config.spike_min_threshold,
    )
    original = preprocessing.apply_savgol_filter_dict(
        spike_filtered,
        window_length=config.savgol_window_length,
        polyorder=config.savgol_polyorder,
        deriv=0,
        mode=config.savgol_mode,
    )
    original = preprocessing.downsample_dict_signals(
        original,
        step=config.downsample_step,
        offset=config.downsample_offset,
    )

    first_diff = preprocessing.compute_central_diff_dict(original)
    first_diff_filtered = preprocessing.apply_savgol_filter_dict(
        first_diff,
        window_length=config.savgol_window_length,
        polyorder=config.savgol_polyorder,
        deriv=0,
        mode=config.savgol_mode,
    )
    second_diff = preprocessing.compute_second_central_diff_dict(original)
    second_diff_filtered = preprocessing.apply_savgol_filter_dict(
        second_diff,
        window_length=config.savgol_window_length,
        polyorder=config.savgol_polyorder,
        deriv=0,
        mode=config.savgol_mode,
    )
    value_type_dicts = {
        "original": original,
        "first_diff_filtered": first_diff_filtered,
        "second_diff_filtered": second_diff_filtered,
    }
    x_all, y_all = preprocessing.build_multi_channel_dataset(
        data_dict_map=value_type_dicts,
        selected_types=config.selected_value_types,
    )
    if x_all.shape[1:] != (INPUT_CHANNELS, INPUT_LENGTH):
        raise ValueError(
            f"Preprocessing produced input shape {x_all.shape[1:]}; "
            f"the established model requires {(INPUT_CHANNELS, INPUT_LENGTH)}."
        )
    x_trainval, x_test, y_trainval, y_test = preprocessing.split_holdout(
        x_all,
        y_all,
        test_size=config.test_size,
        random_seed=config.random_seed,
    )
    trainval_class_counts = {
        label: int(np.sum(y_trainval == label)) for label in config.class_order
    }
    insufficient_classes = {
        label: count
        for label, count in trainval_class_counts.items()
        if count < config.n_splits
    }
    if insufficient_classes:
        raise ValueError(
            f"Each class needs at least {config.n_splits} train-validation samples "
            f"for {config.n_splits}-fold CV; observed {insufficient_classes}."
        )
    cv_folds = preprocessing.build_normalized_cv_folds(
        x_trainval,
        y_trainval,
        n_splits=config.n_splits,
        random_seed=config.random_seed,
    )
    undersized_folds = {
        int(fold["fold"]): len(fold["X_train"])
        for fold in cv_folds
        if len(fold["X_train"]) < config.batch_size
    }
    if undersized_folds:
        raise ValueError(
            f"Training folds smaller than batch_size={config.batch_size}: {undersized_folds}. "
            "Reduce the batch size or provide more samples."
        )

    return {
        "removed_zero_sample_indices": removed_indices,
        "x_all": x_all,
        "y_all": y_all,
        "x_trainval": x_trainval,
        "y_trainval": y_trainval,
        "x_test": x_test,
        "y_test": y_test,
        "cv_folds": cv_folds,
    }


def _evaluate_holdout(dataset: dict, train_output: model_training.TrainOutput) -> dict:
    test_probabilities_by_fold = []
    per_fold_results = []
    x_test = dataset["x_test"]
    test_true_index = np.asarray(
        [train_output["label_to_idx"][label] for label in dataset["y_test"]],
        dtype=np.int64,
    )

    for fold_data, fold_result in zip(dataset["cv_folds"], train_output["fold_results"]):
        x_test_fold = np.asarray(x_test, dtype=np.float32).copy()
        for channel_index, scaler in enumerate(fold_data["scalers"]):
            x_test_fold[:, channel_index, :] = scaler.transform(
                x_test_fold[:, channel_index, :]
            ).astype(np.float32, copy=False)

        fold_probability = model_training.predict_prob(
            fold_result.model,
            x_test_fold,
            device=train_output["device"],
        )
        test_probabilities_by_fold.append(fold_probability)
        fold_prediction_index = np.argmax(fold_probability, axis=1)
        per_fold_results.append(
            {
                "fold": int(fold_result.fold),
                "accuracy": float(np.mean(fold_prediction_index == test_true_index)),
                "prediction_index": fold_prediction_index,
            }
        )

    test_probability = np.mean(np.stack(test_probabilities_by_fold, axis=0), axis=0)
    test_prediction_index = np.argmax(test_probability, axis=1)
    test_prediction_label = [
        train_output["idx_to_label"][int(index)] for index in test_prediction_index
    ]

    return {
        "accuracy": float(np.mean(test_prediction_index == test_true_index)),
        "probability": test_probability,
        "true_index": test_true_index,
        "prediction_index": test_prediction_index,
        "prediction_label": test_prediction_label,
        "per_fold": per_fold_results,
    }


def _preprocessing_contract(config: PipelineConfig) -> dict:
    return {
        "input_shape": [INPUT_CHANNELS, INPUT_LENGTH],
        "class_order": list(config.class_order),
        "dataset_concatenation_order": sorted(config.class_order),
        "signal_segments": [list(segment) for segment in config.signal_segments],
        "spike_filter": {
            "method": "fast_local_median",
            "radius": config.spike_radius,
            "k": config.spike_k,
            "min_threshold": config.spike_min_threshold,
            "transform": config.spike_transform,
        },
        "savgol_filter": {
            "window_length": config.savgol_window_length,
            "polyorder": config.savgol_polyorder,
            "deriv": 0,
            "mode": config.savgol_mode,
        },
        "downsampling": {
            "step": config.downsample_step,
            "offset": config.downsample_offset,
        },
        "channels_in_order": list(config.selected_value_types),
        "normalization": {
            "formula": "normalized = (value - mean) / scale",
            "scope": "one mean and scale per channel and signal position",
            "scaler_file_keys": ["mean", "scale", "variance"],
        },
    }


def _save_results(
    output_directory: Path,
    input_path: Path,
    config: PipelineConfig,
    dataset: dict,
    train_output: model_training.TrainOutput,
    holdout: dict,
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)

    predictions = pd.DataFrame(
        {
            "true_label": dataset["y_test"],
            "predicted_label": holdout["prediction_label"],
            "true_index": holdout["true_index"],
            "predicted_index": holdout["prediction_index"],
        }
    )
    for class_index, class_label in train_output["idx_to_label"].items():
        predictions[f"probability_{class_label}"] = holdout["probability"][:, class_index]
    for fold_result in holdout["per_fold"]:
        fold_id = int(fold_result["fold"])
        predictions[f"predicted_label_fold_{fold_id}"] = [
            train_output["idx_to_label"][int(index)]
            for index in fold_result["prediction_index"]
        ]
    predictions.to_csv(output_directory / "holdout_predictions.csv", index=False)

    recommended_result = max(
        train_output["fold_results"],
        key=lambda result: (result.best_val_acc, -int(result.fold)),
    )
    recommended_fold = int(recommended_result.fold)
    preprocessing_contract = _preprocessing_contract(config)
    fold_metrics = []
    for fold_data, fold_result in zip(dataset["cv_folds"], train_output["fold_results"]):
        fold_id = int(fold_result.fold)
        fold_holdout = next(
            result for result in holdout["per_fold"] if int(result["fold"]) == fold_id
        )
        model_filename = f"fold_{fold_id}_model_state.pt"
        scaler_filename = f"fold_{fold_id}_scalers.npz"
        metadata_filename = f"fold_{fold_id}_metadata.json"
        fold_metadata = {
            "artifact_format_version": ARTIFACT_FORMAT_VERSION,
            "fold": fold_id,
            "model_name": "OneDCNNClassifier",
            "label_to_idx": train_output["label_to_idx"],
            "model_state_file": model_filename,
            "scaler_file": scaler_filename,
            "best_validation_accuracy": float(fold_result.best_val_acc),
            "best_epoch_zero_based": int(fold_result.best_epoch),
            "holdout_accuracy": float(fold_holdout["accuracy"]),
            "recommended_for_conversion": fold_id == recommended_fold,
            "preprocessing": preprocessing_contract,
            "runtime_versions": _runtime_versions(),
        }
        fold_metrics.append(fold_metadata)

        cpu_state_dict = {
            name: tensor.detach().cpu()
            for name, tensor in fold_result.model.state_dict().items()
        }
        torch.save(cpu_state_dict, output_directory / model_filename)
        np.savez_compressed(
            output_directory / scaler_filename,
            mean=np.stack([scaler.mean_ for scaler in fold_data["scalers"]]).astype(np.float32),
            scale=np.stack([scaler.scale_ for scaler in fold_data["scalers"]]).astype(np.float32),
            variance=np.stack([scaler.var_ for scaler in fold_data["scalers"]]).astype(np.float32),
        )
        with (output_directory / metadata_filename).open("w", encoding="utf-8") as file_handle:
            json.dump(fold_metadata, file_handle, indent=2)

    summary = {
        "artifact_format_version": ARTIFACT_FORMAT_VERSION,
        "input_file_name": input_path.name,
        "config": asdict(config),
        "device": train_output["device"],
        "removed_zero_sample_indices": dataset["removed_zero_sample_indices"],
        "sample_count": int(len(dataset["y_all"])),
        "holdout_sample_count": int(len(dataset["y_test"])),
        "mean_best_validation_accuracy": float(train_output["mean_best_val_acc"]),
        "ensemble_holdout_accuracy": holdout["accuracy"],
        "label_to_idx": train_output["label_to_idx"],
        "recommended_fold": recommended_fold,
        "recommended_model_state_file": f"fold_{recommended_fold}_model_state.pt",
        "recommended_scaler_file": f"fold_{recommended_fold}_scalers.npz",
        "recommended_metadata_file": f"fold_{recommended_fold}_metadata.json",
        "preprocessing": preprocessing_contract,
        "runtime_versions": _runtime_versions(),
        "folds": fold_metrics,
        "overall_confusion_count": train_output["overall_confusion_count"].tolist(),
        "overall_confusion_recall": train_output["overall_confusion_recall"].tolist(),
    }
    with (output_directory / "run_summary.json").open("w", encoding="utf-8") as file_handle:
        json.dump(summary, file_handle, indent=2)


def run_pipeline(
    input_path: Union[str, Path],
    output_directory: Union[str, Path],
    sheet_name: Union[int, str] = 0,
    config: Optional[PipelineConfig] = None,
    overwrite: bool = False,
) -> dict:
    config = config or PipelineConfig()
    config.validate()
    input_path = Path(input_path).expanduser().resolve()
    output_directory = Path(output_directory).expanduser().resolve()
    if output_directory.exists() and any(output_directory.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_directory}. "
            "Choose another directory or explicitly enable overwrite."
        )
    _set_random_seeds(config.random_seed)

    dataset = prepare_dataset(input_path, sheet_name=sheet_name, config=config)
    train_output = model_training.train_1d_cnn_cv(
        cv_folds=dataset["cv_folds"],
        class_order=config.class_order,
        epochs=config.epochs,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        label_smoothing=config.label_smoothing,
        patience=config.patience,
        random_shift_max_points=config.random_shift_max_points,
        random_shift_fill_mode=config.random_shift_fill_mode,
        device=config.device,
        num_workers=config.num_workers,
        verbose=config.verbose,
    )
    holdout = _evaluate_holdout(dataset, train_output)
    _save_results(
        output_directory,
        input_path,
        config,
        dataset,
        train_output,
        holdout,
    )
    return {
        "dataset": dataset,
        "train_output": train_output,
        "holdout": holdout,
        "output_directory": output_directory,
    }
