from __future__ import annotations

from dataclasses import replace
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .classifier import DemoClassificationResult


CACHE_VERSION = 1
CACHE_BUNDLE_NAME = "school_visit_training_results.pkl"
CNN_BEST_MODEL_NAME = "cnn_best_model.pt"


def load_training_cache(
    cache_path: Path,
    expected_metadata: dict[str, Any],
) -> dict[str, Any] | None:
    if not cache_path.exists():
        return None
    with cache_path.open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("metadata") != expected_metadata:
        return None
    return payload.get("bundle")


def save_training_cache(
    cache_path: Path,
    metadata: dict[str, Any],
    bundle: dict[str, Any],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "bundle": {
            **bundle,
            "pca_classification": strip_live_classifier(bundle["pca_classification"]),
            "simple_feature_classification": strip_live_classifier(bundle["simple_feature_classification"]),
            "complex_feature_classification": strip_live_classifier(bundle["complex_feature_classification"]),
            "cnn_classification": strip_live_classifier(bundle["cnn_classification"]),
        },
    }
    with cache_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def strip_live_classifier(result: DemoClassificationResult) -> DemoClassificationResult:
    return replace(
        result,
        classifier={
            "cached_summary": True,
            "method_name": result.method_name,
            "input_description": result.input_description,
            "test_accuracy": result.test_accuracy,
        },
    )


def save_best_cnn_model(
    model_path: Path,
    cnn_result: DemoClassificationResult,
    metadata: dict[str, Any],
) -> None:
    train_out = cnn_result.classifier
    if not isinstance(train_out, dict) or "fold_results" not in train_out:
        return

    fold_results = train_out["fold_results"]
    if not fold_results:
        return

    best_fold_idx = int(np.argmax([fold_result.best_val_acc for fold_result in fold_results]))
    best_fold = fold_results[best_fold_idx]
    state_dict = {
        key: value.detach().cpu()
        for key, value in best_fold.model.state_dict().items()
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "metadata": metadata,
            "best_fold_idx": best_fold_idx,
            "best_val_acc": float(best_fold.best_val_acc),
            "best_epoch": int(best_fold.best_epoch),
            "model_state_dict": state_dict,
            "label_to_idx": train_out.get("label_to_idx"),
            "idx_to_label": train_out.get("idx_to_label"),
            "method_name": cnn_result.method_name,
            "input_description": cnn_result.input_description,
            "test_accuracy": cnn_result.test_accuracy,
        },
        model_path,
    )
