import copy
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, TypedDict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .model_structure import OneDCNNClassifier


class MicrowaveSignalDataset(Dataset):
    """Signal tensors with optional random temporal shifting."""

    def __init__(
        self,
        inputs: np.ndarray,
        labels: np.ndarray,
        random_shift_max_points: int = 0,
        random_shift_fill_mode: str = "zero",
    ):
        self.inputs = torch.as_tensor(inputs, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.random_shift_max_points = int(random_shift_max_points)
        self.random_shift_fill_mode = random_shift_fill_mode
        if self.random_shift_max_points < 0:
            raise ValueError("random_shift_max_points must be non-negative.")
        if self.random_shift_fill_mode not in {"zero", "edge", "wrap"}:
            raise ValueError("random_shift_fill_mode must be 'zero', 'edge', or 'wrap'.")

    def _apply_random_shift(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.random_shift_max_points == 0:
            return inputs

        shift = int(
            torch.randint(
                -self.random_shift_max_points,
                self.random_shift_max_points + 1,
                (1,),
            ).item()
        )
        if shift == 0:
            return inputs

        shifted = torch.roll(inputs, shifts=shift, dims=-1)
        if self.random_shift_fill_mode == "wrap":
            return shifted
        if shift > 0:
            if self.random_shift_fill_mode == "zero":
                shifted[:, :shift] = 0
            else:
                shifted[:, :shift] = inputs[:, :1].expand(-1, shift)
        else:
            tail_width = -shift
            if self.random_shift_fill_mode == "zero":
                shifted[:, shift:] = 0
            else:
                shifted[:, shift:] = inputs[:, -1:].expand(-1, tail_width)
        return shifted

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def __getitem__(self, index: int):
        inputs = self.inputs[index]
        if self.random_shift_max_points > 0:
            inputs = self._apply_random_shift(inputs.clone())
        return inputs, self.labels[index]


@dataclass
class FoldResult:
    fold: int
    model: nn.Module
    best_val_acc: float
    best_epoch: int
    history: Dict[str, List[float]]
    y_true_idx: np.ndarray
    y_pred_idx: np.ndarray
    y_prob: np.ndarray
    y_true_label: List[str]
    y_pred_label: List[str]
    confusion_count: np.ndarray
    confusion_recall: np.ndarray


class TrainOutput(TypedDict):
    label_to_idx: Dict[str, int]
    idx_to_label: Dict[int, str]
    device: str
    fold_results: List[FoldResult]
    mean_best_val_acc: float
    overall_confusion_count: np.ndarray
    overall_confusion_recall: np.ndarray


@dataclass
class TrainerConfig:
    class_order: Optional[Sequence[str]] = ("LOW", "TARGET", "HIGH")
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
    scheduler_factor: float = 0.7
    scheduler_patience: int = 5
    scheduler_min_learning_rate: float = 1e-6


class CNNTrainer:
    """Cross-validation trainer for the fixed 1D CNN."""

    def __init__(self, config: Optional[TrainerConfig] = None):
        self.config = config or TrainerConfig()
        if self.config.epochs < 1:
            raise ValueError("epochs must be at least 1.")
        if self.config.batch_size < 2:
            raise ValueError("batch_size must be at least 2 because the model uses batch normalization.")
        if self.config.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero.")
        if self.config.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        if not 0 <= self.config.label_smoothing < 1:
            raise ValueError("label_smoothing must satisfy 0 <= value < 1.")
        if self.config.patience < 1:
            raise ValueError("patience must be at least 1.")
        if self.config.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")
        self.device = torch.device(
            self.config.device
            if self.config.device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.label_to_idx: Dict[str, int] = {}
        self.idx_to_label: Dict[int, str] = {}

    def _build_label_mapping(self, cv_folds: Sequence[dict]) -> Dict[str, int]:
        if self.config.class_order is not None:
            return {label: index for index, label in enumerate(self.config.class_order)}

        labels = []
        for fold_data in cv_folds:
            labels.extend(fold_data["y_train"].tolist())
            labels.extend(fold_data["y_val"].tolist())
        return {label: index for index, label in enumerate(sorted(set(labels)))}

    def _encode_labels(self, labels: Iterable[str]) -> np.ndarray:
        return np.asarray([self.label_to_idx[label] for label in labels], dtype=np.int64)

    @staticmethod
    def _run_epoch(
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> Tuple[float, float]:
        is_training = optimizer is not None
        model.train(is_training)
        loss_sum = 0.0
        correct = 0
        sample_count = 0

        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            if is_training:
                optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(is_training):
                logits = model(inputs)
                loss = criterion(logits, labels)
                if is_training:
                    loss.backward()
                    optimizer.step()

            batch_size = inputs.size(0)
            loss_sum += loss.item() * batch_size
            correct += (torch.argmax(logits, dim=1) == labels).sum().item()
            sample_count += batch_size

        return loss_sum / max(sample_count, 1), correct / max(sample_count, 1)

    @torch.no_grad()
    def _collect_predictions(
        self,
        model: nn.Module,
        loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        model.eval()
        true_indices = []
        predicted_indices = []
        probabilities = []

        for inputs, labels in loader:
            logits = model(inputs.to(self.device))
            batch_probabilities = torch.softmax(logits, dim=1)
            true_indices.append(labels.numpy())
            predicted_indices.append(torch.argmax(batch_probabilities, dim=1).cpu().numpy())
            probabilities.append(batch_probabilities.cpu().numpy())

        return (
            np.concatenate(true_indices),
            np.concatenate(predicted_indices),
            np.concatenate(probabilities),
        )

    def _confusion_matrices(
        self,
        true_indices: np.ndarray,
        predicted_indices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        class_count = len(self.label_to_idx)
        counts = np.zeros((class_count, class_count), dtype=np.int64)
        for true_index, predicted_index in zip(true_indices, predicted_indices):
            counts[int(true_index), int(predicted_index)] += 1
        row_totals = counts.sum(axis=1, keepdims=True)
        recall = np.divide(
            counts.astype(np.float64),
            row_totals,
            out=np.zeros_like(counts, dtype=np.float64),
            where=row_totals != 0,
        )
        return counts, recall

    def _train_one_fold(self, fold_data: dict) -> FoldResult:
        fold_id = int(fold_data["fold"])
        x_train = np.asarray(fold_data["X_train"], dtype=np.float32)
        x_val = np.asarray(fold_data["X_val"], dtype=np.float32)
        y_train = self._encode_labels(fold_data["y_train"])
        y_val = self._encode_labels(fold_data["y_val"])
        if len(x_train) < self.config.batch_size:
            raise ValueError(
                f"Fold {fold_id} has {len(x_train)} training samples, fewer than "
                f"batch_size={self.config.batch_size}. Reduce --batch-size or provide more data."
            )

        train_dataset = MicrowaveSignalDataset(
            x_train,
            y_train,
            random_shift_max_points=self.config.random_shift_max_points,
            random_shift_fill_mode=self.config.random_shift_fill_mode,
        )
        validation_dataset = MicrowaveSignalDataset(x_val, y_val)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            drop_last=True,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
        )

        model = OneDCNNClassifier(
            in_channels=x_train.shape[1],
            num_classes=len(self.label_to_idx),
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=self.config.label_smoothing)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=self.config.scheduler_factor,
            patience=self.config.scheduler_patience,
            min_lr=self.config.scheduler_min_learning_rate,
        )

        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        best_validation_accuracy = -1.0
        best_epoch = -1
        best_state = None
        stale_epochs = 0

        for epoch in range(self.config.epochs):
            train_loss, train_accuracy = self._run_epoch(
                model,
                train_loader,
                criterion,
                self.device,
                optimizer,
            )
            validation_loss, validation_accuracy = self._run_epoch(
                model,
                validation_loader,
                criterion,
                self.device,
            )
            scheduler.step(validation_loss)

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_accuracy)
            history["val_loss"].append(validation_loss)
            history["val_acc"].append(validation_accuracy)

            if self.config.verbose:
                current_learning_rate = optimizer.param_groups[0]["lr"]
                print(
                    f"fold={fold_id} epoch={epoch + 1}/{self.config.epochs} "
                    f"lr={current_learning_rate:.6g} train_acc={train_accuracy:.4f} "
                    f"train_loss={train_loss:.4f} val_acc={validation_accuracy:.4f} "
                    f"val_loss={validation_loss:.4f}"
                )

            if validation_accuracy > best_validation_accuracy:
                best_validation_accuracy = validation_accuracy
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= self.config.patience:
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        true_indices, predicted_indices, probabilities = self._collect_predictions(
            model,
            validation_loader,
        )
        confusion_count, confusion_recall = self._confusion_matrices(
            true_indices,
            predicted_indices,
        )
        return FoldResult(
            fold=fold_id,
            model=model,
            best_val_acc=best_validation_accuracy,
            best_epoch=best_epoch,
            history=history,
            y_true_idx=true_indices,
            y_pred_idx=predicted_indices,
            y_prob=probabilities,
            y_true_label=[self.idx_to_label[int(index)] for index in true_indices],
            y_pred_label=[self.idx_to_label[int(index)] for index in predicted_indices],
            confusion_count=confusion_count,
            confusion_recall=confusion_recall,
        )

    def train_cv(self, cv_folds: Sequence[dict]) -> TrainOutput:
        if not cv_folds:
            raise ValueError("cv_folds is empty.")

        self.label_to_idx = self._build_label_mapping(cv_folds)
        self.idx_to_label = {index: label for label, index in self.label_to_idx.items()}
        fold_results = [self._train_one_fold(fold_data) for fold_data in cv_folds]
        all_true = np.concatenate([result.y_true_idx for result in fold_results])
        all_predicted = np.concatenate([result.y_pred_idx for result in fold_results])
        confusion_count, confusion_recall = self._confusion_matrices(all_true, all_predicted)

        return {
            "label_to_idx": self.label_to_idx,
            "idx_to_label": self.idx_to_label,
            "device": str(self.device),
            "fold_results": fold_results,
            "mean_best_val_acc": float(
                np.mean([result.best_val_acc for result in fold_results])
            ),
            "overall_confusion_count": confusion_count,
            "overall_confusion_recall": confusion_recall,
        }

    @torch.no_grad()
    def predict_prob(self, model: nn.Module, inputs: np.ndarray) -> np.ndarray:
        model = model.to(self.device)
        model.eval()
        input_tensor = torch.as_tensor(inputs, dtype=torch.float32, device=self.device)
        return torch.softmax(model(input_tensor), dim=1).cpu().numpy()


def train_1d_cnn_cv(
    cv_folds: Sequence[dict],
    class_order: Optional[Sequence[str]] = ("LOW", "TARGET", "HIGH"),
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.3,
    patience: int = 25,
    random_shift_max_points: int = 5,
    random_shift_fill_mode: str = "wrap",
    device: Optional[str] = None,
    num_workers: int = 0,
    verbose: bool = True,
) -> TrainOutput:
    config = TrainerConfig(
        class_order=class_order,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        patience=patience,
        random_shift_max_points=random_shift_max_points,
        random_shift_fill_mode=random_shift_fill_mode,
        device=device,
        num_workers=num_workers,
        verbose=verbose,
    )
    return CNNTrainer(config).train_cv(cv_folds)


@torch.no_grad()
def predict_prob(
    model: nn.Module,
    inputs: np.ndarray,
    device: Optional[str] = None,
) -> np.ndarray:
    return CNNTrainer(TrainerConfig(device=device)).predict_prob(model, inputs)
