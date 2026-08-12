"""Segmentation metrics (mIoU, aAcc, mAcc) matching mmsegmentation's ``IoUMetric``."""

from __future__ import annotations

import numpy as np

__all__ = ["ConfusionMatrix", "confusion_matrix", "iou_from_confusion"]


def confusion_matrix(
    prediction: np.ndarray,
    target: np.ndarray,
    num_classes: int,
    *,
    ignore_index: int = 255,
) -> np.ndarray:
    """Accumulate a ``[num_classes, num_classes]`` matrix (rows = ground truth)."""
    prediction = np.asarray(prediction).reshape(-1)
    target = np.asarray(target).reshape(-1)
    valid = target != ignore_index
    indices = target[valid].astype(np.int64) * num_classes + prediction[valid].astype(np.int64)
    counts = np.bincount(indices, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def iou_from_confusion(matrix: np.ndarray) -> dict[str, np.ndarray | float]:
    """Derive per-class IoU/accuracy and the aggregate metrics.

    Classes that never appear in the ground truth and are never predicted yield
    ``nan`` and are excluded from the means, as ``IoUMetric`` does.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    intersection = np.diag(matrix)
    ground_truth = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    union = ground_truth + predicted - intersection

    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, intersection / union, np.nan)
        accuracy = np.where(ground_truth > 0, intersection / ground_truth, np.nan)

    total = matrix.sum()
    return {
        "IoU": iou,
        "Acc": accuracy,
        "mIoU": float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else float("nan"),
        "mAcc": float(np.nanmean(accuracy)) if np.any(~np.isnan(accuracy)) else float("nan"),
        "aAcc": float(intersection.sum() / total) if total > 0 else float("nan"),
    }


class ConfusionMatrix:
    """Incremental confusion-matrix accumulator."""

    def __init__(self, num_classes: int, *, ignore_index: int = 255) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, prediction: np.ndarray, target: np.ndarray) -> None:
        self.matrix += confusion_matrix(
            prediction, target, self.num_classes, ignore_index=self.ignore_index
        )

    def compute(self) -> dict[str, np.ndarray | float]:
        return iou_from_confusion(self.matrix)

    def reset(self) -> None:
        self.matrix[:] = 0
