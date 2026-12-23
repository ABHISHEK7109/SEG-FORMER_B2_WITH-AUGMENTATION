import numpy as np
import pandas as pd


EPSILON = 1e-7

SEGMENTATION_METRICS = [
    "Dice",
    "IoU",
    "Precision",
    "Recall"
]


def calculate_binary_metrics(prediction, target):
    """Calculate binary segmentation metrics for one image."""

    pred = prediction == 1
    true = target == 1

    intersection = (pred & true).sum().item()
    union = (pred | true).sum().item()

    pred_count = pred.sum().item()
    target_count = true.sum().item()

    return {
        "Dice": (2 * intersection) /
                (pred_count + target_count + EPSILON),

        "IoU": intersection /
               (union + EPSILON),

        "Precision": intersection /
                     (pred_count + EPSILON),

        "Recall": intersection /
                  (target_count + EPSILON),

        "intersection": intersection,
        "union": union,
        "pred_count": pred_count,
        "target_count": target_count
    }


def create_case_metrics(image_results):
    """Average image metrics grouped by patient case."""

    return (
        image_results.groupby("Case")[SEGMENTATION_METRICS]
        .mean()
        .reset_index()
    )


def create_fold_summary(
    fold,
    best_epoch,
    best_validation_dice,
    image_results,
    test_loss,
    total_intersection,
    total_union,
    total_pred,
    total_target
):
    """Create the fold summary using the original experiment definitions."""

    case_results = create_case_metrics(image_results)

    summary = {
        "fold": int(fold),
        "best_epoch": int(best_epoch),
        "best_validation_dice": float(best_validation_dice),
        "test_images": len(image_results),
        "test_cases": int(image_results["Case"].nunique()),
        "test_loss": float(test_loss),

        "global_dice": (
            2 * total_intersection /
            (total_pred + total_target + EPSILON)
        ),

        "global_iou": (
            total_intersection /
            (total_union + EPSILON)
        )
    }

    for metric in SEGMENTATION_METRICS:
        name = metric.lower()

        summary[f"mean_image_{name}"] = float(
            image_results[metric].mean()
        )

        summary[f"std_image_{name}"] = float(
            image_results[metric].std()
        )

        summary[f"mean_case_{name}"] = float(
            case_results[metric].mean()
        )

    return summary, case_results


def aggregate_fold_summaries(fold_summaries):
    """Calculate mean and sample standard deviation across folds."""

    metrics = [
        "best_validation_dice",
        "test_loss",
        "global_dice",
        "global_iou",
        "mean_image_dice",
        "mean_image_iou",
        "mean_image_precision",
        "mean_image_recall",
        "mean_case_dice",
        "mean_case_iou",
        "mean_case_precision",
        "mean_case_recall"
    ]

    fold_df = pd.DataFrame(fold_summaries)

    aggregate = {}

    for metric in metrics:
        aggregate[metric] = {
            "mean": float(fold_df[metric].mean()),
            "std": float(fold_df[metric].std(ddof=1))
        }

    return aggregate, fold_df
