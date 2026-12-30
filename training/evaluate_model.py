import json
import time
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from tqdm import tqdm
from matplotlib.patches import Patch

from config import Config

from core.preprocessing import (
    get_split_names,
    load_pair,
    calculate_change_percentage
)

from training.train_model import (
    predict_probability,
    generate_mask
)


# =========================================================
# CONFIGURATION
# =========================================================

RESULTS_DIR = Path(__file__).resolve().parent / "results"

PREDICTION_DIR = RESULTS_DIR / "predictions"

FIGURE_DIR = RESULTS_DIR / "figures"

PREDICTION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# LOAD TRAINED MODEL
# =========================================================

def load_model():

    model = joblib.load(
        Config.MODEL_PATH
    )

    with Config.MODEL_CONFIG_PATH.open() as file:

        metadata = json.load(file)

    return model, metadata


# =========================================================
# CALCULATE CONFUSION MATRIX COUNTS
# =========================================================

def calculate_counts(truth, prediction):

    tp = int(
        ((truth == 1) & (prediction == 1)).sum()
    )

    tn = int(
        ((truth == 0) & (prediction == 0)).sum()
    )

    fp = int(
        ((truth == 0) & (prediction == 1)).sum()
    )

    fn = int(
        ((truth == 1) & (prediction == 0)).sum()
    )

    return tp, tn, fp, fn


# =========================================================
# CALCULATE EVALUATION METRICS
# =========================================================

def calculate_metrics(tp, tn, fp, fn):

    precision = tp / max(tp + fp, 1)

    recall = tp / max(tp + fn, 1)

    f1 = (2 * tp) / max(
        2 * tp + fp + fn,
        1
    )

    iou = tp / max(
        tp + fp + fn,
        1
    )

    accuracy = (tp + tn) / max(
        tp + tn + fp + fn,
        1
    )

    specificity = tn / max(
        tn + fp,
        1
    )

    false_positive_rate = fp / max(
        fp + tn,
        1
    )

    return {

        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy,
        "specificity": specificity,
        "false_positive_rate": false_positive_rate

    }


# =========================================================
# CREATE PIXEL ERROR MAP
# =========================================================

def create_error_map(truth, prediction):

    height, width = truth.shape

    error_map = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    # True positive - Green

    error_map[
        (truth == 1) & (prediction == 1)
    ] = [34, 197, 94]

    # False positive - Red

    error_map[
        (truth == 0) & (prediction == 1)
    ] = [239, 68, 68]

    # False negative - Blue

    error_map[
        (truth == 1) & (prediction == 0)
    ] = [59, 130, 246]

    return error_map


# =========================================================
# VISUALIZE PREDICTION
# =========================================================

def visualize_prediction(
    filename,
    before,
    after,
    truth,
    prediction,
    probability_map,
    metrics
):

    error_map = create_error_map(
        truth,
        prediction
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 10)
    )

    # Before image

    axes[0, 0].imshow(
        before.astype(np.uint8)
    )

    axes[0, 0].set_title("Before Image")

    # After image

    axes[0, 1].imshow(
        after.astype(np.uint8)
    )

    axes[0, 1].set_title("After Image")

    # Ground truth

    axes[0, 2].imshow(
        truth,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[0, 2].set_title(
        "Ground Truth\n"
        f"{calculate_change_percentage(truth):.2f}% change"
    )

    # Probability heatmap

    heatmap = axes[1, 0].imshow(
        probability_map,
        cmap="inferno",
        vmin=0,
        vmax=1
    )

    axes[1, 0].set_title(
        "Change Probability Heatmap"
    )

    fig.colorbar(
        heatmap,
        ax=axes[1, 0],
        fraction=0.046,
        pad=0.04
    )

    # Predicted mask

    axes[1, 1].imshow(
        prediction,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[1, 1].set_title(
        "Predicted Change Mask\n"
        f"{calculate_change_percentage(prediction):.2f}% change"
    )

    # Error map

    axes[1, 2].imshow(error_map)

    axes[1, 2].set_title(
        "Prediction Error Map"
    )

    for ax in axes.flat:

        ax.axis("off")

    legend = [

        Patch(
            color="#22C55E",
            label="True positive"
        ),

        Patch(
            color="#EF4444",
            label="False positive"
        ),

        Patch(
            color="#3B82F6",
            label="False negative"
        ),

        Patch(
            color="#000000",
            label="True negative"
        )

    ]

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=4
    )

    if truth.sum() == 0 and prediction.sum() == 0:

        score_text = "Correct no-change prediction"

    else:

        score_text = (
            f"F1: {metrics['f1']:.4f} | "
            f"IoU: {metrics['iou']:.4f}"
        )

    fig.suptitle(
        f"GeoReason — {filename}\n{score_text}",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout(
        rect=[0, 0.05, 1, 0.95]
    )

    plt.savefig(
        PREDICTION_DIR / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# CONFUSION MATRIX VISUALIZATION
# =========================================================

def plot_confusion_matrix(tp, tn, fp, fn):

    matrix = np.array([

        [tn, fp],

        [fn, tp]

    ])

    plt.figure(figsize=(8, 6))

    sns.heatmap(

        matrix,

        annot=True,

        fmt="d",

        cmap="Blues",

        xticklabels=[
            "Unchanged",
            "Changed"
        ],

        yticklabels=[
            "Unchanged",
            "Changed"
        ]

    )

    plt.xlabel("Predicted class")

    plt.ylabel("Actual class")

    plt.title(
        "GeoReason — Pixel-Level Confusion Matrix",
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# EVALUATE MODEL
# =========================================================

def evaluate_model():

    model, metadata = load_model()

    threshold = metadata["change_threshold"]

    test_names = get_split_names("test")

    total_tp = 0
    total_tn = 0
    total_fp = 0
    total_fn = 0

    records = []

    print("\nEvaluating trained model...")

    for filename in tqdm(
        test_names,
        desc="Testing"
    ):

        before, after, truth = load_pair(
            filename
        )

        start = time.perf_counter()

        probability_map = predict_probability(
            model,
            before,
            after
        )

        prediction = generate_mask(
            probability_map,
            threshold,
            truth.shape
        )

        elapsed = time.perf_counter() - start

        tp, tn, fp, fn = calculate_counts(
            truth,
            prediction
        )

        total_tp += tp
        total_tn += tn
        total_fp += fp
        total_fn += fn

        metrics = calculate_metrics(
            tp,
            tn,
            fp,
            fn
        )

        actual_change = calculate_change_percentage(
            truth
        )

        predicted_change = calculate_change_percentage(
            prediction
        )

        # F1 and IoU are undefined for two empty masks.

        pair_metrics = metrics.copy()

        if tp + fp + fn == 0:

            pair_metrics["f1"] = np.nan
            pair_metrics["iou"] = np.nan

        if tp + fp == 0:
            pair_metrics["precision"] = np.nan

        if tp + fn == 0:
            pair_metrics["recall"] = np.nan

        records.append({

            "filename": filename,

            "actual_change": actual_change,

            "predicted_change": predicted_change,

            "area_error": abs(
                actual_change - predicted_change
            ),

            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,

            "inference_ms": elapsed * 1000,

            **pair_metrics

        })

        visualize_prediction(
            filename,
            before,
            after,
            truth,
            prediction,
            probability_map,
            metrics
        )

    dataframe = pd.DataFrame(records)

    dataframe.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False
    )

    overall_metrics = calculate_metrics(
        total_tp,
        total_tn,
        total_fp,
        total_fn
    )

    plot_confusion_matrix(
        total_tp,
        total_tn,
        total_fp,
        total_fn
    )

    unchanged = dataframe[
        dataframe["actual_change"] == 0
    ]

    changed = dataframe[
        dataframe["actual_change"] > 0
    ]

    summary = {

        "model": metadata["model_name"],

        "threshold": threshold,

        "test_pairs": len(test_names),

        "changed_pairs": len(changed),

        "unchanged_pairs": len(unchanged),

        "true_positives": total_tp,

        "true_negatives": total_tn,

        "false_positives": total_fp,

        "false_negatives": total_fn,

        "mean_inference_ms": float(
            dataframe["inference_ms"].mean()
        ),

        "mean_area_error": float(
            dataframe["area_error"].mean()
        ),

        "unchanged_pairs_with_any_false_pixels": int(
            (unchanged["fp"] > 0).sum()
        ),

        "unchanged_pairs_above_min_area": int(
            (
                unchanged["predicted_change"]
                >= Config.MIN_CHANGE_AREA * 100
            ).sum()
        ),

        **overall_metrics

    }

    with (
        RESULTS_DIR / "evaluation_summary.json"
    ).open("w") as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    return summary, dataframe


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 70)
    print("GEOREASON MODEL EVALUATION")
    print("=" * 70)

    summary, dataframe = evaluate_model()

    print("\n--- DATASET INFORMATION ---")

    print("Test pairs:", summary["test_pairs"])

    print("Changed pairs:", summary["changed_pairs"])

    print("Unchanged pairs:", summary["unchanged_pairs"])

    print("Threshold:", summary["threshold"])

    print("\n--- CONFUSION MATRIX ---")

    print("True positives:", summary["true_positives"])

    print("True negatives:", summary["true_negatives"])

    print("False positives:", summary["false_positives"])

    print("False negatives:", summary["false_negatives"])

    print("\n--- PERFORMANCE METRICS ---")

    for metric in [

        "precision",

        "recall",

        "f1",

        "iou",

        "accuracy",

        "specificity",

        "false_positive_rate"

    ]:

        print(
            f"{metric:25s}: "
            f"{summary[metric] * 100:.4f}%"
        )

    print("\n--- ADDITIONAL ANALYSIS ---")

    print(
        "Average inference time:",
        round(summary["mean_inference_ms"], 3),
        "ms"
    )

    print(
        "Mean absolute area error:",
        round(summary["mean_area_error"], 4),
        "percentage points"
    )

    print(
        "Unchanged pairs with any false pixels:",
        summary["unchanged_pairs_with_any_false_pixels"]
    )

    print(
        "Unchanged pairs with >= 0.5% predicted change:",
        summary["unchanged_pairs_above_min_area"]
    )

    print("\n--- CHANGED IMAGE RESULTS ---")

    changed = dataframe[
        dataframe["actual_change"] > 0
    ]

    print(

        changed[[

            "filename",

            "actual_change",

            "predicted_change",

            "precision",

            "recall",

            "f1",

            "iou"

        ]].round(4).to_string(index=False)

    )

    print("\n" + "=" * 70)
    print("MODEL EVALUATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":

    main()