import json
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm import tqdm

from config import Config

from core.preprocessing import (
    get_split_names,
    load_pair
)

from core.perturbation import (
    generate_multiscale_perturbations,
    create_valid_region
)

from training.train_model import (
    predict_probability,
    generate_mask
)

from training.evaluate_model import (
    calculate_counts,
    calculate_metrics
)


# =========================================================
# EXPERIMENT CONFIGURATION
# =========================================================

SHIFTS = (1, 2, 4, 8)

COMMON_MARGIN = max(SHIFTS)

RESULTS_DIR = Path(__file__).resolve().parent / "results"

FIGURE_DIR = RESULTS_DIR / "figures"

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# LOAD MODEL
# =========================================================

def load_detector():

    model = joblib.load(Config.MODEL_PATH)

    with Config.MODEL_CONFIG_PATH.open() as file:

        metadata = json.load(file)

    return model, metadata["change_threshold"]


# =========================================================
# CHANGE DETECTION
# =========================================================

def detect_change(model, before, after, threshold):

    probability_map = predict_probability(
        model,
        before,
        after
    )

    prediction = generate_mask(
        probability_map,
        threshold,
        before.shape
    )

    return prediction


# =========================================================
# CALCULATE PREDICTION AGREEMENT
# =========================================================

def mask_agreement(original, shifted):

    intersection = np.logical_and(
        original,
        shifted
    ).sum()

    union = np.logical_or(
        original,
        shifted
    ).sum()

    if union == 0:
        return np.nan

    return float(intersection / union)


# =========================================================
# IDENTIFY DOMINANT SPATIAL LOCATION
# =========================================================

def get_dominant_location(mask):

    fraction = mask.mean()

    if fraction < Config.MIN_CHANGE_AREA:
        return None

    rows = np.array_split(
        mask,
        Config.GRID_SIZE,
        axis=0
    )

    counts = []

    for row in rows:

        columns = np.array_split(
            row,
            Config.GRID_SIZE,
            axis=1
        )

        for column in columns:

            counts.append(
                int(column.sum())
            )

    return int(np.argmax(counts))


# =========================================================
# EVALUATE ONE IMAGE PAIR
# =========================================================

def evaluate_pair(
    model,
    threshold,
    filename
):

    before, after, truth = load_pair(
        filename
    )

    variants = generate_multiscale_perturbations(
        after,
        shifts=SHIFTS
    )

    valid = create_valid_region(
        truth.shape,
        COMMON_MARGIN
    )

    margin = COMMON_MARGIN

    original = detect_change(
        model,
        before,
        after,
        threshold
    )

    original_valid = original[valid]

    original_interior = original[
        margin:-margin,
        margin:-margin
    ]

    original_location = get_dominant_location(
        original_interior
    )

    original_area = float(
        original_valid.mean() * 100
    )

    truth_valid = truth[valid]

    records = []

    for name, item in variants.items():

        if name == "original":

            prediction = original

        else:

            prediction = detect_change(
                model,
                before,
                item["image"],
                threshold
            )

        prediction_valid = prediction[valid]

        prediction_interior = prediction[
            margin:-margin,
            margin:-margin
        ]

        tp, tn, fp, fn = calculate_counts(
            truth_valid,
            prediction_valid
        )

        agreement = mask_agreement(
            original_valid,
            prediction_valid
        )

        predicted_area = float(
            prediction_valid.mean() * 100
        )

        area_variation = abs(
            predicted_area - original_area
        )

        shifted_location = get_dominant_location(
            prediction_interior
        )

        # Only evaluate location consistency when
        # the original prediction has a location.

        if original_location is None:

            location_match = np.nan

        else:

            location_match = int(
                shifted_location == original_location
            )

        false_alarm = int(

            truth.sum() == 0

            and prediction_valid.mean()
            >= Config.MIN_CHANGE_AREA

        )

        records.append({

            "filename": filename,

            "variant": name,

            "magnitude": item["magnitude"],

            "dx": item["dx"],

            "dy": item["dy"],

            "tp": tp,

            "tn": tn,

            "fp": fp,

            "fn": fn,

            "original_area": original_area,

            "predicted_area": predicted_area,

            "area_variation": area_variation,

            "mask_agreement": agreement,

            "original_location": original_location,

            "shifted_location": shifted_location,

            "location_match": location_match,

            "has_change": bool(truth.sum() > 0),

            "false_alarm": false_alarm

        })

    return records


# =========================================================
# SUMMARIZE ROBUSTNESS RESULTS
# =========================================================

def summarize_results(dataframe):

    summary = []

    for magnitude in [0, *SHIFTS]:

        subset = dataframe[
            dataframe["magnitude"] == magnitude
        ]

        tp = int(subset["tp"].sum())

        tn = int(subset["tn"].sum())

        fp = int(subset["fp"].sum())

        fn = int(subset["fn"].sum())

        metrics = calculate_metrics(
            tp, tn, fp, fn
        )

        changed = subset[
            subset["has_change"]
        ]

        unchanged = subset[
            ~subset["has_change"]
        ]

        location_results = changed[
            "location_match"
        ].dropna()

        agreement = changed[
            "mask_agreement"
        ].mean()

        spatial_consistency = (
            location_results.mean()
        )

        area_variation = changed[
            "area_variation"
        ].mean()

        false_alarm_rate = unchanged[
            "false_alarm"
        ].mean()

        summary.append({

            "shift_pixels": magnitude,

            "predictions": len(subset),

            "precision": metrics["precision"],

            "recall": metrics["recall"],

            "f1": metrics["f1"],

            "iou": metrics["iou"],

            "mask_agreement": agreement,

            "spatial_consistency":
                spatial_consistency,

            "location_evaluations":
                len(location_results),

            "area_variation_pp":
                area_variation,

            "false_alarm_rate":
                false_alarm_rate

        })

    summary_df = pd.DataFrame(summary)

    baseline_f1 = summary_df.iloc[0]["f1"]

    summary_df["f1_drop_pp"] = (

        baseline_f1 - summary_df["f1"]

    ) * 100

    return summary_df


# =========================================================
# VISUALIZE ROBUSTNESS
# =========================================================

def plot_robustness(summary):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 11)
    )

    x = summary["shift_pixels"]

    # Detection performance

    for metric, color in [

        ("f1", "#059669"),

        ("iou", "#2563EB"),

        ("precision", "#9333EA"),

        ("recall", "#EA580C")

    ]:

        axes[0, 0].plot(

            x,

            summary[metric] * 100,

            marker="o",

            linewidth=2.5,

            color=color,

            label=metric.upper()

        )

    axes[0, 0].set_title(
        "Detection Performance"
    )

    axes[0, 0].set_ylabel("Score (%)")

    axes[0, 0].legend()

    # Prediction consistency

    axes[0, 1].plot(

        x,

        summary["mask_agreement"] * 100,

        marker="o",

        linewidth=2.5,

        color="#2563EB",

        label="Mask agreement IoU"

    )

    axes[0, 1].plot(

        x,

        summary["spatial_consistency"] * 100,

        marker="s",

        linewidth=2.5,

        color="#059669",

        label="Spatial consistency"

    )

    axes[0, 1].set_title(
        "Prediction Stability"
    )

    axes[0, 1].set_ylabel("Agreement (%)")

    axes[0, 1].legend()

    # Change area variation

    axes[1, 0].bar(

        x.astype(str),

        summary["area_variation_pp"],

        color="#F59E0B"

    )

    axes[1, 0].set_title(
        "Mean Absolute Change Area Variation"
    )

    axes[1, 0].set_ylabel(
        "Percentage points"
    )

    # False alarms

    axes[1, 1].bar(

        x.astype(str),

        summary["false_alarm_rate"] * 100,

        color="#DC2626"

    )

    axes[1, 1].set_title(
        "False Alarm Rate on Unchanged Scenes"
    )

    axes[1, 1].set_ylabel(
        "False alarm rate (%)"
    )

    for ax in axes.flat:

        ax.set_xlabel(
            "Spatial shift (pixels)"
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

    axes[0, 0].set_xticks(x)

    axes[0, 1].set_xticks(x)

    axes[0, 0].set_ylim(0, 105)

    axes[0, 1].set_ylim(0, 105)

    fig.suptitle(

        "GeoReason — Spatial Perturbation Robustness",

        fontsize=18,

        fontweight="bold"

    )

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "robustness_analysis.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


# =========================================================
# MAIN EXPERIMENT
# =========================================================

def main():

    print("=" * 80)

    print("GEOREASON SPATIAL ROBUSTNESS EXPERIMENT")

    print("=" * 80)

    model, threshold = load_detector()

    test_names = get_split_names("test")

    print("\nModel: Random Forest")

    print("Threshold:", threshold)

    print("Test pairs:", len(test_names))

    print("Shift magnitudes:", SHIFTS)

    print("Common border margin:", COMMON_MARGIN)

    print(
        "Expected predictions:",
        len(test_names) * (1 + 4 * len(SHIFTS))
    )

    records = []

    for filename in tqdm(

        test_names,

        desc="Robustness experiment"

    ):

        pair_records = evaluate_pair(

            model,

            threshold,

            filename

        )

        records.extend(pair_records)

    dataframe = pd.DataFrame(records)

    expected = len(test_names) * (
        1 + 4 * len(SHIFTS)
    )

    assert len(dataframe) == expected

    summary = summarize_results(
        dataframe
    )

    dataframe.to_csv(

        RESULTS_DIR / "robustness_detailed.csv",

        index=False

    )

    summary.to_csv(

        RESULTS_DIR / "robustness_summary.csv",

        index=False

    )

    plot_robustness(summary)

    print("\n" + "=" * 80)

    print("DETECTION PERFORMANCE")

    print("=" * 80)

    print(

        summary[[

            "shift_pixels",

            "predictions",

            "precision",

            "recall",

            "f1",

            "iou",

            "f1_drop_pp"

        ]].round(4).to_string(index=False)

    )

    print("\n" + "=" * 80)

    print("SPATIAL STABILITY RESULTS")

    print("=" * 80)

    print(

        summary[[

            "shift_pixels",

            "mask_agreement",

            "spatial_consistency",

            "location_evaluations",

            "area_variation_pp",

            "false_alarm_rate"

        ]].round(4).to_string(index=False)

    )

    print("\nTotal predictions:", len(dataframe))

    print("Results saved to:", RESULTS_DIR)

    print("\nRobustness experiment completed!")


if __name__ == "__main__":

    main()