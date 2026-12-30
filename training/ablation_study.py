import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from config import Config

from core.preprocessing import verify_splits

from core.feature_extraction import get_feature_names

from training.train_model import prepare_training_data

from training.compare_models import (
    select_threshold,
    test_model
)


# =========================================================
# CONFIGURATION
# =========================================================

RESULTS_DIR = Path(__file__).resolve().parent / "results"

FIGURE_DIR = RESULTS_DIR / "figures"

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# DEFINE FEATURE COMBINATIONS
# =========================================================

def get_feature_groups():

    names = get_feature_names()

    if len(names) != 33:
        raise ValueError("Expected exactly 33 features.")

    groups = {

        "Before Only": list(range(0, 11)),

        "After Only": list(range(11, 22)),

        "Difference Only": list(range(22, 33)),

        "Before + After": list(range(0, 22)),

        "RGB Only": [
            0, 1, 2,
            11, 12, 13,
            22, 23, 24
        ],

        "Texture Only": [

            5, 6, 7, 8, 9, 10,

            16, 17, 18, 19, 20, 21,

            27, 28, 29, 30, 31, 32

        ],

        "All Features": list(range(33))

    }

    return groups


# =========================================================
# FEATURE SELECTION WRAPPER
# =========================================================

class FeatureSubsetModel:

    def __init__(self, model, feature_indices):

        self.model = model

        self.feature_indices = feature_indices

    def predict_proba(self, features):

        selected_features = features[
            :,
            self.feature_indices
        ]

        return self.model.predict_proba(
            selected_features
        )


# =========================================================
# CREATE RANDOM FOREST
# =========================================================

def create_model():

    return RandomForestClassifier(

        n_estimators=Config.N_ESTIMATORS,

        min_samples_leaf=Config.MIN_SAMPLES_LEAF,

        random_state=Config.RANDOM_STATE,

        n_jobs=2,

        class_weight=None

    )


# =========================================================
# TRAIN AND EVALUATE ONE FEATURE GROUP
# =========================================================

def evaluate_feature_group(
    group_name,
    indices,
    X_train,
    y_train
):

    print("\n" + "=" * 65)

    print("Experiment:", group_name)

    print("Number of features:", len(indices))

    print("=" * 65)

    selected_X = X_train[:, indices]

    model = create_model()

    start = time.perf_counter()

    model.fit(
        selected_X,
        y_train
    )

    training_time = (
        time.perf_counter() - start
    )

    # Select the same feature subset during inference.

    wrapped_model = FeatureSubsetModel(
        model,
        indices
    )

    threshold, validation_f1 = select_threshold(
        wrapped_model
    )

    metrics = test_model(
        wrapped_model,
        threshold
    )

    result = {

        "experiment": group_name,

        "feature_count": len(indices),

        "threshold": threshold,

        "validation_f1": validation_f1,

        "training_seconds": training_time,

        **metrics

    }

    print("Best threshold:", threshold)

    print(
        "Validation F1:",
        round(validation_f1, 4)
    )

    print(
        "Test F1:",
        round(metrics["f1"], 4)
    )

    print(
        "Test IoU:",
        round(metrics["iou"], 4)
    )

    print(
        "Precision:",
        round(metrics["precision"], 4)
    )

    print(
        "Recall:",
        round(metrics["recall"], 4)
    )

    print(
        "False alarm pairs:",
        metrics["false_alarm_pairs"]
    )

    print(
        "Training time:",
        round(training_time, 3),
        "seconds"
    )

    return result


# =========================================================
# RUN COMPLETE ABLATION STUDY
# =========================================================

def run_ablation():

    print("\nPreparing common training dataset...")

    X_train, y_train = prepare_training_data()

    groups = get_feature_groups()

    records = []

    for group_name, indices in groups.items():

        result = evaluate_feature_group(
            group_name,
            indices,
            X_train,
            y_train
        )

        records.append(result)

    dataframe = pd.DataFrame(records)

    full_f1 = dataframe.loc[
        dataframe["experiment"] == "All Features",
        "f1"
    ].iloc[0]

    dataframe["f1_drop_pp"] = (
        full_f1 - dataframe["f1"]
    ) * 100

    dataframe.to_csv(
        RESULTS_DIR / "ablation_results.csv",
        index=False
    )

    return dataframe


# =========================================================
# PLOT ABLATION PERFORMANCE
# =========================================================

def plot_ablation(dataframe):

    x = np.arange(len(dataframe))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    bars1 = ax.bar(

        x - width / 2,

        dataframe["f1"] * 100,

        width,

        label="F1 Score",

        color="#059669"

    )

    bars2 = ax.bar(

        x + width / 2,

        dataframe["iou"] * 100,

        width,

        label="IoU",

        color="#2563EB"

    )

    ax.bar_label(
        bars1,
        fmt="%.2f",
        padding=4
    )

    ax.bar_label(
        bars2,
        fmt="%.2f",
        padding=4
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        dataframe["experiment"],
        rotation=15
    )

    ax.set_ylabel("Performance (%)")

    ax.set_ylim(0, 110)

    ax.set_title(
        "GeoReason — Feature Ablation Study",
        fontsize=17,
        fontweight="bold"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "ablation_study.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# PLOT PERFORMANCE DROP
# =========================================================

def plot_feature_contribution(dataframe):

    comparison = dataframe[
        dataframe["experiment"] != "All Features"
    ].copy()

    comparison = comparison.sort_values(
        "f1_drop_pp",
        ascending=False
    )

    colors = [

        "#DC2626" if value >= 0 else "#059669"

        for value in comparison["f1_drop_pp"]

    ]

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    bars = ax.barh(

        comparison["experiment"],

        comparison["f1_drop_pp"],

        color=colors

    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1
    )

    ax.invert_yaxis()

    ax.margins(x=0.2)

    ax.set_xlabel(
        "F1 decrease relative to all features "
        "(percentage points)"
    )

    ax.set_title(
        "GeoReason — Effect of Feature Removal",
        fontsize=16,
        fontweight="bold"
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "feature_contribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 75)

    print("GEOREASON FEATURE ABLATION STUDY")

    print("=" * 75)

    verify_splits()

    dataframe = run_ablation()

    plot_ablation(dataframe)

    plot_feature_contribution(dataframe)

    print("\n" + "=" * 75)

    print("FINAL ABLATION RESULTS")

    print("=" * 75)

    print(

        dataframe[[

            "experiment",

            "feature_count",

            "threshold",

            "precision",

            "recall",

            "f1",

            "iou",

            "f1_drop_pp"

        ]].round(4).to_string(index=False)

    )

    print("\n--- FALSE ALARM ANALYSIS ---")

    print(

        dataframe[[

            "experiment",

            "false_alarm_pairs"

        ]].to_string(index=False)

    )

    best = dataframe.loc[
        dataframe["f1"].idxmax()
    ]

    print("\n--- BEST DEVELOPMENT TEST RESULT ---")

    print("Feature group:", best["experiment"])

    print("Feature count:", best["feature_count"])

    print(
        "F1 Score:",
        round(best["f1"] * 100, 3),
        "%"
    )

    print(
        "IoU:",
        round(best["iou"] * 100, 3),
        "%"
    )

    print("\nAblation study completed successfully!")


if __name__ == "__main__":

    main()