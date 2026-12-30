import io
import time
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm import tqdm

from scipy.ndimage import gaussian_filter

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier
)

from sklearn.linear_model import LogisticRegression

from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import make_pipeline

from config import Config

from core.preprocessing import (
    get_split_names,
    load_pair,
    verify_splits
)

from training.train_model import (
    prepare_training_data,
    predict_probability,
    generate_mask,
    THRESHOLDS
)

from training.evaluate_model import (
    calculate_counts,
    calculate_metrics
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
# DEFINE MACHINE LEARNING MODELS
# =========================================================

def get_models():

    models = {

        "Logistic Regression": make_pipeline(

            StandardScaler(),

            LogisticRegression(
                max_iter=1000,
                random_state=Config.RANDOM_STATE
            )

        ),

        "Extra Trees": ExtraTreesClassifier(

            n_estimators=Config.N_ESTIMATORS,

            min_samples_leaf=Config.MIN_SAMPLES_LEAF,

            random_state=Config.RANDOM_STATE,

            n_jobs=2

        ),

        "Random Forest": RandomForestClassifier(

            n_estimators=Config.N_ESTIMATORS,

            min_samples_leaf=Config.MIN_SAMPLES_LEAF,

            random_state=Config.RANDOM_STATE,

            n_jobs=2

        ),

        "Weighted Random Forest": RandomForestClassifier(

            n_estimators=Config.N_ESTIMATORS,

            min_samples_leaf=Config.MIN_SAMPLES_LEAF,

            random_state=Config.RANDOM_STATE,

            class_weight="balanced",

            n_jobs=2

        )

    }

    return models


# =========================================================
# TRADITIONAL PIXEL DIFFERENCE BASELINE
# =========================================================

def pixel_difference(before, after):

    difference = np.abs(
        after - before
    )

    difference = difference.mean(axis=2)

    difference = gaussian_filter(
        difference,
        sigma=Config.GAUSSIAN_SIGMA
    )

    # Convert intensity difference to 0-1 scale

    return difference / 255.0


# =========================================================
# GENERATE SCORE MAP
# =========================================================

def get_score_map(model, before, after):

    if model is None:

        return pixel_difference(
            before,
            after
        )

    return predict_probability(
        model,
        before,
        after
    )


# =========================================================
# GENERATE BINARY PREDICTION
# =========================================================

def get_prediction(
    model,
    score_map,
    threshold,
    original_shape
):

    if model is None:

        return (
            score_map >= threshold
        ).astype(np.uint8)

    return generate_mask(
        score_map,
        threshold,
        original_shape
    )


# =========================================================
# OPTIMIZE VALIDATION THRESHOLD
# =========================================================

def select_threshold(model):

    validation_names = get_split_names("val")

    validation_data = []

    for filename in validation_names:

        before, after, truth = load_pair(
            filename
        )

        score_map = get_score_map(
            model,
            before,
            after
        )

        validation_data.append(
            (score_map, truth)
        )

    # Pixel difference scores are not calibrated probabilities.

    if model is None:

        thresholds = np.arange(
            0.05,
            0.81,
            0.05
        )

    else:

        thresholds = THRESHOLDS

    best_f1 = -1

    best_threshold = None

    for threshold in thresholds:

        tp = tn = fp = fn = 0

        for score_map, truth in validation_data:

            prediction = get_prediction(
                model,
                score_map,
                threshold,
                truth.shape
            )

            a, b, c, d = calculate_counts(
                truth,
                prediction
            )

            tp += a
            tn += b
            fp += c
            fn += d

        metrics = calculate_metrics(
            tp,
            tn,
            fp,
            fn
        )

        if metrics["f1"] > best_f1:

            best_f1 = metrics["f1"]

            best_threshold = float(threshold)

    return best_threshold, best_f1


# =========================================================
# CALCULATE MODEL SIZE
# =========================================================

def calculate_model_size(model):

    if model is None:

        return 0.0

    buffer = io.BytesIO()

    joblib.dump(
        model,
        buffer,
        compress=3
    )

    return buffer.tell() / (1024 ** 2)


# =========================================================
# TEST MODEL
# =========================================================

def test_model(model, threshold):

    test_names = get_split_names("test")

    tp = tn = fp = fn = 0

    inference_times = []

    false_alarm_pairs = 0

    for filename in test_names:

        before, after, truth = load_pair(
            filename
        )

        start = time.perf_counter()

        score_map = get_score_map(
            model,
            before,
            after
        )

        prediction = get_prediction(
            model,
            score_map,
            threshold,
            truth.shape
        )

        elapsed = time.perf_counter() - start

        inference_times.append(
            elapsed * 1000
        )

        a, b, c, d = calculate_counts(
            truth,
            prediction
        )

        tp += a
        tn += b
        fp += c
        fn += d

        if (
            truth.sum() == 0
            and prediction.mean() >= Config.MIN_CHANGE_AREA
        ):

            false_alarm_pairs += 1

    metrics = calculate_metrics(
        tp,
        tn,
        fp,
        fn
    )

    metrics["inference_ms"] = float(
        np.mean(inference_times)
    )

    metrics["false_alarm_pairs"] = false_alarm_pairs

    return metrics


# =========================================================
# RUN COMPLETE EXPERIMENT
# =========================================================

def run_comparison():

    print("\nPreparing common training data...")

    X_train, y_train = prepare_training_data()

    models = {

        "Pixel Difference": None,

        **get_models()

    }

    records = []

    for name, model in models.items():

        print("\n" + "=" * 65)

        print("Evaluating:", name)

        print("=" * 65)

        training_time = 0.0

        if model is not None:

            start = time.perf_counter()

            model.fit(
                X_train,
                y_train
            )

            training_time = (
                time.perf_counter() - start
            )

        threshold, validation_f1 = select_threshold(
            model
        )

        metrics = test_model(
            model,
            threshold
        )

        model_size = calculate_model_size(
            model
        )

        record = {

            "model": name,

            "threshold": threshold,

            "validation_f1": validation_f1,

            "training_seconds": training_time,

            "model_size_mib": model_size,

            **metrics

        }

        records.append(record)

        print("Best threshold:", round(threshold, 4))

        print("Validation F1:", round(validation_f1, 4))

        print("Test F1:", round(metrics["f1"], 4))

        print("Test IoU:", round(metrics["iou"], 4))

        print(
            "Precision:",
            round(metrics["precision"], 4)
        )

        print(
            "Recall:",
            round(metrics["recall"], 4)
        )

        print(
            "Training time:",
            round(training_time, 3),
            "seconds"
        )

        print(
            "Inference time:",
            round(metrics["inference_ms"], 3),
            "ms"
        )

        print(
            "Model size:",
            round(model_size, 3),
            "MiB"
        )

        print(
            "False alarm pairs:",
            metrics["false_alarm_pairs"]
        )

    dataframe = pd.DataFrame(records)

    dataframe = dataframe.sort_values(
        "f1",
        ascending=False
    ).reset_index(drop=True)

    dataframe.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False
    )

    return dataframe


# =========================================================
# PERFORMANCE COMPARISON GRAPH
# =========================================================

def plot_performance(dataframe):

    metrics = [
        "precision",
        "recall",
        "f1",
        "iou"
    ]

    colors = [
        "#2563EB",
        "#F59E0B",
        "#059669",
        "#7C3AED"
    ]

    x = np.arange(len(dataframe))

    width = 0.2

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    for i, metric in enumerate(metrics):

        bars = ax.bar(

            x + (i - 1.5) * width,

            dataframe[metric] * 100,

            width,

            label=metric.upper(),

            color=colors[i]

        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=8
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        dataframe["model"],
        rotation=12
    )

    ax.set_ylabel("Performance (%)")

    ax.set_ylim(0, 110)

    ax.set_title(
        "GeoReason — Change Detection Algorithm Comparison",
        fontsize=16,
        fontweight="bold"
    )

    ax.legend(
        ncol=4,
        loc="upper center"
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# COMPUTATIONAL COST GRAPH
# =========================================================

def plot_computational_cost(dataframe):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(20, 7)
    )

    settings = [

        (
            "training_seconds",
            "Training Time (seconds)",
            "#2563EB"
        ),

        (
            "inference_ms",
            "Inference Time (ms)",
            "#059669"
        ),

        (
            "model_size_mib",
            "Model Size (MiB)",
            "#7C3AED"
        )

    ]

    for ax, (column, title, color) in zip(
        axes,
        settings
    ):

        bars = ax.barh(
            dataframe["model"],
            dataframe[column],
            color=color
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3
        )

        ax.set_title(
            title,
            fontweight="bold"
        )

        ax.invert_yaxis()

        ax.set_xlim(
            0,
            max(dataframe[column].max() * 1.3, 1)
        )

        ax.grid(
            axis="x",
            alpha=0.25
        )

    fig.suptitle(
        "GeoReason — Computational Efficiency",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "computational_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 75)
    print("GEOREASON ALGORITHM COMPARISON")
    print("=" * 75)

    verify_splits()

    dataframe = run_comparison()

    plot_performance(dataframe)

    plot_computational_cost(dataframe)

    print("\n" + "=" * 75)
    print("FINAL MODEL COMPARISON")
    print("=" * 75)

    print(

        dataframe[[

            "model",

            "threshold",

            "precision",

            "recall",

            "f1",

            "iou",

            "accuracy"

        ]].round(4).to_string(index=False)

    )

    print("\n--- COMPUTATIONAL PERFORMANCE ---")

    print(

        dataframe[[

            "model",

            "training_seconds",

            "inference_ms",

            "model_size_mib",

            "false_alarm_pairs"

        ]].round(4).to_string(index=False)

    )

    print("\n--- HIGHEST DEVELOPMENT TEST F1 ---")

    print("Model:", dataframe.iloc[0]["model"])

    print(
        "F1 Score:",
        round(dataframe.iloc[0]["f1"] * 100, 3),
        "%"
    )

    print(
        "IoU:",
        round(dataframe.iloc[0]["iou"] * 100, 3),
        "%"
    )

    print("\nComparison completed successfully!")


if __name__ == "__main__":

    main()