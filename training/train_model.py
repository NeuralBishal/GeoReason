import json
import time
import joblib
import sklearn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm import tqdm

from scipy.ndimage import gaussian_filter

from sklearn.ensemble import RandomForestClassifier

from config import Config

from core.preprocessing import (
    get_split_names,
    load_pair,
    verify_splits
)

from core.feature_extraction import (
    extract_features,
    get_feature_names,
    prepare_training_pair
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

THRESHOLDS = [
    0.15,
    0.25,
    0.35,
    0.45,
    0.55
]


# =========================================================
# PREPARE TRAINING DATA
# =========================================================

def prepare_training_data():

    rng = np.random.default_rng(
        Config.RANDOM_STATE
    )

    train_names = get_split_names("train")

    if len(train_names) != Config.TRAINING_PAIRS:

        raise ValueError(
            "Unexpected number of training pairs."
        )

    X_train = []
    y_train = []

    for name in tqdm(
        train_names,
        desc="Extracting training features"
    ):

        before, after, mask = load_pair(name)

        features, labels = prepare_training_pair(
            before,
            after,
            mask
        )

        # Random sampling without replacement

        indices = rng.choice(
            len(labels),
            size=Config.PIXELS_PER_PAIR,
            replace=False
        )

        X_train.append(features[indices])

        y_train.append(labels[indices])

    X_train = np.vstack(X_train)

    y_train = np.concatenate(y_train)

    if len(np.unique(y_train)) != 2:

        raise ValueError(
            "Training data must contain both classes."
        )

    return X_train, y_train


# =========================================================
# TRAIN RANDOM FOREST
# =========================================================

def train_random_forest(X_train, y_train):

    model = RandomForestClassifier(

        n_estimators=Config.N_ESTIMATORS,

        min_samples_leaf=Config.MIN_SAMPLES_LEAF,

        random_state=Config.RANDOM_STATE,

        n_jobs=2,

        class_weight=None

    )

    print("\nTraining Random Forest...")

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = time.perf_counter() - start

    print(
        "Training time:",
        round(training_time, 3),
        "seconds"
    )

    return model, training_time


# =========================================================
# GENERATE CHANGE PROBABILITY MAP
# =========================================================

def predict_probability(model, before, after):

    features = extract_features(
        before,
        after
    )

    probabilities = model.predict_proba(
        features
    )[:, 1]

    stride = Config.FEATURE_STRIDE

    height, width = before[
        ::stride,
        ::stride
    ].shape[:2]

    probability_map = probabilities.reshape(
        height,
        width
    )

    probability_map = gaussian_filter(
        probability_map,
        sigma=Config.GAUSSIAN_SIGMA
    )

    return probability_map


# =========================================================
# CONVERT PROBABILITIES INTO BINARY MASK
# =========================================================

def generate_mask(
    probability_map,
    threshold,
    original_shape
):

    mask = (
        probability_map >= threshold
    ).astype(np.uint8)

    stride = Config.FEATURE_STRIDE

    mask = mask.repeat(
        stride,
        axis=0
    ).repeat(
        stride,
        axis=1
    )

    height, width = original_shape[:2]

    return mask[:height, :width]


# =========================================================
# VALIDATION AND THRESHOLD OPTIMIZATION
# =========================================================

def optimize_threshold(model):

    validation_names = get_split_names("val")

    validation_data = []

    for name in tqdm(
        validation_names,
        desc="Validating model"
    ):

        before, after, ground_truth = load_pair(name)

        probability_map = predict_probability(
            model,
            before,
            after
        )

        validation_data.append(
            (probability_map, ground_truth)
        )

    results = []

    for threshold in THRESHOLDS:

        tp = 0
        fp = 0
        fn = 0
        tn = 0

        for probability_map, truth in validation_data:

            prediction = generate_mask(
                probability_map,
                threshold,
                truth.shape
            )

            tp += int(
                ((prediction == 1) & (truth == 1)).sum()
            )

            fp += int(
                ((prediction == 1) & (truth == 0)).sum()
            )

            fn += int(
                ((prediction == 0) & (truth == 1)).sum()
            )

            tn += int(
                ((prediction == 0) & (truth == 0)).sum()
            )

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

        results.append({

            "threshold": threshold,

            "precision": precision,

            "recall": recall,

            "f1": f1,

            "iou": iou,

            "accuracy": accuracy

        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "validation_results.csv",
        index=False
    )

    best_index = results_df["f1"].idxmax()

    best_threshold = float(
        results_df.loc[best_index, "threshold"]
    )

    return best_threshold, results_df


# =========================================================
# FEATURE IMPORTANCE ANALYSIS
# =========================================================

def analyze_feature_importance(model):

    importance_df = pd.DataFrame({

        "feature": get_feature_names(),

        "importance": model.feature_importances_

    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    )

    importance_df.to_csv(
        RESULTS_DIR / "feature_importance.csv",
        index=False
    )

    top_features = importance_df.head(15)

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    ax.barh(
        top_features["feature"],
        top_features["importance"],
        color="#0F766E"
    )

    ax.invert_yaxis()

    ax.set_xlabel("Impurity-based importance")

    ax.set_title(
        "GeoReason — Top 15 Random Forest Features",
        fontsize=16,
        fontweight="bold"
    )

    ax.grid(
        axis="x",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return importance_df


# =========================================================
# VALIDATION GRAPH
# =========================================================

def plot_threshold_results(results_df):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    metrics = {
        "precision": "#2563EB",
        "recall": "#EA580C",
        "f1": "#059669",
        "iou": "#7C3AED"
    }

    for metric, color in metrics.items():

        ax.plot(
            results_df["threshold"],
            results_df[metric],
            marker="o",
            linewidth=2.5,
            label=metric.upper(),
            color=color
        )

    ax.set_xlabel("Classification threshold")

    ax.set_ylabel("Metric score")

    ax.set_title(
        "Random Forest Threshold Optimization",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xticks(THRESHOLDS)

    ax.set_ylim(0, 1.05)

    ax.grid(alpha=0.3)

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "threshold_optimization.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# SAVE TRAINED MODEL
# =========================================================

def save_model(
    model,
    best_threshold,
    training_time,
    X_train,
    y_train
):

    Config.MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        Config.MODEL_PATH,
        compress=3
    )

    metadata = {

        "model_name": "Random Forest",

        "dataset": "LEVIR-MCI",

        "sklearn_version": sklearn.__version__,

        "numpy_version": np.__version__,

        "training_pairs": Config.TRAINING_PAIRS,

        "training_samples": int(len(y_train)),

        "changed_samples": int(y_train.sum()),

        "feature_count": int(X_train.shape[1]),

        "feature_names": get_feature_names(),

        "n_estimators": Config.N_ESTIMATORS,

        "min_samples_leaf": Config.MIN_SAMPLES_LEAF,

        "random_state": Config.RANDOM_STATE,

        "feature_stride": Config.FEATURE_STRIDE,

        "texture_windows": list(
            Config.TEXTURE_WINDOWS
        ),

        "gaussian_sigma": Config.GAUSSIAN_SIGMA,

        "image_size": list(Config.IMAGE_SIZE),

        "change_threshold": best_threshold,

        "training_time_seconds": training_time

    }

    with Config.MODEL_CONFIG_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nModel saved:", Config.MODEL_PATH)

    print(
        "Configuration saved:",
        Config.MODEL_CONFIG_PATH
    )

    model_size = (
        Config.MODEL_PATH.stat().st_size
        / (1024 ** 2)
    )

    print(
        "Model size:",
        round(model_size, 3),
        "MiB"
    )


# =========================================================
# MAIN TRAINING PIPELINE
# =========================================================

def main():

    print("=" * 70)
    print("GEOREASON RANDOM FOREST TRAINING")
    print("=" * 70)

    Config.initialize_directories()

    verify_splits()

    X_train, y_train = prepare_training_data()

    print("\n--- TRAINING DATA ---")

    print("X shape:", X_train.shape)

    print("Y shape:", y_train.shape)

    print("Data type:", X_train.dtype)

    print("Changed samples:", int(y_train.sum()))

    print(
        "Unchanged samples:",
        len(y_train) - int(y_train.sum())
    )

    print(
        "Changed percentage:",
        round(float(y_train.mean()) * 100, 4),
        "%"
    )

    print(
        "Feature matrix memory:",
        round(X_train.nbytes / (1024 ** 2), 3),
        "MiB"
    )

    model, training_time = train_random_forest(
        X_train,
        y_train
    )

    print("\n--- MODEL INFORMATION ---")

    print("Number of trees:", len(model.estimators_))

    print("Number of features:", model.n_features_in_)

    print("Classes:", model.classes_)

    best_threshold, results_df = optimize_threshold(
        model
    )

    print("\n--- VALIDATION RESULTS ---")

    print(
        results_df.round(4).to_string(index=False)
    )

    print("\nBest threshold:", best_threshold)

    importance_df = analyze_feature_importance(
        model
    )

    print("\n--- TOP 10 IMPORTANT FEATURES ---")

    print(
        importance_df.head(10)
        .round(6)
        .to_string(index=False)
    )

    plot_threshold_results(results_df)

    save_model(
        model,
        best_threshold,
        training_time,
        X_train,
        y_train
    )

    # Verify model serialization

    loaded_model = joblib.load(
        Config.MODEL_PATH
    )

    original_predictions = model.predict_proba(
        X_train[:100]
    )

    loaded_predictions = loaded_model.predict_proba(
        X_train[:100]
    )

    if not np.allclose(
        original_predictions,
        loaded_predictions
    ):

        raise RuntimeError(
            "Model serialization verification failed."
        )

    print("\nModel serialization verified.")

    print("\n" + "=" * 70)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()