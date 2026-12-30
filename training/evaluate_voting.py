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
    generate_perturbations
)

from core.spatial_voting import (
    CELL_NAMES,
    calculate_grid,
    vote_from_masks
)

from training.train_model import (
    predict_probability,
    generate_mask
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

METHODS = [
    "Baseline",
    "Exact Voting",
    "Adaptive Voting"
]


# =========================================================
# LOAD TRAINED DETECTOR
# =========================================================

def load_detector():

    model = joblib.load(
        Config.MODEL_PATH
    )

    with Config.MODEL_CONFIG_PATH.open() as file:

        metadata = json.load(file)

    return model, metadata["change_threshold"]


# =========================================================
# IDENTIFY GROUND-TRUTH LOCATIONS
# =========================================================

def get_ground_truth_cells(mask):

    if mask.sum() == 0:

        return []

    grid = calculate_grid(mask)

    flattened = grid.ravel()

    maximum = flattened.max()

    cells = np.flatnonzero(
        flattened == maximum
    )

    return [
        int(cell)
        for cell in cells
    ]


# =========================================================
# GENERATE FIVE PREDICTION MASKS
# =========================================================

def generate_prediction_masks(
    model,
    before,
    after,
    threshold
):

    variants = generate_perturbations(
        after,
        shift=Config.PERTURBATION_SHIFT
    )

    masks = []

    for image in variants.values():

        probability_map = predict_probability(
            model,
            before,
            image
        )

        prediction = generate_mask(
            probability_map,
            threshold,
            before.shape
        )

        masks.append(prediction)

    return masks


# =========================================================
# BASELINE LOCALIZATION
# =========================================================

def baseline_decision(voting_result):

    cell = voting_result["votes"][0]

    if cell is None:

        return {

            "decision": "review",
            "location": None,
            "cell": None,
            "row": None,
            "column": None

        }

    return {

        "decision": "exact",
        "location": CELL_NAMES[cell],
        "cell": cell,
        "row": None,
        "column": None

    }


# =========================================================
# EXACT VOTING ONLY
# =========================================================

def exact_voting_decision(voting_result):

    if voting_result["decision"] == "exact":

        return voting_result

    return {

        "decision": "review",
        "location": None,
        "cell": None,
        "row": None,
        "column": None

    }


# =========================================================
# CHECK LOCALIZATION CORRECTNESS
# =========================================================

def evaluate_location(result, truth_cells):

    decision = result["decision"]

    if decision == "review":

        return None

    # An unchanged image should not receive
    # a positive change-location claim.

    if not truth_cells:

        return False

    if decision == "exact":

        return result["cell"] in truth_cells

    if decision == "regional":

        if result["row"] is not None:

            return any(

                cell // 3 == result["row"]

                for cell in truth_cells

            )

        if result["column"] is not None:

            return any(

                cell % 3 == result["column"]

                for cell in truth_cells

            )

    return False


# =========================================================
# EVALUATE ONE SATELLITE IMAGE PAIR
# =========================================================

def evaluate_pair(
    model,
    threshold,
    filename
):

    before, after, truth = load_pair(
        filename
    )

    truth_cells = get_ground_truth_cells(
        truth
    )

    masks = generate_prediction_masks(

        model,
        before,
        after,
        threshold

    )

    voting_result = vote_from_masks(
        masks
    )

    methods = {

        "Baseline": baseline_decision(
            voting_result
        ),

        "Exact Voting": exact_voting_decision(
            voting_result
        ),

        "Adaptive Voting": voting_result

    }

    records = []

    for method, result in methods.items():

        correct = evaluate_location(
            result,
            truth_cells
        )

        decision = result["decision"]

        answered = decision != "review"

        record = {

            "filename": filename,

            "method": method,

            "has_change": bool(truth_cells),

            "ground_truth_cells": str(truth_cells),

            "ground_truth_location": ", ".join(

                CELL_NAMES[cell]
                for cell in truth_cells

            ) if truth_cells else "No annotated change",

            "decision": decision,

            "predicted_location": result["location"],

            "answered": answered,

            "correct": correct,

            "correct_answer": correct is True,

            "incorrect_answer": correct is False,

            "false_location_claim": (
                answered and not truth_cells
            ),

            "votes": str(voting_result["votes"]),

            "stability": (
                voting_result["stability"]
                if method == "Adaptive Voting"
                else np.nan
            ),

            "predicted_change_percentage":
                voting_result["original_change_percentage"],

            "change_area_std":
                voting_result["change_area_std"]

        }

        records.append(record)

    return records


# =========================================================
# SAFE PERCENTAGE CALCULATION
# =========================================================

def percentage(numerator, denominator):

    if denominator == 0:

        return np.nan

    return 100 * numerator / denominator


# =========================================================
# SUMMARIZE EVALUATION
# =========================================================

def summarize_results(dataframe):

    records = []

    for method in METHODS:

        subset = dataframe[
            dataframe["method"] == method
        ]

        changed = subset[
            subset["has_change"]
        ]

        unchanged = subset[
            ~subset["has_change"]
        ]

        answered = subset[
            subset["answered"]
        ]

        exact = subset[
            subset["decision"] == "exact"
        ]

        regional = subset[
            subset["decision"] == "regional"
        ]

        review = subset[
            subset["decision"] == "review"
        ]

        correct = int(
            subset["correct_answer"].sum()
        )

        incorrect = int(
            subset["incorrect_answer"].sum()
        )

        changed_answered = int(
            changed["answered"].sum()
        )

        false_claims = int(
            unchanged["answered"].sum()
        )

        record = {

            "method": method,

            "total_pairs": len(subset),

            "changed_pairs": len(changed),

            "unchanged_pairs": len(unchanged),

            "answered": len(answered),

            "exact_answers": len(exact),

            "regional_answers": len(regional),

            "review": len(review),

            "correct": correct,

            "incorrect": incorrect,

            "false_location_claims": false_claims,

            "answered_accuracy": percentage(
                correct,
                len(answered)
            ),

            "exact_accuracy": percentage(
                int(exact["correct_answer"].sum()),
                len(exact)
            ),

            "regional_accuracy": percentage(
                int(regional["correct_answer"].sum()),
                len(regional)
            ),

            "changed_coverage": percentage(
                changed_answered,
                len(changed)
            ),

            "correct_localization_yield": percentage(
                correct,
                len(changed)
            ),

            "abstention_rate": percentage(
                len(review),
                len(subset)
            ),

            "false_location_rate": percentage(
                false_claims,
                len(unchanged)
            )

        }

        records.append(record)

    return pd.DataFrame(records)


# =========================================================
# PLOT METHOD COMPARISON
# =========================================================

def plot_voting_results(summary):

    x = np.arange(len(summary))

    width = 0.25

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(17, 7)
    )

    metrics = [

        (
            "answered_accuracy",
            "Answered accuracy",
            "#2563EB"
        ),

        (
            "changed_coverage",
            "Changed-scene coverage",
            "#059669"
        ),

        (
            "correct_localization_yield",
            "Correct localization yield",
            "#7C3AED"
        )

    ]

    for i, (metric, label, color) in enumerate(metrics):

        bars = axes[0].bar(

            x + (i - 1) * width,

            summary[metric],

            width,

            label=label,

            color=color

        )

        axes[0].bar_label(

            bars,

            fmt="%.1f",

            padding=3

        )

    axes[0].set_xticks(x)

    axes[0].set_xticklabels(
        summary["method"]
    )

    axes[0].set_ylim(0, 115)

    axes[0].set_ylabel("Percentage (%)")

    axes[0].set_title(
        "Localization Reliability"
    )

    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.25)
    )

    # Decision distribution

    bottom = np.zeros(len(summary))

    for column, label, color in [

        ("exact_answers", "Exact", "#059669"),

        ("regional_answers", "Regional", "#2563EB"),

        ("review", "Review", "#F59E0B")

    ]:

        values = summary[column].to_numpy()

        bars = axes[1].bar(

            x,

            values,

            bottom=bottom,

            label=label,

            color=color

        )

        axes[1].bar_label(

            bars,

            labels=[

                str(v) if v > 0 else ""

                for v in values

            ],

            label_type="center"

        )

        bottom = bottom + values

    axes[1].set_xticks(x)

    axes[1].set_xticklabels(
        summary["method"]
    )

    axes[1].set_ylabel(
        "Number of image pairs"
    )

    axes[1].set_title(
        "Decision Distribution"
    )

    axes[1].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=3
    )

    fig.suptitle(

        "GeoReason — Spatial Stability Voting Evaluation",

        fontsize=18,

        fontweight="bold"

    )

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "voting_comparison.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


# =========================================================
# MAIN EXPERIMENT
# =========================================================

def main():

    print("=" * 80)

    print("GEOREASON SPATIAL VOTING EVALUATION")

    print("=" * 80)

    model, threshold = load_detector()

    test_names = get_split_names("test")

    print("Model: Random Forest")

    print("Detection threshold:", threshold)

    print("Voting threshold:", Config.VOTING_THRESHOLD)

    print("Perturbation:", Config.PERTURBATION_SHIFT)

    print("Test pairs:", len(test_names))

    print("Total predictions:", len(test_names) * 5)

    records = []

    for filename in tqdm(

        test_names,

        desc="Evaluating spatial voting"

    ):

        records.extend(

            evaluate_pair(
                model,
                threshold,
                filename
            )

        )

    dataframe = pd.DataFrame(records)

    assert len(dataframe) == len(test_names) * 3

    summary = summarize_results(
        dataframe
    )

    dataframe.to_csv(

        RESULTS_DIR / "voting_detailed.csv",

        index=False

    )

    summary.to_csv(

        RESULTS_DIR / "voting_summary.csv",

        index=False

    )

    plot_voting_results(summary)

    print("\n" + "=" * 80)

    print("DECISION DISTRIBUTION")

    print("=" * 80)

    print(

        summary[[

            "method",

            "answered",

            "exact_answers",

            "regional_answers",

            "review",

            "correct",

            "incorrect",

            "false_location_claims"

        ]].to_string(index=False)

    )

    print("\n" + "=" * 80)

    print("LOCALIZATION PERFORMANCE (%)")

    print("=" * 80)

    print(

        summary[[

            "method",

            "answered_accuracy",

            "changed_coverage",

            "correct_localization_yield",

            "abstention_rate",

            "false_location_rate"

        ]].round(3).to_string(index=False)

    )

    print("\n" + "=" * 80)

    print("ADAPTIVE VOTING ON CHANGED SCENES")

    print("=" * 80)

    changed = dataframe[

        (dataframe["method"] == "Adaptive Voting")

        & dataframe["has_change"]

    ]

    print(

        changed[[

            "filename",

            "ground_truth_location",

            "predicted_location",

            "decision",

            "votes",

            "stability",

            "correct"

        ]].to_string(index=False)

    )

    print("\nResults saved:", RESULTS_DIR)

    print("\nVoting evaluation completed!")


if __name__ == "__main__":

    main()