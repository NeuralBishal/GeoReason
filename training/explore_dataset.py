import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from core.preprocessing import (
    get_split_names,
    load_pair,
    calculate_difference,
    calculate_change_percentage,
    verify_splits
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

SPLITS = ["train", "val", "test"]

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11
})


# =========================================================
# COLLECT DATASET STATISTICS
# =========================================================

def collect_statistics():

    records = []

    for split in SPLITS:

        names = get_split_names(split)

        for name in names:

            before, after, mask = load_pair(name)

            difference = calculate_difference(
                before,
                after
            )

            changed_pixels = int(mask.sum())

            total_pixels = int(mask.size)

            records.append({

                "filename": name,

                "split": split,

                "changed_pixels": changed_pixels,

                "unchanged_pixels":
                    total_pixels - changed_pixels,

                "total_pixels": total_pixels,

                "change_percentage":
                    calculate_change_percentage(mask),

                "mean_difference":
                    float(difference.mean()),

                "has_change":
                    changed_pixels > 0

            })

    dataframe = pd.DataFrame(records)

    dataframe.to_csv(
        RESULTS_DIR / "dataset_statistics.csv",
        index=False
    )

    return dataframe


# =========================================================
# VISUALIZE SAMPLE IMAGE PAIRS
# =========================================================

def visualize_samples(dataframe):

    training = dataframe[
        dataframe["split"] == "train"
    ]

    changed = training[
        training["has_change"]
    ].sort_values("change_percentage")

    unchanged = training[
        ~training["has_change"]
    ]

    samples = [

        unchanged.iloc[0],

        changed.iloc[0],

        changed.iloc[len(changed) // 2],

        changed.iloc[-1]

    ]

    fig, axes = plt.subplots(
        4,
        4,
        figsize=(16, 15)
    )

    titles = [
        "Before",
        "After",
        "Absolute Difference",
        "Ground Truth"
    ]

    for column, title in enumerate(titles):

        axes[0, column].set_title(
            title,
            fontsize=15,
            fontweight="bold"
        )

    for row, sample in enumerate(samples):

        before, after, mask = load_pair(
            sample["filename"]
        )

        difference = calculate_difference(
            before,
            after
        )

        axes[row, 0].imshow(
            before.astype(np.uint8)
        )

        axes[row, 1].imshow(
            after.astype(np.uint8)
        )

        axes[row, 2].imshow(
            difference.astype(np.uint8)
        )

        axes[row, 3].imshow(
            mask,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        percentage = sample["change_percentage"]

        axes[row, 0].set_ylabel(
            f"Change: {percentage:.2f}%",
            fontsize=12,
            fontweight="bold"
        )

        for column in range(4):

            axes[row, column].grid(False)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])

    fig.suptitle(
        "GeoReason — Satellite Image Change Analysis",
        fontsize=20,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "satellite_comparison.png",
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# IMAGE-LEVEL CLASS DISTRIBUTION
# =========================================================

def plot_image_distribution(dataframe):

    summary = []

    for split in SPLITS:

        subset = dataframe[
            dataframe["split"] == split
        ]

        changed = int(subset["has_change"].sum())

        unchanged = len(subset) - changed

        summary.append([changed, unchanged])

    summary = np.array(summary)

    x = np.arange(len(SPLITS))

    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(
        x - width / 2,
        summary[:, 0],
        width,
        label="Changed",
        color="#0F766E"
    )

    bars2 = ax.bar(
        x + width / 2,
        summary[:, 1],
        width,
        label="Unchanged",
        color="#94A3B8"
    )

    ax.bar_label(bars1, padding=4)
    ax.bar_label(bars2, padding=4)

    ax.set_xticks(x)

    ax.set_xticklabels([
        "Training",
        "Validation",
        "Testing"
    ])

    ax.set_ylabel("Number of image pairs")

    ax.set_title(
        "Image-Level Class Distribution",
        fontweight="bold"
    )

    ax.legend()

    ax.set_ylim(
        0,
        summary.max() * 1.2
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "image_distribution.png",
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# PIXEL-LEVEL CLASS DISTRIBUTION
# =========================================================

def plot_pixel_distribution(dataframe):

    changed = []

    for split in SPLITS:

        subset = dataframe[
            dataframe["split"] == split
        ]

        percentage = (
            subset["changed_pixels"].sum()
            / subset["total_pixels"].sum()
        ) * 100

        changed.append(percentage)

    changed = np.array(changed)

    unchanged = 100 - changed

    labels = [
        "Training",
        "Validation",
        "Testing"
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        labels,
        changed,
        color="#DC2626",
        label="Changed pixels"
    )

    ax.barh(
        labels,
        unchanged,
        left=changed,
        color="#CBD5E1",
        label="Unchanged pixels"
    )

    for i, value in enumerate(changed):

        ax.text(
            value + 1,
            i,
            f"{value:.2f}% changed",
            va="center",
            fontweight="bold",
            color="#991B1B"
        )

        ax.text(
            95,
            i,
            f"{100-value:.2f}%",
            va="center",
            ha="right",
            fontweight="bold"
        )

    ax.set_xlim(0, 100)

    ax.set_xlabel("Percentage of pixels")

    ax.set_title(
        "Pixel-Level Class Imbalance",
        fontweight="bold"
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "pixel_distribution.png",
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# CHANGE AREA DISTRIBUTION
# =========================================================

def plot_change_distribution(dataframe):

    fig, ax = plt.subplots(figsize=(12, 6))

    sns.histplot(
        data=dataframe,
        x="change_percentage",
        hue="split",
        bins=20,
        multiple="stack",
        palette={
            "train": "#0F766E",
            "val": "#F59E0B",
            "test": "#6366F1"
        },
        ax=ax
    )

    ax.set_xlabel("Ground-truth change area (%)")

    ax.set_ylabel("Number of image pairs")

    ax.set_title(
        "Distribution of Annotated Change Areas",
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "change_distribution.png",
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# MAIN FUNCTION
# =========================================================

def main():

    print("=" * 65)
    print("GEOREASON EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    verify_splits()

    print("\nCollecting dataset statistics...")

    dataframe = collect_statistics()

    print("\nDataset shape:", dataframe.shape)

    print("\nDataset preview:")

    print(dataframe.head().to_string(index=False))

    print("\nStatistical summary:")

    print(
        dataframe.groupby("split")[
            "change_percentage"
        ].describe().round(3)
    )

    print("\nGenerating satellite comparisons...")

    visualize_samples(dataframe)

    print("Generating image distribution...")

    plot_image_distribution(dataframe)

    print("Generating pixel distribution...")

    plot_pixel_distribution(dataframe)

    print("Generating change area distribution...")

    plot_change_distribution(dataframe)

    print("\n" + "=" * 65)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("Total image pairs:", len(dataframe))

    print(
        "Changed pairs:",
        int(dataframe["has_change"].sum())
    )

    print(
        "Unchanged pairs:",
        int((~dataframe["has_change"]).sum())
    )

    print("Results directory:", RESULTS_DIR)

    print("Figures directory:", FIGURE_DIR)


if __name__ == "__main__":
    main()