import numpy as np

from collections import Counter

from config import Config


# =========================================================
# SPATIAL REGION DEFINITIONS
# =========================================================

CELL_NAMES = {

    0: "upper left",

    1: "upper centre",

    2: "upper right",

    3: "middle left",

    4: "centre",

    5: "middle right",

    6: "lower left",

    7: "lower centre",

    8: "lower right"

}


ROW_NAMES = {

    0: "upper portion",

    1: "middle horizontal portion",

    2: "lower portion"

}


COLUMN_NAMES = {

    0: "left portion",

    1: "central vertical portion",

    2: "right portion"

}


# =========================================================
# VALIDATE BINARY MASK
# =========================================================

def validate_mask(mask):

    mask = np.asarray(mask)

    if mask.ndim != 2:

        raise ValueError(
            "Expected a two-dimensional change mask."
        )

    if min(mask.shape) < 3:

        raise ValueError(
            "Mask is too small for a 3x3 grid."
        )

    if not np.isin(mask, [0, 1]).all():

        raise ValueError(
            "Mask must contain binary values."
        )

    return mask.astype(np.uint8, copy=False)


# =========================================================
# CALCULATE SPATIAL GRID
# =========================================================

def calculate_grid(mask):

    mask = validate_mask(mask)

    rows = np.array_split(
        mask,
        3,
        axis=0
    )

    grid = np.zeros(
        (3, 3),
        dtype=np.int64
    )

    for row_index, row in enumerate(rows):

        columns = np.array_split(
            row,
            3,
            axis=1
        )

        for column_index, column in enumerate(columns):

            grid[row_index, column_index] = (
                int(column.sum())
            )

    return grid


# =========================================================
# IDENTIFY DOMINANT CELL
# =========================================================

def get_dominant_cell(
    mask,
    min_area=Config.MIN_CHANGE_AREA,
    max_area=Config.MAX_CHANGE_AREA
):

    mask = validate_mask(mask)

    fraction = float(mask.mean())

    if fraction < min_area:

        return None

    if fraction > max_area:

        return None

    if mask.sum() == 0:

        return None

    grid = calculate_grid(mask)

    return int(np.argmax(grid))


# =========================================================
# GRID EVIDENCE
# =========================================================

def get_grid_evidence(mask, active_share_threshold=10.0):

    mask = validate_mask(mask)

    grid = calculate_grid(mask)

    total_changed = int(mask.sum())

    fraction = float(mask.mean())

    dominant_cell = get_dominant_cell(mask)

    if total_changed > 0:

        distribution = (
            grid / total_changed
        ) * 100

    else:

        distribution = np.zeros(
            (3, 3),
            dtype=float
        )

    active_cells = []

    if total_changed > 0:

        for cell_index in range(9):

            row_idx, col_idx = divmod(cell_index, 3)

            cell_pixels = int(grid[row_idx, col_idx])

            share = float(distribution[row_idx, col_idx])

            if cell_pixels > 0 and share >= active_share_threshold:

                active_cells.append({

                    "cell": cell_index,

                    "location": CELL_NAMES[cell_index],

                    "changed_pixels": cell_pixels,

                    "share_percentage": round(share, 2)

                })

        active_cells.sort(
            key=lambda item: item["changed_pixels"],
            reverse=True
        )

    return {

        "change_percentage": fraction * 100,

        "changed_pixels": total_changed,

        "grid_counts": grid.tolist(),

        "grid_distribution": distribution.tolist(),

        "dominant_cell": dominant_cell,

        "dominant_location":
            CELL_NAMES.get(dominant_cell),

        "active_cells": active_cells,

        "active_locations": [
            item["location"] for item in active_cells
        ],

        "eligible": dominant_cell is not None

    }


# =========================================================
# SPATIAL STABILITY VOTING
# =========================================================

def spatial_vote(
    votes,
    threshold=Config.VOTING_THRESHOLD
):

    if len(votes) != 5:

        raise ValueError(
            "Expected exactly five predictions."
        )

    if threshold not in (3, 4, 5):

        raise ValueError(
            "Voting threshold must be 3, 4 or 5."
        )

    valid_votes = []

    for vote in votes:

        if vote is None:

            continue

        if not isinstance(vote, (int, np.integer)):

            raise ValueError(
                "Invalid spatial vote."
            )

        if not 0 <= vote <= 8:

            raise ValueError(
                "Cell must be between 0 and 8."
            )

        valid_votes.append(int(vote))

    total_votes = len(votes)

    result = {

        "decision": "review",

        "location": None,

        "cell": None,

        "row": None,

        "column": None,

        "votes": [
            None if v is None else int(v)
            for v in votes
        ],

        "valid_votes": len(valid_votes),

        "total_votes": total_votes,

        "supporting_votes": 0,

        "stability": 0.0,

        "review_required": True,

        "reason": ""

    }

    # Insufficient usable predictions

    if len(valid_votes) < threshold:

        result["reason"] = (
            "Insufficient predictions within "
            "the permitted change-area range."
        )

        return result

    # -----------------------------------------------------
    # LEVEL 1 - EXACT GRID CELL
    # -----------------------------------------------------

    cell_counts = Counter(valid_votes)

    best_cell, cell_count = (
        cell_counts.most_common(1)[0]
    )

    if cell_count >= threshold:

        result.update({

            "decision": "exact",

            "location": CELL_NAMES[best_cell],

            "cell": best_cell,

            "supporting_votes": cell_count,

            "stability": cell_count / total_votes,

            "review_required": False,

            "reason": (
                "Consistent dominant grid location "
                "under spatial perturbations."
            )

        })

        return result

    # -----------------------------------------------------
    # LEVEL 2 - ROW OR COLUMN
    # -----------------------------------------------------

    row_votes = [

        cell // 3

        for cell in valid_votes

    ]

    column_votes = [

        cell % 3

        for cell in valid_votes

    ]

    row_counts = Counter(row_votes)

    column_counts = Counter(column_votes)

    best_row, row_count = (
        row_counts.most_common(1)[0]
    )

    best_column, column_count = (
        column_counts.most_common(1)[0]
    )

    if (
        row_count >= threshold
        and row_count >= column_count
    ):

        result.update({

            "decision": "regional",

            "location": ROW_NAMES[best_row],

            "row": best_row,

            "supporting_votes": row_count,

            "stability": row_count / total_votes,

            "review_required": False,

            "reason": (
                "Broad horizontal region is stable. "
                "Exact grid cell is uncertain."
            )

        })

        return result

    if column_count >= threshold:

        result.update({

            "decision": "regional",

            "location": COLUMN_NAMES[best_column],

            "column": best_column,

            "supporting_votes": column_count,

            "stability": column_count / total_votes,

            "review_required": False,

            "reason": (
                "Broad vertical region is stable. "
                "Exact grid cell is uncertain."
            )

        })

        return result

    # -----------------------------------------------------
    # LEVEL 3 - ABSTENTION
    # -----------------------------------------------------

    strongest_support = max(
        cell_count,
        row_count,
        column_count
    )

    result.update({

        "supporting_votes": strongest_support,

        "stability": strongest_support / total_votes,

        "reason": (
            "Spatial predictions are inconsistent. "
            "Human review is recommended."
        )

    })

    return result


# =========================================================
# COMPLETE MASK-BASED VOTING PIPELINE
# =========================================================

def vote_from_masks(
    masks,
    threshold=Config.VOTING_THRESHOLD
):

    if len(masks) != 5:

        raise ValueError(
            "Expected five change masks."
        )

    masks = [
        validate_mask(mask)
        for mask in masks
    ]

    if len({mask.shape for mask in masks}) != 1:

        raise ValueError(
            "All masks must have identical dimensions."
        )

    evidence = [

        get_grid_evidence(mask)

        for mask in masks

    ]

    votes = [

        item["dominant_cell"]

        for item in evidence

    ]

    result = spatial_vote(
        votes,
        threshold
    )

    areas = [

        item["change_percentage"]

        for item in evidence

    ]

    result.update({

        "original_change_percentage": areas[0],

        "mean_change_percentage": float(
            np.mean(areas)
        ),

        "change_area_std": float(
            np.std(areas)
        ),

        "change_areas": areas,

        "grid_evidence": evidence,

        "active_cells": evidence[0]["active_cells"],

        "active_locations": evidence[0]["active_locations"]

    })

    return result