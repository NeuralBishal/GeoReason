import json
import numpy as np

from pathlib import Path
from PIL import Image

from config import Config


# =========================================================
# DATASET PATHS
# =========================================================

DATASET_DIR = Config.RAW_DATA_DIR / "LEVIR-MCI"

INDEX_PATH = (
    Path(__file__).resolve().parent.parent
    / "training"
    / "dataset_index.json"
)


# =========================================================
# LOAD DATASET INDEX
# =========================================================

def load_dataset_index():

    with INDEX_PATH.open("r", encoding="utf-8") as file:

        manifest = json.load(file)

    return manifest["index"]


# =========================================================
# GET IMAGE NAMES FOR A PARTICULAR SPLIT
# =========================================================

def get_split_names(split):

    index = load_dataset_index()

    if split not in index:
        raise ValueError(
            f"Invalid dataset split: {split}"
        )

    names = [
        entry[0].removeprefix("A_")
        for entry in index[split][0]
    ]

    return names


# =========================================================
# LOAD RGB IMAGE
# =========================================================

def load_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        if image.size != Config.IMAGE_SIZE:

            raise ValueError(
                f"Unexpected image size: {image.size}"
            )

        image_array = np.array(
            image,
            dtype=np.float32
        )

    return image_array


# =========================================================
# LOAD GROUND TRUTH MASK
# =========================================================

def load_mask(mask_path):

    mask_path = Path(mask_path)

    if not mask_path.is_file():
        raise FileNotFoundError(mask_path)

    with Image.open(mask_path) as mask:

        mask = mask.convert("L")

        if mask.size != Config.IMAGE_SIZE:

            raise ValueError(
                f"Unexpected mask size: {mask.size}"
            )

        mask_array = np.array(mask)

    binary_mask = (mask_array > 0).astype(np.uint8)

    return binary_mask


# =========================================================
# LOAD COMPLETE IMAGE PAIR
# =========================================================

def load_pair(filename):

    before_path = DATASET_DIR / "A" / f"A_{filename}"

    after_path = DATASET_DIR / "B" / f"B_{filename}"

    mask_path = DATASET_DIR / "label" / f"label_{filename}"

    before = load_image(before_path)

    after = load_image(after_path)

    mask = load_mask(mask_path)

    if before.shape != after.shape:

        raise ValueError(
            f"Image dimension mismatch: {filename}"
        )

    if before.shape[:2] != mask.shape:

        raise ValueError(
            f"Mask dimension mismatch: {filename}"
        )

    return before, after, mask


# =========================================================
# NORMALIZE IMAGE
# =========================================================

def normalize_image(image):

    return image.astype(np.float32) / 255.0


# =========================================================
# CALCULATE ABSOLUTE DIFFERENCE
# =========================================================

def calculate_difference(before, after):

    return np.abs(
        after.astype(np.float32)
        - before.astype(np.float32)
    )


# =========================================================
# CALCULATE CHANGE PERCENTAGE
# =========================================================

def calculate_change_percentage(mask):

    return float(np.mean(mask) * 100)


# =========================================================
# VERIFY DATASET SPLITS
# =========================================================

def verify_splits():

    train = get_split_names("train")
    val = get_split_names("val")
    test = get_split_names("test")

    for names in [train, val, test]:

        if len(names) != len(set(names)):

            raise ValueError(
                "Duplicate filenames within split."
            )

    if set(train) & set(val):

        raise ValueError(
            "Training-validation overlap detected."
        )

    if set(train) & set(test):

        raise ValueError(
            "Training-testing overlap detected."
        )

    if set(val) & set(test):

        raise ValueError(
            "Validation-testing overlap detected."
        )

    return True