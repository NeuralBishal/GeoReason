import io
import base64

import numpy as np

from PIL import Image, ImageOps

from config import Config

from utils.validators import (
    ImageValidationError,
    validate_image_pair
)


# =========================================================
# PROCESS UPLOADED IMAGE
# =========================================================

def process_uploaded_image(file):

    file.stream.seek(0)

    try:

        with Image.open(file.stream) as image:

            image = ImageOps.exif_transpose(image)

            image = image.convert("RGB")

            if image.size != Config.IMAGE_SIZE:

                image = image.resize(

                    Config.IMAGE_SIZE,

                    Image.Resampling.LANCZOS

                )

            array = np.array(

                image,

                dtype=np.float32

            )

        return array

    except (OSError, ValueError) as error:

        raise ImageValidationError(

            "Unable to decode uploaded image."

        ) from error

    finally:

        file.stream.seek(0)


# =========================================================
# PROCESS UPLOADED IMAGE PAIR
# =========================================================

def process_image_pair(before_file, after_file):

    metadata = validate_image_pair(

        before_file,

        after_file

    )

    before = process_uploaded_image(
        before_file
    )

    after = process_uploaded_image(
        after_file
    )

    if before.shape != after.shape:

        raise ImageValidationError(
            "Processed image dimensions do not match."
        )

    return before, after, metadata


# =========================================================
# CONVERT NUMPY ARRAY TO PNG DATA URL
# =========================================================

def array_to_base64(array):

    array = np.asarray(array)

    array = np.clip(
        array,
        0,
        255
    ).astype(np.uint8)

    image = Image.fromarray(array)

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return f"data:image/png;base64,{encoded}"


# =========================================================
# GENERATE BINARY MASK VISUALIZATION
# =========================================================

def mask_to_base64(mask):

    visualization = (

        mask.astype(np.uint8) * 255

    )

    return array_to_base64(
        visualization
    )


# =========================================================
# GENERATE CHANGE OVERLAY
# =========================================================

def generate_overlay(
    image,
    mask,
    color=(16, 220, 150),
    alpha=0.5
):

    if not 0 <= alpha <= 1:

        raise ValueError(
            "Alpha must be between 0 and 1."
        )

    overlay = image.astype(
        np.float32
    ).copy()

    selected = mask.astype(bool)

    overlay[selected] = (

        (1 - alpha) * overlay[selected]

        + alpha * np.array(
            color,
            dtype=np.float32
        )

    )

    return np.clip(

        overlay,

        0,

        255

    ).astype(np.uint8)


# =========================================================
# GENERATE COLOUR HEATMAP
# =========================================================

def generate_heatmap(values, colormap="inferno"):

    from matplotlib import colormaps

    values = np.asarray(
        values,
        dtype=np.float32
    )

    values = np.clip(
        values,
        0,
        1
    )

    cmap = colormaps[colormap]

    rgb = cmap(values)[:, :, :3]

    return (
        rgb * 255
    ).astype(np.uint8)


# =========================================================
# GENERATE ALL DASHBOARD VISUALIZATIONS
# =========================================================

def generate_visualizations(before, after, result, overlay=None):

    mask = result["mask"]

    probability = result["probability_map"]

    agreement = result["agreement_map"]

    if overlay is None:

        overlay = generate_overlay(

            after,

            mask

        )

    probability_heatmap = generate_heatmap(

        probability,

        colormap="inferno"

    )

    agreement_heatmap = generate_heatmap(

        agreement,

        colormap="viridis"

    )

    difference = np.abs(

        after.astype(np.float32)

        - before.astype(np.float32)

    )

    return {

        "before": array_to_base64(before),

        "after": array_to_base64(after),

        "mask": mask_to_base64(mask),

        "overlay": array_to_base64(overlay),

        "probability_heatmap":
            array_to_base64(probability_heatmap),

        "agreement_heatmap":
            array_to_base64(agreement_heatmap),

        "difference": array_to_base64(difference)

    }