import numpy as np

from config import Config


# =========================================================
# SHIFT IMAGE USING REFLECTION PADDING
# =========================================================

def shift_image(image, dx=0, dy=0):

    if image.ndim != 3:

        raise ValueError(
            "Expected an RGB image."
        )

    if image.shape[2] != 3:

        raise ValueError(
            "Image must contain three channels."
        )

    if not isinstance(dx, (int, np.integer)):

        raise TypeError(
            "Horizontal shift must be an integer."
        )

    if not isinstance(dy, (int, np.integer)):

        raise TypeError(
            "Vertical shift must be an integer."
        )

    height, width = image.shape[:2]

    if abs(dx) >= width or abs(dy) >= height:

        raise ValueError(
            "Shift exceeds image dimensions."
        )

    if dx == 0 and dy == 0:

        return image.copy()

    # Calculate required padding

    pad_x = abs(dx)

    pad_y = abs(dy)

    # Reflect surrounding pixels at image boundaries

    padded = np.pad(

        image,

        (
            (pad_y, pad_y),
            (pad_x, pad_x),
            (0, 0)
        ),

        mode="reflect"

    )

    # Calculate crop coordinates

    start_y = pad_y - dy

    start_x = pad_x - dx

    shifted = padded[

        start_y:start_y + height,

        start_x:start_x + width,

        :

    ]

    return shifted.copy()


# =========================================================
# GENERATE PERTURBATION DIRECTIONS
# =========================================================

def get_shift_directions(shift):

    if not isinstance(shift, (int, np.integer)):

        raise TypeError(
            "Shift magnitude must be an integer."
        )

    if shift <= 0:

        raise ValueError(
            "Shift magnitude must be positive."
        )

    return {

        "left": (-shift, 0),

        "right": (shift, 0),

        "up": (0, -shift),

        "down": (0, shift)

    }


# =========================================================
# GENERATE FIVE IMAGE VARIANTS
# =========================================================

def generate_perturbations(
    image,
    shift=Config.PERTURBATION_SHIFT
):

    variants = {

        "original": image.copy()

    }

    directions = get_shift_directions(
        shift
    )

    for name, (dx, dy) in directions.items():

        variants[name] = shift_image(

            image,

            dx=dx,

            dy=dy

        )

    return variants


# =========================================================
# GENERATE MULTISCALE PERTURBATIONS
# =========================================================

def generate_multiscale_perturbations(
    image,
    shifts=(1, 2, 4, 8)
):

    variants = {

        "original": {

            "image": image.copy(),

            "dx": 0,

            "dy": 0,

            "magnitude": 0

        }

    }

    for magnitude in shifts:

        directions = get_shift_directions(
            magnitude
        )

        for direction, (dx, dy) in directions.items():

            name = f"{direction}_{magnitude}px"

            variants[name] = {

                "image": shift_image(
                    image,
                    dx=dx,
                    dy=dy
                ),

                "dx": dx,

                "dy": dy,

                "magnitude": magnitude

            }

    return variants


# =========================================================
# VALID REGION MASK
# =========================================================

def create_valid_region(image_shape, margin):

    height, width = image_shape[:2]

    if not isinstance(margin, (int, np.integer)):

        raise TypeError(
            "Margin must be an integer."
        )

    if margin < 0:

        raise ValueError(
            "Margin cannot be negative."
        )

    if 2 * margin >= min(height, width):

        raise ValueError(
            "Margin is too large."
        )

    valid = np.zeros(
        (height, width),
        dtype=bool
    )

    if margin == 0:

        valid[:] = True

    else:

        valid[
            margin:-margin,
            margin:-margin
        ] = True

    return valid