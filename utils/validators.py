import warnings

from pathlib import Path

from PIL import Image, UnidentifiedImageError

from config import Config


# =========================================================
# IMAGE VALIDATION CONFIGURATION
# =========================================================

ALLOWED_FORMATS = {
    "PNG",
    "JPEG",
    "WEBP"
}

MAX_IMAGE_PIXELS = 16_000_000

MIN_IMAGE_DIMENSION = 64

MAX_IMAGE_DIMENSION = 8192


# =========================================================
# CUSTOM VALIDATION EXCEPTION
# =========================================================

class ImageValidationError(ValueError):

    pass


# =========================================================
# VALIDATE FILE EXTENSION
# =========================================================

def allowed_file(filename):

    if not filename:

        return False

    extension = Path(filename).suffix.lower().lstrip(".")

    return extension in Config.ALLOWED_EXTENSIONS


# =========================================================
# VALIDATE UPLOADED IMAGE
# =========================================================

def validate_image(file, label="Image"):

    if file is None:

        raise ImageValidationError(
            f"{label} is missing."
        )

    if not file.filename:

        raise ImageValidationError(
            f"{label} filename is empty."
        )

    if not allowed_file(file.filename):

        raise ImageValidationError(
            f"{label} must be PNG, JPG, JPEG or WebP."
        )

    try:

        file.stream.seek(0)

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(file.stream) as image:

                if image.format not in ALLOWED_FORMATS:

                    raise ImageValidationError(
                        f"{label} has an unsupported format."
                    )

                width, height = image.size

                if min(width, height) < MIN_IMAGE_DIMENSION:

                    raise ImageValidationError(
                        f"{label} must be at least "
                        f"{MIN_IMAGE_DIMENSION} pixels "
                        "in each dimension."
                    )

                if max(width, height) > MAX_IMAGE_DIMENSION:

                    raise ImageValidationError(
                        f"{label} dimensions are too large."
                    )

                if width * height > MAX_IMAGE_PIXELS:

                    raise ImageValidationError(
                        f"{label} exceeds 16 megapixels."
                    )

                if getattr(image, "is_animated", False):

                    raise ImageValidationError(
                        f"{label} must be a static image."
                    )

                image_format = image.format

                image.verify()

            file.stream.seek(0)

            with Image.open(file.stream) as exif_image:
                exif = exif_image.getexif()
                if exif and exif.get(274) in (5, 6, 7, 8):
                    width, height = height, width

        return {

            "width": width,

            "height": height,

            "format": image_format,

            "aspect_ratio": width / height

        }

    except ImageValidationError:

        raise

    except (

        UnidentifiedImageError,

        Image.DecompressionBombError,

        Image.DecompressionBombWarning,

        OSError,

        SyntaxError,

        ValueError

    ) as error:

        raise ImageValidationError(

            f"{label} is corrupted, invalid or too large."

        ) from error

    finally:

        file.stream.seek(0)


# =========================================================
# VALIDATE IMAGE PAIR
# =========================================================

def validate_image_pair(before_file, after_file):

    before_info = validate_image(

        before_file,

        "Before image"

    )

    after_info = validate_image(

        after_file,

        "After image"

    )

    before_ratio = before_info["aspect_ratio"]

    after_ratio = after_info["aspect_ratio"]

    ratio_difference = abs(

        before_ratio - after_ratio

    ) / max(before_ratio, after_ratio)

    if ratio_difference > 0.02:

        raise ImageValidationError(

            "Images have different aspect ratios. "

            "Upload images covering the same "

            "geographical extent."

        )

    return {

        "before": before_info,

        "after": after_info

    }