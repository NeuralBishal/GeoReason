import numpy as np

from scipy.ndimage import uniform_filter

from config import Config


# =========================================================
# FEATURE NAMES
# =========================================================

def get_feature_names():

    feature_names = []

    representations = [
        "before",
        "after",
        "difference"
    ]

    for representation in representations:

        feature_names.extend([

            f"{representation}_red",

            f"{representation}_green",

            f"{representation}_blue",

            f"{representation}_channel_range",

            f"{representation}_green_minus_red"

        ])

        for window in Config.TEXTURE_WINDOWS:

            feature_names.extend([

                f"{representation}_mean_{window}",

                f"{representation}_std_{window}"

            ])

    return feature_names


# =========================================================
# LOCAL STATISTICAL FEATURES
# =========================================================

def calculate_local_statistics(gray_image, window):

    local_mean = uniform_filter(
        gray_image,
        size=window
    )

    local_squared_mean = uniform_filter(
        gray_image ** 2,
        size=window
    )

    variance = local_squared_mean - local_mean ** 2

    variance = np.maximum(variance, 0)

    local_std = np.sqrt(variance)

    return local_mean, local_std


# =========================================================
# EXTRACT FEATURES FROM ONE REPRESENTATION
# =========================================================

def extract_image_features(image):

    image = image.astype(
        np.float32,
        copy=False
    )

    features = []

    # RGB channels

    red = image[:, :, 0]

    green = image[:, :, 1]

    blue = image[:, :, 2]

    features.extend([
        red,
        green,
        blue
    ])

    # Channel intensity range

    channel_range = (
        image.max(axis=2)
        - image.min(axis=2)
    )

    features.append(channel_range)

    # Green-red contrast

    green_minus_red = green - red

    features.append(green_minus_red)

    # Grayscale intensity

    gray_image = image.mean(axis=2)

    # Multiscale statistical features

    for window in Config.TEXTURE_WINDOWS:

        local_mean, local_std = (
            calculate_local_statistics(
                gray_image,
                window
            )
        )

        features.extend([
            local_mean,
            local_std
        ])

    return features


# =========================================================
# COMPLETE FEATURE EXTRACTION
# =========================================================

def extract_features(before, after):

    if before.shape != after.shape:

        raise ValueError(
            "Before and after image dimensions must match."
        )

    if before.ndim != 3 or before.shape[2] != 3:

        raise ValueError(
            "Expected RGB images."
        )

    before = before.astype(
        np.float32,
        copy=False
    )

    after = after.astype(
        np.float32,
        copy=False
    )

    # Signed temporal difference

    difference = after - before

    all_features = []

    # Extract features from all three representations

    for image in [before, after, difference]:

        features = extract_image_features(image)

        all_features.extend(features)

    # Combine feature maps

    feature_tensor = np.stack(
        all_features,
        axis=-1
    )

    # Spatial downsampling

    stride = Config.FEATURE_STRIDE

    feature_tensor = feature_tensor[
        ::stride,
        ::stride,
        :
    ]

    # Convert into a two-dimensional feature matrix

    feature_matrix = feature_tensor.reshape(
        -1,
        len(all_features)
    )

    # Validate feature dimensions

    expected_features = len(get_feature_names())

    if feature_matrix.shape[1] != expected_features:

        raise ValueError(
            "Unexpected number of extracted features."
        )

    if not np.isfinite(feature_matrix).all():

        raise ValueError(
            "Feature matrix contains NaN or infinite values."
        )

    return feature_matrix


# =========================================================
# EXTRACT CORRESPONDING PIXEL LABELS
# =========================================================

def extract_labels(mask):

    if mask.ndim != 2:

        raise ValueError(
            "Expected a two-dimensional binary mask."
        )

    if not np.isin(mask, [0, 1]).all():

        raise ValueError(
            "Mask must contain only binary values."
        )

    stride = Config.FEATURE_STRIDE

    labels = mask[
        ::stride,
        ::stride
    ].ravel()

    return labels.astype(np.uint8)


# =========================================================
# EXTRACT FEATURES AND LABELS TOGETHER
# =========================================================

def prepare_training_pair(before, after, mask):

    if before.shape[:2] != mask.shape:

        raise ValueError(
            "Image and mask dimensions do not match."
        )

    features = extract_features(
        before,
        after
    )

    labels = extract_labels(mask)

    if len(features) != len(labels):

        raise ValueError(
            "Feature and label counts do not match."
        )

    return features, labels