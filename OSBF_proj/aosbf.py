
import cv2
import numpy as np

from utils import (
    pad_image,
    remove_padding,
    update_best_difference
)
from osbf import update_image


def compute_quarter_means(current, radius):
    r = radius
    h, w = current.shape

    extended = cv2.copyMakeBorder(
        current,
        0, r,
        0, r,
        cv2.BORDER_CONSTANT,
        value=0
    )

    quarter = cv2.boxFilter(
        src=extended,
        ddepth=-1,
        ksize=(r + 1, r + 1),
        anchor=(r, r),
        normalize=True,
        borderType=cv2.BORDER_CONSTANT
    )

    a1 = quarter[:h, :w]
    a2 = quarter[:h, r:r + w]
    a3 = quarter[r:r + h, r:r + w]
    a4 = quarter[r:r + h, :w]

    return a1, a2, a3, a4


def compute_approximate_candidates(current, radius):
    a1, a2, a3, a4 = compute_quarter_means(current, radius)
    #half
    a5 = (a1 + a4) / 2
    a6 = (a2 + a3) / 2
    a7 = (a1 + a2) / 2
    a8 = (a3 + a4) / 2
    #full
    a0 = (a1 + a2 + a3 + a4) / 4

    return a0, a1, a2, a3, a4, a5, a6, a7, a8



def aosbf_iteration(current, radius, iterations):

    best = np.empty_like(current)
    best_abs = np.empty_like(current)

    difference = np.empty_like(current)
    difference_abs = np.empty_like(current)

    mask = np.empty(current.shape, dtype=np.uint8)

    for _ in range(iterations):

        candidates = compute_approximate_candidates(current, radius)

        np.subtract(candidates[0], current, out=best)
        np.abs( best, out=best_abs)

        for mean in candidates[1:]:
            update_best_difference(current, mean, best, best_abs, difference, difference_abs, mask)

        current = update_image(current, best)

    return current



def pad_and_filter_approximation(channel, radius, iterations):

    current = pad_image(channel, radius)
    current = aosbf_iteration( current, radius, iterations)
    return remove_padding(current, radius)


def aosbf(image, radius, iterations):

    image = image.astype(np.float32)
    #gray
    if image.ndim == 2:

        return pad_and_filter_approximation(image, radius, iterations)
    #rgb
    elif image.ndim == 3:
        result = np.empty_like(image)

        for ch in range(image.shape[2]):
            result[:, :, ch] = pad_and_filter_approximation(image[:, :, ch], radius, iterations)

        return result

    else:
        raise ValueError("Invalid image dimensions")
