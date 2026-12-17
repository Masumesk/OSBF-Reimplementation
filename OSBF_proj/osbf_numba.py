import cv2
import numpy as np

from numba import njit

from utils import pad_image, remove_padding, build_noise_reference
from osbf import build_box_specs


@njit(fastmath=False)
def fused_osbf_update(current, means, output):

    h, w = current.shape
    for y in range(h):
        for x in range(w):

            u = current[y, x]
            best = means[0, y, x] - u

            for i in range(1, 9):

                difference = means[i, y, x] - u

                if abs(difference) < abs(best):
                    best = difference

            output[y, x] = u + best


@njit(fastmath=False)
def fused_osbf_line_update(current, means, output, lh, lv, margin):

    h, w = current.shape
    for y in range(h):
        for x in range(w):

            u = current[y, x]
            best = means[0, y, x] - u

            for i in range(1, 9):

                difference = means[i, y, x] - u

                if abs(difference) < abs(best):
                    best = difference

    
            dh = lh[y, x] - u
            dv = lv[y, x] - u
            line_best = dh if abs(dh) <= abs(dv) else dv
            if abs(best) - abs(line_best) > margin:
                best = line_best

            output[y, x] = u + best


def run_iterations(current, box_specs, iterations, robust=False, threshold=30.0, line_windows=False, line_margin=0.0):
    h, w = current.shape
    radius = (box_specs[0][0][0] - 1) // 2
    output = np.empty_like(current)
    if line_windows:
        lh = np.empty_like(current)
        lv = np.empty_like(current)
        margin = np.float32(line_margin)
    means = np.empty((9, h, w), dtype=np.float32)

    for t in range(iterations):

        for i, (ksize, anchor) in enumerate(box_specs):

            cv2.boxFilter(
                src=current,
                ddepth=-1,
                ksize=ksize,
                dst=means[i],
                anchor=anchor,
                normalize=True,
                borderType=cv2.BORDER_CONSTANT
            )

        reference = current
        if robust and t == 0:
            reference = build_noise_reference(current, threshold)

        if line_windows:
            k = 2 * radius + 1
            cv2.boxFilter(current, -1, (k, 1), dst=lh,
                          normalize=True, borderType=cv2.BORDER_CONSTANT)
            cv2.boxFilter(current, -1, (1, k), dst=lv,
                          normalize=True, borderType=cv2.BORDER_CONSTANT)
            fused_osbf_line_update(reference, means, output, lh, lv, margin)
        else:
            fused_osbf_update(reference, means, output)
        current, output = output, current

    return current

def filter_channel(channel, radius, box_specs, iterations, robust=False, threshold=30.0, line_windows=False, line_margin=0.0):

    current = pad_image(channel, radius)
    current = run_iterations(current, box_specs, iterations, robust, threshold, line_windows, line_margin)
    return remove_padding(current, radius)


def osbf_numba(image, radius, iterations, robust=False, threshold=30.0, line_windows=False, line_margin=0.0):

    if line_windows and (not np.isfinite(line_margin) or line_margin < 0):
        raise ValueError("line_margin must be finite and nonnegative")
    image = image.astype(np.float32)
    box_specs = build_box_specs(radius)

    if image.ndim == 2:
        return filter_channel(image, radius, box_specs, iterations, robust, threshold, line_windows, line_margin)

    elif image.ndim == 3:

        result = np.empty_like(image)

        for ch in range(image.shape[2]):

            result[:, :, ch] = filter_channel(image[:, :, ch], radius, box_specs, iterations, robust, threshold, line_windows, line_margin)

        return result

    else:
        raise ValueError("Invalid image dimensions")
