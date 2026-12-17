import cv2
import numpy as np

from numba import njit

from utils import pad_image, remove_padding, build_noise_reference
from aosbf import compute_quarter_means


@njit(fastmath=False)
def fused_aosbf_update(current, a1, a2, a3, a4, output):
    h, w = current.shape

    half = np.float32(0.5)
    quarter = np.float32(0.25)

    for y in range(h):
        for x in range(w):

            u = current[y, x]

            v1 = a1[y, x]
            v2 = a2[y, x]
            v3 = a3[y, x]
            v4 = a4[y, x]
            #full 
            v0 = (v1 + v2 + v3 + v4) * quarter
            #half
            v5 = (v1 + v4) * half
            v6 = (v2 + v3) * half
            v7 = (v1 + v2) * half
            v8 = (v3 + v4) * half

            best = v0 - u

            for mean in (v1, v2, v3, v4, v5, v6, v7, v8):

                difference = mean - u

                if abs(difference) < abs(best):
                    best = difference

            output[y, x] = u + best


@njit(fastmath=False)
def fused_aosbf_line_update(current, a1, a2, a3, a4, output, lh, lv, margin):
    h, w = current.shape

    half = np.float32(0.5)
    quarter = np.float32(0.25)

    for y in range(h):
        for x in range(w):

            u = current[y, x]

            v1 = a1[y, x]
            v2 = a2[y, x]
            v3 = a3[y, x]
            v4 = a4[y, x]
            #full 
            v0 = (v1 + v2 + v3 + v4) * quarter
            #half
            v5 = (v1 + v4) * half
            v6 = (v2 + v3) * half
            v7 = (v1 + v2) * half
            v8 = (v3 + v4) * half

            best = v0 - u

            for mean in (v1, v2, v3, v4, v5, v6, v7, v8):

                difference = mean - u

                if abs(difference) < abs(best):
                    best = difference


            dh = lh[y, x] - u
            dv = lv[y, x] - u
            line_best = dh if abs(dh) <= abs(dv) else dv
            if abs(best) - abs(line_best) > margin:
                best = line_best

            output[y, x] = u + best


def run_iterations(current, radius, iterations, robust=False, threshold=30.0,  line_windows=False, line_margin=0.0):

    output = np.empty_like(current)
    if line_windows:
        lh = np.empty_like(current)
        lv = np.empty_like(current)
        margin = np.float32(line_margin)
    for t in range(iterations):

        a1, a2, a3, a4 = compute_quarter_means(current, radius)
        reference = current

        if robust and t == 0:
            reference = build_noise_reference(current, threshold)

        if line_windows:
            k = 2 * radius + 1
            cv2.boxFilter(current, -1, (k, 1), dst=lh,
                          normalize=True, borderType=cv2.BORDER_CONSTANT)
            cv2.boxFilter(current, -1, (1, k), dst=lv,
                          normalize=True, borderType=cv2.BORDER_CONSTANT)
            fused_aosbf_line_update(reference, a1, a2, a3, a4, output, lh, lv, margin)
        else:
            fused_aosbf_update(reference, a1, a2, a3, a4, output)
        current, output = output, current

    return current

def filter_channel(channel, radius, iterations, robust=False, threshold=30.0, line_windows=False, line_margin=0.0):

    current = pad_image(channel, radius)
    current = run_iterations(current, radius, iterations, robust, threshold, line_windows, line_margin)

    return remove_padding(current, radius)


def aosbf_numba(image, radius, iterations, robust=False, threshold=30.0, line_windows=False, line_margin=0.0):

    if line_windows and (not np.isfinite(line_margin) or line_margin < 0):
        raise ValueError("line_margin must be finite and nonnegative")
    image = image.astype(np.float32)

    if image.ndim == 2:
        return filter_channel(image, radius,iterations, robust, threshold, line_windows, line_margin)

    elif image.ndim == 3:

        result = np.empty_like(image)

        for ch in range(image.shape[2]):
            result[:, :, ch] = filter_channel(image[:, :, ch], radius, iterations, robust, threshold, line_windows, line_margin)

        return result

    else:
        raise ValueError("Invalid image dimensions")
