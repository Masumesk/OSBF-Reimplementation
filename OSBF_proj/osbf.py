
import numpy as np
import cv2

from utils import (
    pad_image,
    remove_padding,
    update_best_difference
)


def build_kernels(radius):
    r = radius
    #full kernel
    k = np.ones(2 * r + 1) / (2 * r + 1)
    #left-sided kernel
    k_L = k.copy()
    k_L[r + 1:] = 0
    k_L = k_L / np.sum(k_L)
    #right-sided kernel
    k_R = np.flip(k_L).copy()

    return k, k_L, k_R


def build_kernel_pairs(radius):

    k, k_L, k_R = build_kernels(radius)

    return [
        (k, k),
        (k, k_L),
        (k, k_R),
        (k_L, k),
        (k_R, k),
        (k_L, k_L),
        (k_L, k_R),
        (k_R, k_L),
        (k_R, k_R)
    ]


def kernel_to_box(kernel):
    flipped = np.flip(kernel)
    indices = np.flatnonzero(flipped)
    size = len(indices)
    anchor = len(kernel) // 2 - indices[0]

    return size, int(anchor)


def build_box_specs(radius):
    kernel_pairs = build_kernel_pairs(radius)
    box_specs = []

    for ky, kx in kernel_pairs:

        width, anchor_x = kernel_to_box(kx)
        height, anchor_y = kernel_to_box(ky)

        box_specs.append(((width, height), (anchor_x, anchor_y)))

    return box_specs


def update_image(current, best_differences):

    return current + best_differences



def run_iterations(current, box_specs, iterations):

    best = np.empty_like(current)
    best_abs = np.empty_like(current)

    difference = np.empty_like(current)
    difference_abs = np.empty_like(current)

    mask = np.empty(current.shape, dtype=np.uint8)

    for _ in range(iterations):

        for i, (ksize, anchor) in enumerate(box_specs):

            mean = cv2.boxFilter(
                src=current,
                ddepth=-1,
                ksize=ksize,
                anchor=anchor,
                normalize=True,
                borderType=cv2.BORDER_CONSTANT
            )

            if i == 0:
                np.subtract(mean, current, out=best)
                np.abs(best, out=best_abs)

            else:
                update_best_difference(current, mean, best, best_abs, difference, difference_abs, mask)

        current = update_image(current, best)

    return current



def filter_channel(channel, radius, box_specs, iterations):

    current = pad_image(channel, radius)
    current = run_iterations(current, box_specs, iterations)

    return remove_padding(current, radius)


def osbf(image, radius, iterations):

    image = image.astype(np.float32)
    box_specs = build_box_specs(radius)

    #grayscale
    if image.ndim == 2:

        return filter_channel(image, radius, box_specs, iterations)

    #rgb
    elif image.ndim == 3:

        result = np.empty_like(image)

        for ch in range(image.shape[2]):
            result[:, :, ch] = filter_channel(image[:, :, ch], radius, box_specs, iterations)

        return result

    else:
        raise ValueError("Invalid image dimensions")
