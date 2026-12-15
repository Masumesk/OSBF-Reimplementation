import numpy as np
import cv2
from utils import pad_image, remove_padding


def build_kernels(radius):
    r = radius
    #full
    k = np.ones(2 * r + 1) / (2 * r + 1)
    #left
    k_L = k.copy()
    k_L[r + 1:] = 0
    k_L = k_L / np.sum(k_L)
    # right
    k_R = np.flip(k_L).copy()
    return k, k_L, k_R

def build_kernel_pairs(radius):
    k, k_L, k_R = build_kernels(radius)

    kernel_pairs = [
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

    return kernel_pairs


def kernel_to_box(kernel):
    flipped = np.flip(kernel)
    indices = np.flatnonzero(flipped)
    size = len(indices)
    anchor = len(kernel) // 2 - indices[0]
    return size, int(anchor)

def compute_window_means(current, kernel_pairs):
    means = []

    for ky, kx in kernel_pairs:

        width, anchor_x = kernel_to_box(kx)
        height, anchor_y = kernel_to_box(ky)

        filtered = cv2.boxFilter(
            src=current,
            ddepth=-1,
            ksize=(width, height),
            anchor=(anchor_x, anchor_y),
            normalize=True,
            borderType=cv2.BORDER_CONSTANT
        )

        means.append(filtered)

    return np.stack(means, axis=-1)

def compute_differences(current, means):
    differences = means - current[:, :, np.newaxis]
    return differences

def select_best_window(differences):
    best_indices = np.argmin(np.abs(differences), axis=-1)
    return best_indices

def get_best_differences(differences, best_indices):
    best_differences = np.take_along_axis(differences, best_indices[:, :, np.newaxis], axis=-1)
    return best_differences[:, :, 0]

def update_image(current, best_differences):
    updated = current + best_differences
    return updated

def run_iterations(current, kernels, iterations):

    for t in range(iterations):
        means = compute_window_means(current, kernels)
        differences = compute_differences(current, means)
        best_indices = select_best_window(differences)
        best_differences = get_best_differences(differences, best_indices)
        current = update_image( current,best_differences)
    return current

def filter_channel(channel, radius, kernels, iterations):
    current = pad_image(channel, radius)
    current = run_iterations(current, kernels, iterations)
    result = remove_padding(current, radius)
    return result

def osbf(image, radius, iterations):
    image = image.astype(np.float32)
    kernels = build_kernel_pairs(radius)
    #grayscale
    if image.ndim == 2:
        return filter_channel(image, radius, kernels, iterations)

    #multi-channel
    elif image.ndim == 3:
        result = np.empty_like(image)
        for ch in range(image.shape[2]):
            result[:, :, ch] = filter_channel(image[:, :, ch], radius, kernels, iterations)
        return result

    else:
        raise ValueError("Invalid image dimensions")