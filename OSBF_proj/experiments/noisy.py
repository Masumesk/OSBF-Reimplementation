
import cv2
import numpy as np
import matplotlib.pyplot as plt

from osbf import build_box_specs
from osbf_numba import osbf_numba


radius = 2

# Create a clean step-edge image
clean = np.full((9, 9), 100, dtype=np.float32)
clean[:, 5:] = 220

# Select a pixel near the edge
y, x = 4, 4

# Add impulse noise
noisy = clean.copy()
noisy[y, x] = 255


window_names = [
    "Full",
    "Right",
    "Left",
    "Down",
    "Up",
    "Down-Right",
    "Down-Left",
    "Up-Right",
    "Up-Left"
]


def inspect_pixel(image, y, x, radius):

    box_specs = build_box_specs(radius)

    current_value = image[y, x]

    means = []

    for ksize, anchor in box_specs:

        filtered = cv2.boxFilter(
            src=image,
            ddepth=-1,
            ksize=ksize,
            anchor=anchor,
            normalize=True,
            borderType=cv2.BORDER_CONSTANT
        )

        means.append(filtered[y, x])

    means = np.array(means)

    differences = np.abs(
        means - current_value
    )

    best_index = np.argmin(differences)

    print(f"\nCentral pixel: {current_value}")

    print(
        f"{'Window':15s}"
        f"{'Mean':>12s}"
        f"{'Difference':>15s}"
    )

    for i in range(9):

        print(
            f"{window_names[i]:15s}"
            f"{means[i]:12.4f}"
            f"{differences[i]:15.4f}"
        )

    print("\nSelected window:", window_names[best_index])
    print("Output pixel:", means[best_index])

    return best_index, means[best_index]


# Clean image
print("========== Clean Image ==========")

inspect_pixel(clean, y, x, radius)


# Noisy image
print("\n========== Noisy Image ==========")

inspect_pixel(noisy, y, x, radius)


# Apply the actual OSBF implementation
result = osbf_numba(
    noisy,
    radius=radius,
    iterations=50
)

print("\nOriginal pixel:", clean[y, x])
print("Noisy pixel:", noisy[y, x])
print("Filtered pixel:", result[y, x])

print(
    "Reconstruction error:",
    abs(result[y, x] - clean[y, x])
)


# Visualization
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

images = [clean, noisy, result]

titles = [
    "Clean Image",
    "Noisy Image",
    "OSBF - 1 Iteration"
]

for ax, image, title in zip(axes, images, titles):

    ax.imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=255,
        interpolation="nearest"
    )

    ax.scatter(
        x, y,
        facecolors="none",
        edgecolors="red",
        s=180
    )

    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()
