
# import cv2
# import numpy as np
# import matplotlib.pyplot as plt

# from osbf import osbf
# from utils import prepare_for_display



# image = cv2.imread("../images/test.jpg")

# if image is None:
#     raise FileNotFoundError("Image not found")

# image = image.astype(np.float32)



# radius = 2
# iterations = 30



# osbf_result = osbf(
#     image,
#     radius,
#     iterations
# )



# kernel_size = (
#     2 * radius + 1,
#     2 * radius + 1
# )

# box_result = image.copy()

# for _ in range(iterations):

#     box_result = cv2.boxFilter(
#         box_result,
#         ddepth=-1,
#         ksize=kernel_size,
#         anchor=(-1, -1),
#         normalize=True,
#         borderType=cv2.BORDER_REPLICATE
#     )



# plt.figure(figsize=(15, 5))

# images = [
#     image,
#     box_result,
#     osbf_result
# ]

# titles = [
#     "Original Image",
#     "Box Filter",
#     "One-Sided Box Filter"
# ]

# for i in range(3):

#     plt.subplot(1, 3, i + 1)

#     plt.imshow(
#         prepare_for_display(images[i])
#     )

#     plt.title(titles[i])
#     plt.axis("off")

# plt.tight_layout()
# plt.show()





import cv2
import numpy as np
import time

from utils import pad_image, update_best_difference
from osbf import build_box_specs
from aosbf import compute_approximate_candidates


cv2.setNumThreads(1)


def profile_filter(channel, radius, iterations, approximate=False):

    current = pad_image(channel, radius)
    box_specs = build_box_specs(radius)

    # Allocate reusable buffers
    best = np.empty_like(current)
    best_abs = np.empty_like(current)

    difference = np.empty_like(current)
    difference_abs = np.empty_like(current)

    mask = np.empty(current.shape, dtype=np.uint8)

    timings = {
        "Window means": 0.0,
        "Nonlinear selection": 0.0,
        "Image update": 0.0
    }

    for _ in range(iterations):

        if approximate:

            # AOSBF: Window means
            start = time.perf_counter()

            candidates = compute_approximate_candidates(
                current, radius
            )

            timings["Window means"] += (
                time.perf_counter() - start
            )

            # AOSBF: Nonlinear selection
            start = time.perf_counter()

            np.subtract(
                candidates[0], current, out=best
            )

            np.abs(best, out=best_abs)

            for mean in candidates[1:]:

                update_best_difference(
                    current,
                    mean,
                    best,
                    best_abs,
                    difference,
                    difference_abs,
                    mask
                )

            timings["Nonlinear selection"] += (
                time.perf_counter() - start
            )

        else:

            # OSBF
            for i, (ksize, anchor) in enumerate(box_specs):

                # Window means
                start = time.perf_counter()

                mean = cv2.boxFilter(
                    src=current,
                    ddepth=-1,
                    ksize=ksize,
                    anchor=anchor,
                    normalize=True,
                    borderType=cv2.BORDER_CONSTANT
                )

                timings["Window means"] += (
                    time.perf_counter() - start
                )

                # Nonlinear selection
                start = time.perf_counter()

                if i == 0:

                    np.subtract(
                        mean, current, out=best
                    )

                    np.abs(best, out=best_abs)

                else:

                    update_best_difference(
                        current,
                        mean,
                        best,
                        best_abs,
                        difference,
                        difference_abs,
                        mask
                    )

                timings["Nonlinear selection"] += (
                    time.perf_counter() - start
                )

        # Image update
        start = time.perf_counter()

        current = current + best

        timings["Image update"] += (
            time.perf_counter() - start
        )

    return timings


def print_profile(name, profiles):

    timings = {
        section: np.median([
            profile[section] for profile in profiles
        ])
        for section in profiles[0]
    }

    total = sum(timings.values())

    total_times = [
        sum(profile.values())
        for profile in profiles
    ]

    print(f"\n========== {name} ==========")

    for section, elapsed in timings.items():

        percentage = 100 * elapsed / total

        print(
            f"{section:22s}: "
            f"{elapsed:.6f} s "
            f"({percentage:.2f}%)"
        )

    print(f"Total (sum of medians): {total:.6f} s")
    print(f"Median total: {np.median(total_times):.6f} s")
    print(f"Min total: {np.min(total_times):.6f} s")
    print(f"Max total: {np.max(total_times):.6f} s")

    return np.median(total_times)


# Read grayscale image
image = cv2.imread(
    "../images/test.jpg",
    cv2.IMREAD_GRAYSCALE
)

if image is None:
    raise FileNotFoundError("Image not found")

image = image.astype(np.float32)


# Parameters
radius = 2
iterations = 30
repeats = 5

print("Image shape:", image.shape)
print("Radius:", radius)
print("Iterations:", iterations)
print("OpenCV threads:", cv2.getNumThreads())


# Warm-up
print("\nWarming up...")

profile_filter(image, radius, iterations, approximate=False)
profile_filter(image, radius, iterations, approximate=True)


# Repeated profiling
osbf_profiles = []
aosbf_profiles = []

for i in range(repeats):

    print(f"\nRun {i + 1}/{repeats}")

    if i % 2 == 0:

        osbf_times = profile_filter(
            image, radius, iterations, approximate=False
        )

        aosbf_times = profile_filter(
            image, radius, iterations, approximate=True
        )

    else:

        aosbf_times = profile_filter(
            image, radius, iterations, approximate=True
        )

        osbf_times = profile_filter(
            image, radius, iterations, approximate=False
        )

    osbf_profiles.append(osbf_times)
    aosbf_profiles.append(aosbf_times)

    print(f"OSBF: {sum(osbf_times.values()):.6f} s")
    print(f"AOSBF: {sum(aosbf_times.values()):.6f} s")


# Final results
osbf_time = print_profile("OSBF", osbf_profiles)

aosbf_time = print_profile("AOSBF", aosbf_profiles)

print(f"\nSpeedup: {osbf_time / aosbf_time:.4f}x")
