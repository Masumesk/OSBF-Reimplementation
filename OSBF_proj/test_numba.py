
import cv2
import numpy as np
import time
import random

from osbf import osbf
from aosbf import aosbf

from osbf_numba import osbf_numba
from aosbf_numba import aosbf_numba


cv2.setNumThreads(1)


# Read image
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


methods = {
    "OSBF": osbf,
    "AOSBF": aosbf,
    "OSBF Numba": osbf_numba,
    "AOSBF Numba": aosbf_numba
}

times = {
    name: [] for name in methods
}

results = {}


print("Image shape:", image.shape)
print("Radius:", radius)
print("Iterations:", iterations)
print("OpenCV threads:", cv2.getNumThreads())


# Warm-up and JIT compilation
print("\nWarming up...")

for name, method in methods.items():

    results[name] = method(
        image,
        radius,
        iterations
    )


# Correctness test
print("\n========== Correctness ==========")

for name in ["OSBF", "AOSBF"]:

    reference = results[name]
    optimized = results[name + " Numba"]

    error = reference - optimized

    print(f"\n{name}:")

    print(
        "Exactly equal:",
        np.array_equal(reference, optimized)
    )

    print(
        "Max error:",
        np.max(np.abs(error))
    )

    print(
        "RMSE:",
        np.sqrt(np.mean(error ** 2))
    )


# Benchmark
rng = random.Random(42)

for i in range(repeats):

    print(f"\nRun {i + 1}/{repeats}")

    order = list(methods.keys())
    rng.shuffle(order)

    for name in order:

        start = time.perf_counter()

        results[name] = methods[name](
            image,
            radius,
            iterations
        )

        elapsed = time.perf_counter() - start

        times[name].append(elapsed)

        print(f"{name}: {elapsed:.6f} s")


# Statistics
print("\n========== Final Results ==========")

medians = {}

for name, values in times.items():

    medians[name] = np.median(values)

    print(f"\n{name}:")

    print(f"Mean:   {np.mean(values):.6f} s")
    print(f"Median: {np.median(values):.6f} s")
    print(f"Min:    {np.min(values):.6f} s")
    print(f"Max:    {np.max(values):.6f} s")
    print(f"Std:    {np.std(values, ddof=1):.6f} s")


# Algorithmic speedup
print("\n========== Algorithmic Speedup ==========")

speedup_numpy = (
    medians["OSBF"] /
    medians["AOSBF"]
)

speedup_numba = (
    medians["OSBF Numba"] /
    medians["AOSBF Numba"]
)

print(f"NumPy Speedup: {speedup_numpy:.4f}x")
print(f"Numba Speedup: {speedup_numba:.4f}x")


# Implementation speedup
print("\n========== Implementation Speedup ==========")

osbf_optimization = (
    medians["OSBF"] /
    medians["OSBF Numba"]
)

aosbf_optimization = (
    medians["AOSBF"] /
    medians["AOSBF Numba"]
)

print(f"OSBF optimization: {osbf_optimization:.4f}x")
print(f"AOSBF optimization: {aosbf_optimization:.4f}x")


# Approximation error
print("\n========== Approximation Error ==========")

rmse_numpy = np.sqrt(
    np.mean(
        (results["OSBF"] -
         results["AOSBF"]) ** 2
    )
)

rmse_numba = np.sqrt(
    np.mean(
        (results["OSBF Numba"] -
         results["AOSBF Numba"]) ** 2
    )
)

print(f"NumPy RMSE: {rmse_numpy:.6f}")
print(f"Numba RMSE: {rmse_numba:.6f}")
