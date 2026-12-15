import numpy as np
from osbf import osbf

image = np.array([
    [45, 46, 80],
    [48, 50, 85],
    [47, 49, 90]
], dtype=np.float32)

radius = 1
iterations = 3

result = osbf(image, radius, iterations)

print("Original image:")
print(image)

print("Filtered image:")
print(result)

print("Original shape:", image.shape)
print("Result shape:", result.shape)
print("Data type:", result.dtype)