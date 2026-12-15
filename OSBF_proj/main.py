
import cv2
import numpy as np
import matplotlib.pyplot as plt

from osbf import osbf
from utils import prepare_for_display



image = cv2.imread("../images/test.jpg")

if image is None:
    raise FileNotFoundError("Image not found")

image = image.astype(np.float32)



radius = 2
iterations = 30



osbf_result = osbf(
    image,
    radius,
    iterations
)



kernel_size = (
    2 * radius + 1,
    2 * radius + 1
)

box_result = image.copy()

for _ in range(iterations):

    box_result = cv2.boxFilter(
        box_result,
        ddepth=-1,
        ksize=kernel_size,
        anchor=(-1, -1),
        normalize=True,
        borderType=cv2.BORDER_REPLICATE
    )



plt.figure(figsize=(15, 5))

images = [
    image,
    box_result,
    osbf_result
]

titles = [
    "Original Image",
    "Box Filter",
    "One-Sided Box Filter"
]

for i in range(3):

    plt.subplot(1, 3, i + 1)

    plt.imshow(
        prepare_for_display(images[i])
    )

    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()
