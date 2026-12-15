import numpy as np
import cv2


def pad_image(image, radius):

    image = np.asarray(image, dtype=np.float32)

    return cv2.copyMakeBorder(
        image,
        radius,
        radius,
        radius,
        radius,
        cv2.BORDER_REPLICATE
    )

def remove_padding(current, r):
    if r == 0:
        return current
    result = current[r:-r, r:-r]
    return result