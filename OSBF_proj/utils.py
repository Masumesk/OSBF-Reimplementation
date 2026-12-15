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
def prepare_for_display(image):
    image = np.clip(image, 0, 255)
    image = image.astype(np.uint8)

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image