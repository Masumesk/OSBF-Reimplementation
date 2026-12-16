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

def update_best_difference(current, mean, best, best_abs, difference, difference_abs, mask):

    np.subtract(mean, current, out=difference)
    np.abs(difference, out=difference_abs)

    cv2.compare(difference_abs, best_abs, cv2.CMP_LT, dst=mask)
    cv2.copyTo(difference, mask, best)

    np.minimum(best_abs, difference_abs, out=best_abs)

def build_noise_reference(current, threshold=30.0):

    median = cv2.medianBlur(current, 3)

    salt = cv2.compare(current, 255.0, cv2.CMP_EQ)
    pepper = cv2.compare(current, 0.0, cv2.CMP_EQ)
    suspected = cv2.bitwise_or(salt, pepper)
    difference = cv2.absdiff(current, median)
    outlier = cv2.compare(difference, threshold, cv2.CMP_GT)

    cv2.bitwise_and(suspected, outlier, dst=suspected)

    reference = current.copy()
    cv2.copyTo(median, suspected, reference)

    return reference