import numpy as np

def compute_integral_image(image):
    """
    Compute the integral image for fast Haar feature computation.
    Integral image I(x,y) = sum of all pixels above and to the left of (x,y).
    """
    if image.ndim == 1:
        image = image.reshape(16, 16)  # Assuming 16x16 patches
    h, w = image.shape
    integral = np.zeros((h+1, w+1), dtype=np.float64)
    for i in range(1, h+1):
        for j in range(1, w+1):
            integral[i, j] = image[i-1, j-1] + integral[i-1, j] + integral[i, j-1] - integral[i-1, j-1]
    return integral

def get_sum(integral, x1, y1, x2, y2):
    """
    Get sum of pixels in rectangle from (x1,y1) to (x2,y2) using integral image.
    """
    return integral[y2+1, x2+1] - integral[y1, x2+1] - integral[y2+1, x1] + integral[y1, x1]
