import numpy as np
import pywt

def extract_wavelet_features(image, wavelet='haar', levels=3):
    """
    Extract wavelet features using Discrete Wavelet Transform.
    """
    if image.ndim == 1:
        image = image.reshape(16, 16)
    coeffs = pywt.wavedec2(image, wavelet, level=levels)
    features = []
    for coeff in coeffs:
        if isinstance(coeff, tuple):
            for c in coeff:
                features.extend(c.flatten())
        else:
            features.extend(coeff.flatten())
    return np.array(features)

# For Gabor, we can use OpenCV or implement simple version
import cv2

def gabor_filter(image, ksize=5, sigma=1.0, theta=0, lambd=10.0, gamma=0.5):
    """
    Apply Gabor filter.
    """
    if image.ndim == 1:
        image = image.reshape(16, 16)
    kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma)
    filtered = cv2.filter2D(image, cv2.CV_32F, kernel)
    return filtered.flatten()

def extract_gabor_features(image, thetas=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    """
    Extract Gabor features at multiple orientations.
    """
    features = []
    for theta in thetas:
        features.extend(gabor_filter(image, theta=theta))
    return np.array(features)
