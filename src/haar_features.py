import numpy as np
from integral_image import get_sum

class HaarFeature:
    def __init__(self, type, x, y, width, height):
        self.type = type  # 0: horizontal, 1: vertical, 2: diagonal
        self.x = x
        self.y = y
        self.width = width
        self.height = height

    def compute(self, integral):
        if self.type == 0:  # Horizontal: left dark, right light
            left = get_sum(integral, self.x, self.y, self.x + self.width//2 - 1, self.y + self.height - 1)
            right = get_sum(integral, self.x + self.width//2, self.y, self.x + self.width - 1, self.y + self.height - 1)
            return right - left
        elif self.type == 1:  # Vertical: top dark, bottom light
            top = get_sum(integral, self.x, self.y, self.x + self.width - 1, self.y + self.height//2 - 1)
            bottom = get_sum(integral, self.x, self.y + self.height//2, self.x + self.width - 1, self.y + self.height - 1)
            return bottom - top
        elif self.type == 2:  # Diagonal: top-left and bottom-right dark, others light
            tl = get_sum(integral, self.x, self.y, self.x + self.width//2 - 1, self.y + self.height//2 - 1)
            tr = get_sum(integral, self.x + self.width//2, self.y, self.x + self.width - 1, self.y + self.height//2 - 1)
            bl = get_sum(integral, self.x, self.y + self.height//2, self.x + self.width//2 - 1, self.y + self.height - 1)
            br = get_sum(integral, self.x + self.width//2, self.y + self.height//2, self.x + self.width - 1, self.y + self.height - 1)
            return tl + br - tr - bl

def generate_haar_features(patch_size=16):
    """
    Generate all possible Haar features for a given patch size.
    """
    features = []
    for w in range(2, patch_size+1, 2):  # Widths: 2,4,6,...,16
        for h in range(2, patch_size+1, 2):  # Heights: 2,4,6,...,16
            for x in range(0, patch_size - w + 1):
                for y in range(0, patch_size - h + 1):
                    if w >= 4 and h >= 4:  # Only for diagonal if possible
                        features.append(HaarFeature(2, x, y, w, h))  # Diagonal
                    if w >= 2:
                        features.append(HaarFeature(0, x, y, w, h))  # Horizontal
                    if h >= 2:
                        features.append(HaarFeature(1, x, y, w, h))  # Vertical
    return features
