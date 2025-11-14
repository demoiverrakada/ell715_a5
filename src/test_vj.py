import numpy as np
import cv2
import pickle
from dataset_gen import generate_dataset
from integral_image import compute_integral_image

def load_model():
    with open('../models/viola_jones.pkl', 'rb') as f:
        return pickle.load(f)

def test_on_patches(cascade, X_test, y_test):
    y_test = 2 * y_test - 1  # Convert to -1, 1
    correct = 0
    for patch, label in zip(X_test, y_test):
        integral = compute_integral_image(patch)
        pred = cascade.classify(integral)
        if pred == label:
            correct += 1
    accuracy = correct / len(y_test)
    print(f"Patch-level accuracy: {accuracy:.4f}")
    return accuracy

def detect_faces(cascade, image_path, scale_factor=1.3, min_neighbors=3):
    """
    Detect faces in an image using sliding window.
    """
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    detections = []

    # Sliding window at different scales
    scale = 1.0
    scale_count = 0
    while min(h * scale, w * scale) >= 16:
        scale_count += 1
        print(f"Processing scale {scale_count} (scale factor: {scale:.2f})")
        scaled = cv2.resize(gray, (int(w * scale), int(h * scale)))
        sh, sw = scaled.shape
        integral = compute_integral_image(scaled)
        window_count = 0
        for y in range(0, sh - 16 + 1, 8):  # Increased step to 8 for speed
            for x in range(0, sw - 16 + 1, 8):
                window_count += 1
                patch_integral = integral[y:y+17, x:x+17]  # Adjust for integral size
                if cascade.classify(patch_integral) == 1:
                    detections.append((int(x / scale), int(y / scale), int(16 / scale), int(16 / scale)))
        print(f"  Scale {scale_count}: {window_count} windows processed")
        scale *= scale_factor

    print(f"Total scales processed: {scale_count}")

    # Non-max suppression (simplified)
    if detections:
        detections = np.array(detections)
        # For simplicity, just return detections
        for (x, y, w, h) in detections:
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imwrite('../results/detections.jpg', img)
    print(f"Detections saved to results/detections.jpg")

def main():
    print("Loading model...")
    cascade = load_model()

    print("Testing on patches...")
    data = np.load('../data/testing_data.npz')
    X_test = data['X']
    y_test = data['y']
    test_on_patches(cascade, X_test, y_test)

    print("Detecting on external image...")
    # Assume an external image is provided, e.g., 'data/external.jpg'
    detect_faces(cascade, '../data/external.jpg')  # Placeholder

if __name__ == "__main__":
    main()
