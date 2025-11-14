import os
import cv2
import numpy as np
from tqdm import tqdm

def load_images_from_dirs(dirs, label):
    """
    Load images from list of directories, extract 16x16 center patches as faces (label=1) or random patches (label=0).
    """
    images = []
    labels = []
    for dir_path in dirs:
        if not os.path.exists(dir_path):
            print(f"Directory {dir_path} does not exist.")
            continue
        for person_dir in os.listdir(dir_path):
            person_path = os.path.join(dir_path, person_dir)
            if not os.path.isdir(person_path):
                continue
            for img_file in os.listdir(person_path):
                if img_file.endswith('.jpg'):
                    img_path = os.path.join(person_path, img_file)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    h, w = img.shape
                    if h < 16 or w < 16:
                        continue
                    if label == 1:  # Positive: center 16x16 patch
                        center_x, center_y = w // 2, h // 2
                        patch = img[center_y-8:center_y+8, center_x-8:center_x+8]
                        if patch.shape == (16, 16):
                            images.append(patch.flatten())
                            labels.append(1)
                    else:  # Negative: 5 random 16x16 patches
                        for _ in range(5):
                            x = np.random.randint(0, w - 16)
                            y = np.random.randint(0, h - 16)
                            patch = img[y:y+16, x:x+16]
                            images.append(patch.flatten())
                            labels.append(0)
    return np.array(images), np.array(labels)

def generate_dataset(data_dir='../data/faces94'):
    """
    Generate training and testing datasets.
    Training: malestaff and female (positives from center, negatives random).
    Testing: male (for evaluation, but we'll use patches for accuracy).
    """
    train_dirs = [os.path.join(data_dir, 'malestaff'), os.path.join(data_dir, 'female')]
    test_dir = os.path.join(data_dir, 'male')

    print("Loading training data...")
    X_train_pos, y_train_pos = load_images_from_dirs(train_dirs, label=1)
    X_train_neg, y_train_neg = load_images_from_dirs(train_dirs, label=0)
    X_train = np.vstack([X_train_pos, X_train_neg])
    y_train = np.hstack([y_train_pos, y_train_neg])

    print("Loading testing data...")
    X_test_pos, y_test_pos = load_images_from_dirs([test_dir], label=1)
    X_test_neg, y_test_neg = load_images_from_dirs([test_dir], label=0)
    X_test = np.vstack([X_test_pos, X_test_neg])
    y_test = np.hstack([y_test_pos, y_test_neg])

    return X_train, y_train, X_test, y_test

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = generate_dataset()
    np.savez('../data/training_data.npz', X=X_train, y=y_train)
    np.savez('../data/testing_data.npz', X=X_test, y=y_test)
    print(f"Training data: {X_train.shape}, labels: {y_train.shape}")
    print(f"Testing data: {X_test.shape}, labels: {y_test.shape}")
