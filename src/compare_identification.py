import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from dataset_gen import load_images_from_dirs
from eigenfaces import EigenFaces
from wavelets import extract_gabor_features
import os

def load_identification_data(data_dir='data/faces94'):
    """
    Load data for identification: malestaff + female.
    """
    dirs = [os.path.join(data_dir, 'malestaff'), os.path.join(data_dir, 'female')]
    X, y = load_images_from_dirs(dirs, label=1)  # Only positives
    # Assign labels based on person dirs
    labels = []
    idx = 0
    for dir_path in dirs:
        for person_dir in os.listdir(dir_path):
            person_path = os.path.join(dir_path, person_dir)
            if os.path.isdir(person_path):
                num_images = len([f for f in os.listdir(person_path) if f.endswith('.jpg')])
                labels.extend([idx] * num_images)
                idx += 1
    return X, np.array(labels)

def main():
    print("Loading data...")
    X, y = load_identification_data()
    X_gallery, X_probe, y_gallery, y_probe = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    # EigenFaces
    print("Training EigenFaces...")
    ef = EigenFaces(n_components=50)
    ef.fit(X_gallery)
    gallery_feat_ef = ef.transform(X_gallery)

    # Wavelets (Gabor)
    print("Extracting Gabor features...")
    gallery_feat_wav = np.array([extract_gabor_features(img) for img in X_gallery])

    # Test
    correct_ef = 0
    correct_wav = 0
    for probe, label in zip(X_probe, y_probe):
        pred_ef = ef.identify(probe, gallery_feat_ef, y_gallery)
        if pred_ef == label:
            correct_ef += 1

        probe_feat_wav = extract_gabor_features(probe)
        similarities = np.dot(gallery_feat_wav, probe_feat_wav) / (np.linalg.norm(gallery_feat_wav, axis=1) * np.linalg.norm(probe_feat_wav))
        pred_wav = y_gallery[np.argmax(similarities)]
        if pred_wav == label:
            correct_wav += 1

    acc_ef = correct_ef / len(y_probe)
    acc_wav = correct_wav / len(y_probe)
    print(f"EigenFaces accuracy: {acc_ef:.4f}")
    print(f"Wavelets accuracy: {acc_wav:.4f}")

    # tSNE plot
    print("Plotting tSNE...")
    all_feat = np.vstack([gallery_feat_ef, np.array([extract_gabor_features(img) for img in X_gallery])])
    all_labels = np.hstack([y_gallery, y_gallery])
    tsne = TSNE(n_components=2, random_state=42)
    embedded = tsne.fit_transform(all_feat)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.scatter(embedded[:len(gallery_feat_ef), 0], embedded[:len(gallery_feat_ef), 1], c=y_gallery, cmap='tab10')
    plt.title('EigenFaces tSNE')
    plt.subplot(1, 2, 2)
    plt.scatter(embedded[len(gallery_feat_ef):, 0], embedded[len(gallery_feat_ef):, 1], c=y_gallery, cmap='tab10')
    plt.title('Wavelets tSNE')
    plt.savefig('results/tsne_comparison.png')
    print("tSNE plot saved to results/tsne_comparison.png")

if __name__ == "__main__":
    main()
