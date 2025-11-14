import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

class EigenFaces:
    def __init__(self, n_components=50):
        self.pca = PCA(n_components=n_components)
        self.mean_face = None
        self.eigenfaces = None

    def fit(self, X):
        """
        Fit PCA on training images.
        X: (n_samples, n_features) flattened images
        """
        self.mean_face = np.mean(X, axis=0)
        X_centered = X - self.mean_face
        self.eigenfaces = self.pca.fit_transform(X_centered.T).T  # Eigenfaces as rows

    def transform(self, X):
        """
        Project images onto eigenfaces.
        """
        X_centered = X - self.mean_face
        return np.dot(X_centered, self.eigenfaces.T)

    def reconstruct(self, weights):
        """
        Reconstruct image from weights.
        """
        return self.mean_face + np.dot(weights, self.eigenfaces)

    def identify(self, probe, gallery_features, gallery_labels):
        """
        Identify probe by finding closest in gallery.
        """
        probe_feat = self.transform(probe.reshape(1, -1))
        similarities = cosine_similarity(probe_feat, gallery_features)
        best_match = np.argmax(similarities)
        return gallery_labels[best_match]
