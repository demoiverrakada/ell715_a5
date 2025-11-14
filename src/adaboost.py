import numpy as np
from haar_features import generate_haar_features
from integral_image import compute_integral_image

class WeakClassifier:
    def __init__(self, feature, threshold, polarity):
        self.feature = feature
        self.threshold = threshold
        self.polarity = polarity  # 1 or -1

    def classify(self, integral):
        value = self.feature.compute(integral)
        return self.polarity * (1 if value < self.threshold else -1)

def adaboost_train(X, y, num_classifiers=100):
    """
    Train Adaboost with Haar features.
    X: list of 16x16 patches (flattened)
    y: labels (1 for face, -1 for non-face)
    """
    features = generate_haar_features()
    n_samples = len(X)
    weights = np.ones(n_samples) / n_samples
    classifiers = []
    alphas = []

    for t in range(num_classifiers):
        print(f"Training classifier {t+1}/{num_classifiers}")
        # Normalize weights
        weights /= np.sum(weights)

        # Find best weak classifier
        min_error = float('inf')
        best_feature = None
        best_threshold = None
        best_polarity = None

        for feature in features[:100]:  # Limit features for speed
            feature_values = []
            for patch in X:
                integral = compute_integral_image(patch)
                feature_values.append(feature.compute(integral))
            feature_values = np.array(feature_values)

            # Try different thresholds
            sorted_indices = np.argsort(feature_values)
            for i in range(1, n_samples):
                threshold = (feature_values[sorted_indices[i-1]] + feature_values[sorted_indices[i]]) / 2
                for polarity in [1, -1]:
                    predictions = polarity * (feature_values < threshold).astype(int) * 2 - 1
                    error = np.sum(weights[predictions != y])

                    if error < min_error:
                        min_error = error
                        best_feature = feature
                        best_threshold = threshold
                        best_polarity = polarity

        # Create weak classifier
        classifier = WeakClassifier(best_feature, best_threshold, best_polarity)
        beta = min_error / (1 - min_error)
        alpha = np.log(1 / beta)
        classifiers.append(classifier)
        alphas.append(alpha)

        # Update weights
        predictions = np.array([classifier.classify(compute_integral_image(patch)) for patch in X])
        weights *= np.exp(-alpha * y * predictions)

    return classifiers, alphas
