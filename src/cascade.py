import numpy as np
from adaboost import adaboost_train
from haar_features import generate_haar_features
from integral_image import compute_integral_image

class CascadeClassifier:
    def __init__(self, stages):
        self.stages = stages  # List of (classifiers, alphas, threshold)

    def classify(self, integral):
        for classifiers, alphas, threshold in self.stages:
            sum_alpha = 0
            for clf, alpha in zip(classifiers, alphas):
                sum_alpha += alpha * clf.classify(integral)
            if sum_alpha < threshold:
                return -1  # Non-face
        return 1  # Face

def train_cascade(X, y, num_stages=10, classifiers_per_stage=10, fpr_target=0.5, fnr_target=0.5):
    """
    Train a cascade of classifiers.
    """
    stages = []
    current_X = X.copy()
    current_y = y.copy()

    for stage in range(num_stages):
        print(f"Training stage {stage+1}")
        classifiers, alphas = adaboost_train(current_X, current_y, classifiers_per_stage)

        # Compute threshold based on targets
        scores = []
        for patch in current_X:
            integral = compute_integral_image(patch)
            score = sum(alpha * clf.classify(integral) for clf, alpha in zip(classifiers, alphas))
            scores.append(score)
        scores = np.array(scores)

        # Sort scores for faces and non-faces
        face_scores = scores[current_y == 1]
        nonface_scores = scores[current_y == -1]

        # Find threshold to meet FPR and FNR targets (simplified)
        threshold = np.percentile(nonface_scores, (1 - fpr_target) * 100)
        stages.append((classifiers, alphas, threshold))

        # Update dataset: keep false positives and all faces
        predictions = np.array([sum(alpha * clf.classify(compute_integral_image(patch)) for clf, alpha in zip(classifiers, alphas)) >= threshold for patch in current_X])
        false_positives = (predictions == 1) & (current_y == -1)
        all_faces = current_y == 1
        keep_indices = false_positives | all_faces
        current_X = current_X[keep_indices]
        current_y = current_y[keep_indices]

        if len(current_X) == 0:
            break

    return CascadeClassifier(stages)
