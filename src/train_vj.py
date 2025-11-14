import numpy as np
from dataset_gen import generate_dataset
from cascade import train_cascade
import pickle

def main():
    print("Loading dataset...")
    data = np.load('../data/training_data.npz')
    X_train = data['X']
    y_train = data['y']
    y_train = 2 * y_train - 1  # Convert to -1, 1

    print("Training cascade...")
    cascade = train_cascade(X_train, y_train, num_stages=1, classifiers_per_stage=5)

    print("Saving model...")
    with open('../models/viola_jones.pkl', 'wb') as f:
        pickle.dump(cascade, f)

    print("Training complete.")

if __name__ == "__main__":
    main()
