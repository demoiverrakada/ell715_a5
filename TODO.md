# TODO List for ELL715 Assignment-5: Facial Image Analysis

## Project Setup
- [x] Create project structure: src/, data/, results/, models/ directories.
- [x] Create requirements.txt with dependencies (numpy, opencv-python, scikit-learn, pywavelets, matplotlib, tqdm).
- [x] Install dependencies via pip install -r requirements.txt.

## Part-1: Viola-Jones Face Detector Implementation
- [x] Implement dataset_gen.py: Load images from faces94/malestaff and faces94/female for training, faces94/male for testing. Extract 16x16 center patches as faces, 5 random 16x16 as non-faces.
- [x] Implement haar_features.py: Generate Haar features (horizontal, vertical, diagonal, multiple scales).
- [x] Implement integral_image.py: Compute integral image for fast Haar feature extraction.
- [x] Implement adaboost.py: Adaboost algorithm for weak classifiers.
- [x] Implement cascade.py: Arrange classifiers in a cascade.
- [x] Create train_vj.py: Train Viola-Jones classifier on training data.
- [x] Create test_vj.py: Test on male dataset, compute accuracy, detect on external multi-face images.

## Part-2: Face Identification (Bonus)
- [x] Implement eigenfaces.py: EigenFaces algorithm using external PCA.
- [x] Implement wavelets.py: Feature extraction using wavelets (e.g., Gabor).
- [x] Implement compare_identification.py: Compare EigenFaces vs. wavelets on gallery (75% of malestaff + female) and probes (25%), plot tSNE.

## Integration and Documentation
- [x] Create main.py: Orchestrate training and testing.
- [x] Create README.md: Instructions to run code, reproduce results.
- [ ] Run full training and testing pipeline.
- [ ] Generate informal report with results (accuracy, detections, tSNE plots).
- [ ] Test reproducibility and finalize.
